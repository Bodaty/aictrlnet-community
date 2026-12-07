"""Event bus for workflow and system events."""

import asyncio
import inspect
import logging
from typing import Dict, List, Callable, Any, Optional
from datetime import datetime
import json

logger = logging.getLogger(__name__)


class EventBus:
    """Simple event bus for publishing and subscribing to events."""
    
    # Bound the queue so a runaway publisher (approval thrash, broken
    # subscriber) can't grow it unboundedly in RAM. See APPROVALS_SPEC.md §9.1.
    _MAX_QUEUE_SIZE = 10_000

    def __init__(self, maxsize: int = _MAX_QUEUE_SIZE):
        self._subscribers: Dict[str, List[Callable]] = {}
        self._event_queue: asyncio.Queue = asyncio.Queue(maxsize=maxsize)
        self._running = False
        self._task: Optional[asyncio.Task] = None
        self._dropped_event_count = 0
        # Set by close(): a publish after shutdown closed the bus is reported as dropped.
        self._closed = False
        self._dispatching = False
    
    async def start(self):
        """Start the event bus processor.

        Idempotent, and self-heals when the previous worker died with its
        event loop (per-test loops in in-process harnesses): a worker task
        that is done, or bound to a loop other than the current one, is
        replaced instead of being treated as running.
        """
        current_loop = asyncio.get_running_loop()
        if (
            self._running
            and self._task is not None
            and not self._task.done()
            and self._task.get_loop() is current_loop
        ):
            return

        if self._task is not None and self._task.get_loop() is not current_loop:
            # The queue was pinned to the dead worker's loop (asyncio binds
            # a Queue on first use) — a new worker on this loop can't await
            # it. Pending events from the dead loop are dropped.
            self._event_queue = asyncio.Queue(maxsize=self._event_queue.maxsize)

        self._closed = False
        self._running = True
        self._task = asyncio.create_task(self._process_events())
        logger.info("Event bus started")
    
    async def stop(self):
        """Stop the event bus processor.

        Events it had not delivered (one cut off mid-dispatch, those still queued) are reported as
        dropped; drain first to deliver them. A processor whose loop has already closed can't be
        awaited from this one: it is let go, and its queue with it.
        """
        task, self._task = self._task, None
        self._running = False
        undelivered = self._event_queue.qsize()
        # Named in the warning, so a drop says which events it was (a few at most).
        names = [event["name"] for event in list(getattr(self._event_queue, "_queue", ()))[:5]]
        if task is not None and not task.done():
            if task.get_loop() is asyncio.get_running_loop():
                undelivered += int(self._dispatching)
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        self._dispatching = False
        # The queue may be bound to the processor's loop; the next start, on any loop, gets a new one.
        self._event_queue = asyncio.Queue(maxsize=self._event_queue.maxsize)
        if undelivered:
            self._dropped_event_count += undelivered
            logger.warning("Event bus stopped: %d event(s) not delivered (%s). Total dropped: %d",
                           undelivered, ", ".join(names) or "one being dispatched",
                           self._dropped_event_count)
        if task is not None:
            logger.info("Event bus stopped")

    async def close(self, timeout: float) -> bool:
        """At shutdown: deliver what was published (up to ``timeout`` seconds), stop the processor,
        and report as dropped anything published after. Returns whether everything was delivered."""
        delivered = await self.drain(timeout)
        await self.stop()
        self._closed = True
        return delivered

    async def _process_events(self):
        """Process events from the queue, while this task is the bus's processor (a processor that
        stop let go of on another loop ends at its next turn)."""
        while self._running and self._task is asyncio.current_task():
            try:
                # Get event from queue with timeout
                event = await asyncio.wait_for(
                    self._event_queue.get(),
                    timeout=1.0
                )
                
                # Process event
                self._dispatching = True
                try:
                    await self._dispatch_event(event["name"], event["data"])
                finally:
                    self._dispatching = False
                
            except asyncio.TimeoutError:
                continue
            except Exception as e:
                logger.error(f"Error processing event: {e}")
    
    async def drain(self, timeout: float) -> bool:
        """Wait up to ``timeout`` seconds for the events already published to reach their
        subscribers; returns whether they all did. At shutdown, before the database closes: a run
        a stopping worker ends publishes its failure, and the subscribers (run audit, SLA, the run
        history socket, webhooks) write and send on it."""
        if not self._running:
            return self._event_queue.empty()
        deadline = asyncio.get_running_loop().time() + timeout
        while not self._event_queue.empty() or getattr(self, "_dispatching", False):
            if asyncio.get_running_loop().time() >= deadline:
                logger.warning("Event bus: %d event(s) not delivered before shutdown",
                               self._event_queue.qsize())
                return False
            await asyncio.sleep(0.02)
        return True

    async def _dispatch_event(self, event_name: str, data: Any):
        """Dispatch event to all subscribers."""
        # Copy: the stored lists must not grow with every dispatch.
        subscribers = list(self._subscribers.get(event_name, []))

        # Get wildcard subscribers
        parts = event_name.split(".")
        for i in range(len(parts)):
            wildcard_pattern = ".".join(parts[:i]) + ".*"
            subscribers.extend(self._subscribers.get(wildcard_pattern, []))

        # Call all subscribers; a sync handler may return an awaitable
        for subscriber in subscribers:
            try:
                result = subscriber(event_name, data)
                if inspect.isawaitable(result):
                    await result
            except Exception as e:
                logger.error(f"Error in event subscriber: {e}")
    
    def subscribe(self, event_pattern: str, handler: Callable):
        """Subscribe to events matching a pattern.
        
        Args:
            event_pattern: Event name or pattern (supports wildcards like "workflow.*")
            handler: Callback function to handle the event
        """
        if event_pattern not in self._subscribers:
            self._subscribers[event_pattern] = []
        
        if handler not in self._subscribers[event_pattern]:
            self._subscribers[event_pattern].append(handler)
            logger.debug(f"Subscribed to {event_pattern}")
    
    def unsubscribe(self, event_pattern: str, handler: Callable):
        """Unsubscribe from events."""
        if event_pattern in self._subscribers:
            if handler in self._subscribers[event_pattern]:
                self._subscribers[event_pattern].remove(handler)
                logger.debug(f"Unsubscribed from {event_pattern}")
    
    async def publish(self, event_name: str, data: Any, **kwargs):
        """Publish an event.

        Args:
            event_name: Name of the event (e.g., "workflow.execution.started")
            data: Event data
            **kwargs: Additional metadata (source_id, source_type, etc.)
        """
        if self._closed:
            self._dropped_event_count += 1
            logger.warning("Event bus closed at shutdown; dropped %s. Total dropped: %d",
                           event_name, self._dropped_event_count)
            return
        event = {
            "name": event_name,
            "data": data,
            "timestamp": datetime.utcnow().isoformat()
        }

        # Drop on overflow rather than blocking the publisher. A blocked
        # publisher cascades into request-handler timeouts; a dropped event
        # surfaces as a divergence metric we can alert on.
        try:
            self._event_queue.put_nowait(event)
            logger.debug(f"Published event: {event_name}")
        except asyncio.QueueFull:
            self._dropped_event_count += 1
            logger.warning(
                "Event bus queue full (%d capacity); dropped %s. Total dropped: %d",
                self._event_queue.maxsize,
                event_name,
                self._dropped_event_count,
            )
        except RuntimeError:
            # A worker that died with its event loop (per-test loops in
            # in-process harnesses) can leave a getter future pinned to the
            # closed loop; waking it raises "Event loop is closed". Replace
            # the queue and re-enqueue — unreachable with one live loop.
            self._event_queue = asyncio.Queue(maxsize=self._event_queue.maxsize)
            self._event_queue.put_nowait(event)
            logger.debug(f"Published event after queue reset: {event_name}")
    
    async def emit(self, event_name: str, data: Any, **kwargs):
        """Alias for publish() — used by state_manager and other node modules."""
        await self.publish(event_name, data, **kwargs)

    def get_subscriber_count(self, event_pattern: Optional[str] = None) -> int:
        """Get count of subscribers for a pattern or all subscribers."""
        if event_pattern:
            return len(self._subscribers.get(event_pattern, []))
        return sum(len(subs) for subs in self._subscribers.values())


# Global event bus instance
event_bus = EventBus()


# Common event handlers
async def log_workflow_events(event_name: str, data: Any):
    """Log workflow events."""
    if event_name.startswith("workflow."):
        logger.info(f"Workflow event: {event_name} - {json.dumps(data)}")


async def track_execution_metrics(event_name: str, data: Any):
    """Track execution metrics."""
    if event_name == "workflow.execution.completed":
        duration = data.get("duration_ms", 0)
        workflow_id = data.get("workflow_id")
        logger.info(f"Workflow {workflow_id} completed in {duration}ms")
    elif event_name == "workflow.execution.failed":
        workflow_id = data.get("workflow_id")
        error = data.get("error", "Unknown")
        logger.error(f"Workflow {workflow_id} failed: {error}")


async def notify_channel_on_completion(event_name: str, data: Any):
    """When a conversation-triggered workflow completes, send notification via the originating channel.

    This handler looks up the conversation session that triggered the workflow
    and sends a completion message back through the channel adapter.
    """
    if event_name != "workflow.execution.completed":
        return

    triggered_by = data.get("triggered_by", "")
    if triggered_by not in ("conversation", "file_upload"):
        return

    trigger_meta = data.get("trigger_metadata", {})
    session_id = trigger_meta.get("session_id")
    if not session_id:
        return

    try:
        from core.database import async_session_factory
        from sqlalchemy import select as sa_select
        from models.conversation import ConversationSession

        async with async_session_factory() as db:
            result = await db.execute(
                sa_select(ConversationSession).filter(ConversationSession.id == session_id)
            )
            session = result.scalar_one_or_none()

            if not session or not session.channel_bindings:
                return

            channel = session.primary_channel or "web"
            if channel == "web":
                return  # Web users get notified via WebSocket, not adapter

            binding = session.channel_bindings.get(channel, {})
            sender_id = binding.get("sender_id")
            if not sender_id:
                return

            workflow_id = data.get("workflow_id", "unknown")
            duration_ms = data.get("duration_ms", 0)
            text = f"Workflow {workflow_id} completed in {duration_ms}ms."

            # The channel webhook's own send path, with the same arguments its reply uses (the
            # binding is the inbound message's sender_id plus its platform_metadata): the PHI
            # refusal, the channel's credentials and its adapter's lifecycle. This built the adapter
            # as adapter_class({}), which every adapter refused (a dict has no .name), so no
            # completion notice was ever delivered.
            from services import channel_outbound

            delivery = await channel_outbound.send_text(
                channel, sender_id, text,
                platform_metadata={k: v for k, v in binding.items() if k != "sender_id"},
            )
            if delivery.delivered:
                logger.info(f"Sent workflow completion notification via {channel}")
            else:
                logger.warning(f"Workflow completion notification via {channel} not sent: {delivery.reason}")
    except Exception as e:
        logger.warning(f"Failed to send channel completion notification: {e}")


# Subscribe default handlers
event_bus.subscribe("workflow.*", log_workflow_events)
event_bus.subscribe("workflow.execution.*", track_execution_metrics)
event_bus.subscribe("workflow.execution.completed", notify_channel_on_completion)