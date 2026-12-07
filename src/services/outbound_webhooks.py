"""Outbound webhooks: queued as rows, sent by one scheduled pass, retried from their rows.

Three kinds of outbound webhook were written down and never sent (fix-queue rows of 4 and 6 Dec
2026): a user's webhook (Settings, ``/users/webhooks``), a platform integration's (n8n, Zapier, Make,
Power Automate, IFTTT) and an A2A agent's. Each is now a row; ``deliver_due`` sends the rows whose time
has come, and a failed send sets the row's next time instead of sleeping in memory, so a restart loses
nothing. ``tick`` runs it on the scheduler Business and Enterprise already run, and as Community's one
poller; it also ends stranded workflow runs every 15 minutes (``services.workflow_execution``).

A user's webhook hears the run events (coordinator, 6 Dec 2026):

- the bus's ``workflow.execution.{started,completed,failed,cancelled}`` are the catalog's
  ``workflow.{started,completed,failed,cancelled}`` (``schemas.webhook``). No ``task.*`` or ``agent.*``
  event is published, so those subscriptions send nothing;
- the payload carries no run values: no input, output, error text or trigger metadata, so a webhook
  URL never receives PHI. The receiver reads the run through the API;
- a webhook hears its owner's runs, or every run of its tenant when its owner is a superuser or the
  tenant's administrator. A dry run or a preview sends nothing.
"""
import logging
import time
import uuid
from datetime import datetime, timedelta
from typing import Any, Dict, Optional

from sqlalchemy import text

from core.database import bind_session_tenant, get_session_maker

logger = logging.getLogger(__name__)

RUN_EVENTS = {
    "workflow.execution.started": "workflow.started",
    "workflow.execution.completed": "workflow.completed",
    "workflow.execution.failed": "workflow.failed",
    "workflow.execution.cancelled": "workflow.cancelled",
}

TICK_SECONDS = 15
STRANDED_SWEEP_EVERY_SECONDS = 15 * 60
# A claimed row is pushed this far ahead while it is being sent, so another worker doesn't send it
# too, and a worker that dies mid-send leaves it to be sent again after this.
CLAIM_SECONDS = 5 * 60
BATCH = 20


def _admin_session():
    session = get_session_maker()()
    session.info["is_admin"] = True
    return session


def _tenant_session(tenant_id: str):
    session = get_session_maker()()
    bind_session_tenant(session, tenant_id)
    return session


async def _sees_every_run(db, user_id: str, tenant_id: str, is_superuser: bool) -> bool:
    if is_superuser:
        return True
    from core.iam_access import _is_tenant_admin

    return await _is_tenant_admin(db, user_id, tenant_id)


async def queue_run_event(event_name: str, data: Dict[str, Any]) -> int:
    """Bus subscriber: a delivery row for each user webhook that hears this run event; returns how many."""
    from models import WebhookDelivery
    from services.webhook_service import WebhookService

    event_type = RUN_EVENTS.get(event_name)
    if event_type is None or not isinstance(data, dict) or not data.get("execution_id"):
        return 0
    if data.get("is_dry_run") or data.get("preview"):
        return 0
    try:
        execution_id = str(uuid.UUID(str(data["execution_id"])))
    except ValueError:
        return 0
    async with _admin_session() as db:
        run = (await db.execute(text(
            "SELECT tenant_id, user_id, workflow_id::text, status::text, duration_ms, triggered_by "
            "FROM workflow_executions WHERE id = CAST(:id AS uuid)"), {"id": execution_id})).first()
        if run is None or not run.tenant_id:
            return 0
        hooks = (await db.execute(text(
            "SELECT w.id, w.user_id, w.events, COALESCE(u.is_superuser, false) AS is_superuser "
            "FROM webhooks w JOIN users u ON u.id = w.user_id "
            "WHERE w.is_active AND u.tenant_id = :tenant"), {"tenant": run.tenant_id})).all()
        now = datetime.utcnow()
        payload_data = {
            "event": event_type, "execution_id": execution_id, "workflow_id": run.workflow_id,
            "status": run.status, "duration_ms": run.duration_ms, "triggered_by": run.triggered_by,
            "is_dry_run": False, "at": now.isoformat(),
        }
        queued = 0
        for hook in hooks:
            if not WebhookService.event_matches(event_type, hook.events):
                continue
            if str(hook.user_id) != str(run.user_id) and not await _sees_every_run(
                    db, str(hook.user_id), run.tenant_id, hook.is_superuser):
                continue
            db.add(WebhookDelivery(
                webhook_id=hook.id, event_type=event_type, event_id=f"{execution_id}:{event_type}",
                attempt_number=1, is_success=False, next_retry_at=now,
                payload={"event": event_type, "data": payload_data, "timestamp": now.isoformat(),
                         "webhook_id": hook.id, "event_id": f"{execution_id}:{event_type}"}))
            queued += 1
        await db.commit()
    return queued


def register() -> None:
    """Subscribe the run events to user webhooks. Idempotent; every edition's startup calls it."""
    from events.event_bus import event_bus

    for name in RUN_EVENTS:
        if queue_run_event not in event_bus._subscribers.get(name, []):
            event_bus.subscribe(name, queue_run_event)


# One fixed statement per table, so each can be prepared against Postgres as written.
_CLAIM = {
    "webhook_deliveries": text(
        "UPDATE webhook_deliveries SET next_retry_at = :lease WHERE id = :id "
        "AND next_retry_at IS NOT NULL AND next_retry_at <= :now RETURNING id"),
    "platform_webhook_deliveries": text(
        "UPDATE platform_webhook_deliveries SET next_retry_at = :lease WHERE id = :id "
        "AND next_retry_at IS NOT NULL AND next_retry_at <= :now RETURNING id"),
}


async def _claim(db, table: str, row_id) -> bool:
    """Push a due row's time ahead while this worker sends it; False when another worker has it."""
    claimed = (await db.execute(
        _CLAIM[table],
        {"id": row_id, "now": datetime.utcnow(),
         "lease": datetime.utcnow() + timedelta(seconds=CLAIM_SECONDS)})).first()
    await db.commit()
    return claimed is not None


async def deliver_due_user_webhooks(limit: int = BATCH) -> int:
    from models import Webhook, WebhookDelivery
    from services.webhook_service import WebhookService

    async with _admin_session() as db:
        due = (await db.execute(text(
            "SELECT id FROM webhook_deliveries WHERE delivered_at IS NULL AND NOT is_success "
            "AND next_retry_at IS NOT NULL AND next_retry_at <= :now ORDER BY created_at LIMIT :limit"),
            {"now": datetime.utcnow(), "limit": limit})).scalars().all()
    sent = 0
    for delivery_id in due:
        async with _admin_session() as db:
            if not await _claim(db, "webhook_deliveries", delivery_id):
                continue
            delivery = await db.get(WebhookDelivery, delivery_id)
            webhook = await db.get(Webhook, delivery.webhook_id) if delivery else None
            if webhook is None or not webhook.is_active:
                if delivery:
                    delivery.next_retry_at = None
                    delivery.error_message = "Webhook inactive or deleted"
                    await db.commit()
                continue
            if delivery.error_message:  # sent before and failed: this is the next attempt
                delivery.attempt_number += 1
            async with WebhookService(db) as service:
                await service.send_due(webhook, delivery)
            await db.commit()
            sent += 1
    return sent


async def deliver_due_platform_webhooks(limit: int = BATCH) -> int:
    from services.platform_webhook_service import PlatformWebhookService

    async with _admin_session() as db:
        due = (await db.execute(text(
            "SELECT id, tenant_id FROM platform_webhook_deliveries "
            "WHERE status IN ('pending', 'retrying') AND next_retry_at IS NOT NULL AND next_retry_at <= :now "
            "ORDER BY created_at LIMIT :limit"), {"now": datetime.utcnow(), "limit": limit})).all()
    sent = 0
    for delivery_id, tenant_id in due:
        async with _tenant_session(tenant_id) as db:
            if not await _claim(db, "platform_webhook_deliveries", delivery_id):
                continue
            await PlatformWebhookService(db).deliver_webhook(delivery_id)
            sent += 1
    return sent


async def deliver_due_a2a_webhooks() -> int:
    """Business's A2A webhooks, which keep their own pass (``A2AWebhookService.deliver_due``)."""
    try:
        from aictrlnet_business.services.a2a_webhooks import A2AWebhookService
    except ImportError:  # Community
        return 0
    async with _admin_session() as db:
        return await A2AWebhookService(db).deliver_due()


async def deliver_due() -> int:
    """Send every kind of outbound webhook whose time has come; returns how many were attempted."""
    total = 0
    for name, deliver in (("user", deliver_due_user_webhooks), ("platform", deliver_due_platform_webhooks),
                          ("a2a", deliver_due_a2a_webhooks)):
        try:
            total += await deliver()
        except Exception as exc:
            logger.warning("Outbound %s webhooks not sent this pass: %s", name, type(exc).__name__)
    return total


async def _end_stranded_runs() -> int:
    from services.workflow_execution import end_stranded_runs

    return await end_stranded_runs()


_monotonic = time.monotonic
_last_sweep: Optional[float] = None


async def tick() -> None:
    """One pass: send due webhooks; every 15 minutes, end stranded runs."""
    global _last_sweep
    try:
        await deliver_due()
    except Exception as exc:
        logger.warning("Outbound webhook pass failed: %s", type(exc).__name__)
    now = _monotonic()
    if _last_sweep is None or now - _last_sweep >= STRANDED_SWEEP_EVERY_SECONDS:
        _last_sweep = now
        try:
            await _end_stranded_runs()
        except Exception as exc:
            logger.warning("Stranded-run sweep failed: %s", type(exc).__name__)


async def scheduled_tick(schedule_data: Dict[str, Any]) -> None:
    """The handler the Business scheduler calls (it passes the schedule's data)."""
    await tick()


async def schedule_outbound_pass(scheduler) -> str:
    """Run ``tick`` every TICK_SECONDS on Business's or Enterprise's scheduler."""
    return await scheduler.create_schedule(
        {"schedule_type": "interval", "interval_seconds": TICK_SECONDS, "name": "outbound-webhooks"},
        scheduled_tick)


async def run_poller() -> None:
    """Community's poller (it has no scheduler): ``tick`` every TICK_SECONDS, backing off while the
    database is down."""
    import asyncio

    from core.background_workers import Backoff

    backoff = Backoff("outbound_webhooks", TICK_SECONDS)
    while True:
        try:
            await tick()
            backoff.succeeded()
        except Exception as exc:
            if not backoff.failed(exc):
                logger.warning("Outbound pass failed: %s", type(exc).__name__)
        await asyncio.sleep(backoff.delay())


def start_poller() -> None:
    from core import background_tasks

    background_tasks.spawn(run_poller(), name="outbound-webhooks-poller")
