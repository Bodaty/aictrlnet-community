"""Base adapter class for all adapters."""

import asyncio
import logging
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, Dict, List, Optional, Union
import time
import functools
import inspect
from contextvars import ContextVar

from .models import (
    AdapterConfig, AdapterCapability, AdapterRequest, 
    AdapterResponse, AdapterStatus, AdapterMetrics, AdapterInfo
)
from events.event_bus import event_bus
from control_plane.services import control_plane_service
from control_plane.models import ComponentType, ComponentHeartbeat
from core.error_refs import log_failure



logger = logging.getLogger(__name__)

# The adapters whose execute() is already inside its rate-limit window in this task, so a subclass's
# super().execute() is not counted a second time.
_INSIDE_LIMIT: ContextVar[frozenset] = ContextVar("adapter_inside_rate_limit", default=frozenset())


def _rate_limited(execute):
    """Wrap an adapter's execute() so every call waits on rate_limit_per_minute.

    Every call, however it arrives: handle_request's attempts (retries included), and the callers that
    run execute() directly (the AI step, notifications, the event bus, ...), which handle_request alone
    would not cover.
    """
    @functools.wraps(execute)
    async def limited_execute(self, *args, **kwargs):
        limiter = getattr(self, "_rate_limiter", None)
        inside = _INSIDE_LIMIT.get()
        if limiter is None or id(self) in inside:
            return await execute(self, *args, **kwargs)
        await limiter.acquire()
        token = _INSIDE_LIMIT.set(inside | {id(self)})
        try:
            return await execute(self, *args, **kwargs)
        finally:
            _INSIDE_LIMIT.reset(token)

    limited_execute._rate_limited = True
    return limited_execute


class _RetriesExhausted(RuntimeError):
    """Every attempt failed. The message carries the last error for the caller's response; `kind`
    names its type, which is all the adapter itself logs and records."""

    def __init__(self, message: str, kind: str):
        super().__init__(message)
        self.kind = kind


def _must_propagate(error: BaseException) -> bool:
    """Errors that reach the caller as themselves: never retried, never an error response.

    A PHI refusal is an answer, not an outage, so a fallback must not try the next provider (R-04);
    an organisation's own key failing must not be retried or followed by a second call on it (G109).
    """
    from core.phi_egress import PHIEgressRefused

    try:
        from llm.org_keys import OrgKeyCallFailed
    except Exception:  # pragma: no cover - the llm package is part of every edition
        return isinstance(error, PHIEgressRefused)
    return isinstance(error, (PHIEgressRefused, OrgKeyCallFailed))


class BaseAdapter(ABC):
    """Base class for all adapters in AICtrlNet."""

    # The whole call's deadline in an adapter step (nodes.base_node.adapter_deadline), held under
    # the step's own cap. An adapter whose calls should fail sooner declares its own.
    DEFAULT_TIMEOUT_SECONDS = 300

    # R-04 PHI egress guard. Model-provider adapters declare the providers the
    # CLASS can serve (static, so ai_process_node can filter registry classes
    # without instantiating them) and override _phi_provider() with the one
    # THIS instance serves. Every provider adapter calls
    # _assert_phi_egress_allowed() from __init__, right after its endpoint is
    # resolved and before it validates credentials, so under PHI mode an
    # adapter for a non-allowlisted provider cannot be built at all — and an
    # adapter that cannot be built cannot send anything. Construction is the
    # choke point because not every caller goes through initialize()/start()
    # (llm/generation.py reuses cached adapters), and because llm/service.py
    # swallows initialize() failures. Every provider adapter also calls it
    # with the request at the top of execute(), so an endpoint changed after
    # construction is refused too. Bridges and agent-framework adapters
    # leave these defaults; their egress is guarded at the call sites.
    PHI_PROVIDERS: frozenset = frozenset()

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        execute = cls.__dict__.get("execute")
        if inspect.iscoroutinefunction(execute) and not getattr(execute, "_rate_limited", False):
            cls.execute = _rate_limited(execute)

    def __init__(self, config: AdapterConfig):
        self.config = config
        self.id = f"{config.name}-{config.version}"
        self.status = AdapterStatus.INITIALIZING
        self.metrics = AdapterMetrics()
        self._rate_limiter = None
        self._initialized = False
        self._component_id = None
        
        # Set up rate limiting if configured: at most rate_limit_per_minute requests in any rolling
        # minute (core.request_ceiling). It was an asyncio.Semaphore, which capped concurrency and let
        # any number of requests a minute through.
        # The window is shared by every instance of this adapter on the same credentials, because
        # callers build an instance per call (a Gmail poll, an agent run) and the vendor counts per
        # account, not per object.
        if config.rate_limit_per_minute:
            from core.request_ceiling import ceiling_for

            self._rate_limiter = ceiling_for(self._rate_limit_key(), config.rate_limit_per_minute)

    def _rate_limit_key(self) -> str:
        """This adapter and its credentials, as a key that holds no secret."""
        import hashlib
        import json

        secret = json.dumps([self.config.api_key, self.config.credentials], sort_keys=True, default=str)
        return f"adapter:{self.config.name}:{hashlib.sha256(secret.encode()).hexdigest()[:16]}"
    
    def _phi_provider(self) -> Optional[str]:
        """Provider this instance sends prompts to, or None for non-providers."""
        return None

    def _assert_phi_egress_allowed(self, request: Optional[AdapterRequest] = None) -> None:
        """Refuse under PHI mode unless this instance's provider is allowlisted
        (and, for a local provider, its endpoint is local).

        Called from __init__ and again at the top of every execute(), against
        the configured URL and the URL the live HTTP client actually sends to,
        so an endpoint changed after construction is caught. With a request
        from a PHI pipeline, also refuses one that carries no explicit
        temperature."""
        provider = self._phi_provider()
        if provider is None:
            return
        from core.phi_egress import (
            PHI_REFUSAL_MARKER,
            PHIEgressRefused,
            assert_phi_provider_allowed,
            phi_mode_on,
        )
        from core.config import get_settings

        settings = get_settings()
        url = (
            getattr(self, "base_url", None)
            or getattr(self, "endpoint", None)
            or self.config.base_url
        )
        assert_phi_provider_allowed(provider, url, settings=settings)
        client_url = getattr(getattr(self, "client", None), "base_url", None)
        if client_url and str(client_url).rstrip("/") != str(url or "").rstrip("/"):
            assert_phi_provider_allowed(provider, str(client_url), settings=settings)

        if (
            getattr(request, "phi_pipeline", False)
            and getattr(request, "temperature", None) is None
            and phi_mode_on(settings)
        ):
            raise PHIEgressRefused(
                f"{PHI_REFUSAL_MARKER} Refusing a request from a PHI workflow to "
                f"'{provider}' with no explicit temperature. Required: set "
                f"'temperature' on the step."
            )

    @abstractmethod
    async def initialize(self) -> None:
        """Initialize the adapter (connect to services, validate config, etc)."""
        pass
    
    @abstractmethod
    async def shutdown(self) -> None:
        """Shutdown the adapter cleanly."""
        pass
    
    @abstractmethod
    def get_capabilities(self) -> List[AdapterCapability]:
        """Return list of capabilities this adapter provides."""
        pass
    
    @abstractmethod
    async def execute(self, request: AdapterRequest) -> AdapterResponse:
        """Execute a request using this adapter."""
        pass
    
    async def __aenter__(self):
        """Async context manager entry."""
        await self.start()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        await self.stop()
    
    async def start(self, initialize: bool = True) -> None:
        """Start the adapter and register with control plane.

        ``initialize=False`` skips initialize() for a caller whose request opens its own connection
        (an SMTP send logs in itself; initialize() would only log in once more to test it).
        """
        try:
            # Initialize adapter
            if initialize:
                await self.initialize()
            
            # Register with control plane
            capabilities = self.get_capabilities()
            from control_plane.models import ComponentRegistrationRequest, ComponentCapability as CPCapability
            
            registration_request = ComponentRegistrationRequest(
                name=self.config.name,
                type=ComponentType.ADAPTER,
                version=self.config.version,
                description=self.config.description or f"{self.config.name} adapter",
                capabilities=[
                    CPCapability(
                        name=cap.name,
                        description=cap.description,
                        parameters=cap.parameters or {}
                    )
                    for cap in capabilities
                ],
                edition=self.config.required_edition,
                config={
                    "category": self.config.category.value,
                    "base_url": self.config.base_url
                }
            )
            
            registration = await control_plane_service.register_component(
                registration_request,
                user_id="system",
                refresh_existing=True
            )
            
            self._component_id = registration.component.id
            self.status = AdapterStatus.READY
            self._initialized = True
            
            # Publish ready event
            await event_bus.publish(
                "adapter.ready",
                {
                    "adapter_id": self.id,
                    "name": self.config.name,
                    "category": self.config.category.value,
                    "capabilities": [cap.name for cap in capabilities],
                    "source_id": self.id,
                    "source_type": "adapter"
                }
            )
            
            logger.info(f"Adapter {self.config.name} started successfully")
            
        except Exception as e:
            self.status = AdapterStatus.ERROR
            log_failure(logger, f"start adapter {self.config.name}", e)
            raise
    
    async def stop(self) -> None:
        """Stop the adapter and cleanup resources."""
        try:
            # Update status
            self.status = AdapterStatus.DISABLED
            
            # Shutdown adapter
            await self.shutdown()
            
            # Update control plane
            if self._component_id:
                # The enum, not the string "inactive": the registry reads status.value, so every
                # stop() failed here before publishing adapter.stopped.
                from control_plane.models import ComponentStatus

                await control_plane_service.update_component_status(
                    self._component_id,
                    ComponentStatus.INACTIVE,
                    "Adapter stopped"
                )
            
            # Publish stopped event
            await event_bus.publish(
                "adapter.stopped",
                {
                    "adapter_id": self.id,
                    "name": self.config.name,
                    "source_id": self.id,
                    "source_type": "adapter"
                }
            )
            
            logger.info(f"Adapter {self.config.name} stopped successfully")
            
        except Exception as e:
            log_failure(logger, f"stopping adapter {self.config.name}", e)
    
    async def handle_request(self, request: AdapterRequest) -> AdapterResponse:
        """Handle a request with rate limiting, metrics, and error handling."""
        if not self._initialized:
            raise RuntimeError(f"Adapter {self.config.name} not initialized")
        
        # BUSY only means another request is in flight on this instance. The registry hands out one
        # instance per adapter, so concurrent workflow steps share it; the rate limiter, not the
        # status, decides how many run at once.
        if self.status not in (AdapterStatus.READY, AdapterStatus.BUSY):
            raise RuntimeError(f"Adapter {self.config.name} not ready: {self.status}")
        
        start_time = time.time()
        
        try:
            # Rate limiting
            response = await self._execute_with_retry(request)
            
            # Update metrics
            duration_ms = (time.time() - start_time) * 1000
            self._update_metrics(success=True, duration_ms=duration_ms, cost=response.cost)
            
            # Record success with control plane
            if self._component_id:
                await control_plane_service.record_component_result(
                    self._component_id,
                    success=True,
                    metrics={
                        "duration_ms": duration_ms,
                        "capability": request.capability
                    }
                )
            
            return response

        except Exception as e:
            # Update metrics. Only the error's type is logged or recorded here: an adapter's error
            # text may echo the request (a prompt, a document, a key), and the caller decides what
            # of the message it logs; the response below still carries it.
            duration_ms = (time.time() - start_time) * 1000
            kind = getattr(e, "kind", type(e).__name__)
            self._update_metrics(success=False, duration_ms=duration_ms, error=kind)
            if _must_propagate(e):
                raise
            if request.raise_errors:
                original = e.__cause__ if isinstance(e, _RetriesExhausted) and e.__cause__ else e
                if original is e:
                    raise
                raise original from None
            
            # Record failure with control plane
            if self._component_id:
                await control_plane_service.record_component_result(
                    self._component_id,
                    success=False,
                    error_message=kind
                )
            
            # Create error response
            return AdapterResponse(
                request_id=request.id,
                capability=request.capability,
                status="error",
                error=str(e),
                duration_ms=duration_ms
            )
    
    def _attempts_for(self, request: AdapterRequest) -> int:
        """How many times to try: config.max_retries for an idempotent capability, once otherwise
        (a timed-out send may have gone out), never more than the caller's max_attempts."""
        try:
            capability = next((c for c in self.get_capabilities() if c.name == request.capability), None)
        except Exception as e:  # an adapter whose capability list can't be built: don't retry
            log_failure(logger, f"{self.config.name}: capabilities unavailable for the retry decision", e, logging.DEBUG)
            capability = None
        attempts = max(1, self.config.max_retries) if capability is not None and capability.idempotent else 1
        if request.max_attempts is not None:
            attempts = max(1, min(attempts, request.max_attempts))
        return attempts

    async def _execute_with_retry(self, request: AdapterRequest) -> AdapterResponse:
        """Execute request with retry logic."""
        last_error, last_kind, last_exc = None, None, None
        attempts = self._attempts_for(request)

        for attempt in range(attempts):
            try:
                # Set busy status
                self.status = AdapterStatus.BUSY
                
                # Execute request
                response = await asyncio.wait_for(
                    self.execute(request),
                    timeout=request.timeout_override or self.config.timeout_seconds
                )
                
                # Reset status
                self.status = AdapterStatus.READY
                
                return response
                
            except asyncio.TimeoutError as e:
                last_error, last_kind, last_exc = "Request timed out", "TimeoutError", e
                logger.warning(f"Attempt {attempt + 1} timed out for {self.config.name}")
            except Exception as e:
                if _must_propagate(e):
                    self.status = AdapterStatus.READY
                    raise
                last_error, last_kind, last_exc = str(e), type(e).__name__, e
                logger.warning(f"Attempt {attempt + 1} failed for {self.config.name}: {last_kind}")
            
            # Reset status
            self.status = AdapterStatus.READY
            
            # Wait before retry
            if attempt < attempts - 1:
                await asyncio.sleep(self.config.retry_delay_seconds * (attempt + 1))
        
        raise _RetriesExhausted(f"All retry attempts failed: {last_error}", last_kind) from last_exc
    
    def _update_metrics(
        self,
        success: bool,
        duration_ms: float,
        cost: Optional[float] = None,
        error: Optional[str] = None
    ):
        """Update adapter metrics."""
        self.metrics.total_requests += 1
        
        if success:
            self.metrics.successful_requests += 1
        else:
            self.metrics.failed_requests += 1
            self.metrics.last_error = error
            self.metrics.last_error_time = datetime.utcnow()
        
        # Update response time
        self.metrics.last_response_time_ms = duration_ms
        if self.metrics.average_response_time_ms == 0:
            self.metrics.average_response_time_ms = duration_ms
        else:
            # Running average
            self.metrics.average_response_time_ms = (
                (self.metrics.average_response_time_ms * (self.metrics.total_requests - 1) + duration_ms)
                / self.metrics.total_requests
            )
        
        # Update cost
        if cost:
            self.metrics.total_cost += cost
        
        # Update last used
        self.metrics.last_used = datetime.utcnow()
        
        # Update rate limiting metrics
        now = datetime.utcnow()
        if (now - self.metrics.minute_start).total_seconds() > 60:
            self.metrics.requests_this_minute = 1
            self.metrics.minute_start = now
        else:
            self.metrics.requests_this_minute += 1
    
    async def health_check(self) -> Dict[str, Any]:
        """Perform health check on the adapter."""
        try:
            # Adapter-specific health check
            health_data = await self._perform_health_check()
            
            # Send heartbeat to control plane
            if self._component_id:
                health_score = 100.0 if self.status == AdapterStatus.READY else 50.0
                await control_plane_service.process_heartbeat(ComponentHeartbeat(
                    component_id=self._component_id,
                    health_score=health_score,
                    metrics={
                        "total_requests": self.metrics.total_requests,
                        "success_rate": (
                            self.metrics.successful_requests / self.metrics.total_requests
                            if self.metrics.total_requests > 0 else 1.0
                        ),
                        "average_response_time_ms": self.metrics.average_response_time_ms
                    }
                ))
            
            return {
                "status": self.status.value,
                "metrics": self.metrics.model_dump(),
                "health_data": health_data
            }
            
        except Exception as e:
            log_failure(logger, f"Health check for {self.config.name}", e)
            return {
                "status": "error",
                "error": str(e)
            }
    
    async def _perform_health_check(self) -> Dict[str, Any]:
        """Perform adapter-specific health check. Override in subclasses."""
        return {"status": "ok"}
    
    def get_info(self) -> AdapterInfo:
        """Get adapter information."""
        return AdapterInfo(
            id=self.id,
            name=self.config.name,
            category=self.config.category,
            version=self.config.version,
            description=self.config.description,
            status=self.status,
            capabilities=self.get_capabilities(),
            required_edition=self.config.required_edition,
            metrics=self.metrics
        )
    
    def validate_request(self, request: AdapterRequest) -> None:
        """Validate a request against adapter capabilities."""
        # Check if capability exists
        capabilities = {cap.name: cap for cap in self.get_capabilities()}
        
        if request.capability not in capabilities:
            raise ValueError(f"Unknown capability: {request.capability}")
        
        # Validate required parameters
        capability = capabilities[request.capability]
        for param in capability.required_parameters:
            if param not in request.parameters:
                raise ValueError(f"Missing required parameter: {param}")
