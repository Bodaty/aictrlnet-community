"""
AICtrlNet Community Edition - Core Application

This module provides the base FastAPI application that can be extended
by Business and Enterprise editions.
"""

import os
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import logging

from .config import get_settings
from .database import init_db, close_db
from .cache import get_cache
from . import http_log_redaction  # noqa: F401 - strips query strings from httpx's request log

# Configure logging
logger = logging.getLogger(__name__)


class AICtrlNetApp:
    """Base application class that can be extended by other editions."""
    
    def __init__(self):
        """Initialize the base application."""
        self.settings = get_settings()
        self.app = None
        self._create_app()
    
    def _create_app(self):
        """Create the FastAPI application instance."""
        
        @asynccontextmanager
        async def lifespan(app: FastAPI):
            """Application lifespan manager."""
            # Startup
            logger.info(f"Starting AICtrlNet {self.settings.EDITION} Edition v{self.settings.VERSION}")

            # Refuse to boot a real deployment on the built-in dev JWT signing key.
            from core.config import validate_secret_for_environment
            validate_secret_for_environment(self.settings)

            # Refuse to boot a PHI deployment where PHI could land off the
            # encrypted volume or credentials sit in plaintext env vars.
            from core.config import validate_phi_mode
            validate_phi_mode(self.settings)
            from llm.scripted import assert_scripted_mode_allowed
            assert_scripted_mode_allowed(self.settings)  # scripted model answers: local gates only
            from llm.tier_resolver import log_startup_tier_map
            await log_startup_tier_map()  # [tier-map]: which model answers each tier here
            # [db-role]: CRITICAL when the app's database role can get past row-level security
            # (refuses to start under AICTRLNET_REQUIRE_RLS_ROLE=true).
            from core.db_role_check import check_app_db_role
            await check_app_db_role()

            # Initialize database
            await init_db()
            logger.info("Database initialized")
            # [seed-accounts]: CRITICAL when a seed account with a published password is active
            # (refuses to start under AICTRLNET_REFUSE_SEED_ACCOUNTS=true).
            from core.seed_account_check import check_at_startup
            await check_at_startup(self.settings)

            # Initialize default tenant (for self-hosted mode)
            try:
                from services.tenant_service import TenantService
                from .database import get_session_maker

                async with get_session_maker()() as db:
                    tenant_service = TenantService(db)
                    default_tenant = await tenant_service.get_or_create_default_tenant()
                    logger.info(f"Default tenant ready: {default_tenant.name} (id={default_tenant.id})")
            except Exception as e:
                logger.warning(f"Could not initialize default tenant: {e}")
                # Don't fail startup - migration may not have run yet

            # Initialize cache
            cache = await get_cache()
            logger.info("Cache service initialized")
            
            # Initialize usage collector
            from services.usage_collector import usage_collector
            logger.info("Usage collector service initialized")
            
            # Initialize workflow templates (retry with backoff for fresh deploys where
            # migrations may not have run yet when the service starts)
            try:
                from services.workflow_template_service import create_workflow_template_service
                from .database import get_session_maker
                import asyncio as _asyncio

                for attempt in range(5):
                    try:
                        async with get_session_maker()() as db:
                            # System templates belong to no tenant; seed and correct them as admin.
                            db.info["is_admin"] = True
                            template_service = create_workflow_template_service()
                            count = await template_service.initialize_system_templates(db)
                            logger.info(f"Initialized {count} Community workflow templates")
                            break
                    except Exception as tmpl_err:
                        if attempt < 4:
                            wait = 2 ** attempt  # 1, 2, 4, 8 seconds
                            logger.warning(f"Template init attempt {attempt+1}/5 failed ({tmpl_err}), retrying in {wait}s")
                            await _asyncio.sleep(wait)
                        else:
                            logger.error(f"Failed to initialize workflow templates after 5 attempts: {tmpl_err}")
            except Exception as e:
                logger.error(f"Failed to initialize workflow templates: {e}")

            # Warm the prompt loaders and the LLM service here so the first
            # chat message does not pay their filesystem reads (and, for the
            # LLM service, its import tree) on the event loop.
            try:
                from services.system_prompt_assembler import _get_template_loader
                from nodes.implementations.ai_process_node import _get_prompt_loader
                from services.enhanced_conversation_manager import _get_llm_service
                _get_template_loader()
                _get_prompt_loader()
                _get_llm_service()
                logger.info("Prompt loaders and LLM service warmed up at startup")
            except Exception as e:
                logger.warning(f"Failed to warm prompt/LLM singletons: {e}")

            # Register all adapter classes (not instances) for discovery
            try:
                from adapters.factory import AdapterFactory
                from adapters.registry import adapter_registry
                from adapters.models import AdapterCategory
                
                from adapters.registration import register_community_adapter_classes
                register_community_adapter_classes()

                # Now create instances for critical internal service adapters that should always be running
                # These are special adapters that connect to our internal services
                critical_adapters = []
                
                # LLM Service Adapter (only if URL configured and class registered)
                llm_service_url = getattr(self.settings, 'LLM_SERVICE_URL', None)
                if llm_service_url and "llm-service" in adapter_registry.get_available_adapter_classes():
                    try:
                        from adapters.models import AdapterConfig
                        llm_config = AdapterConfig(
                            name="llm-service",
                            category="ai",
                            version="1.0.0",
                            description="Internal LLM Service Adapter",
                            required_edition="community",
                            parameters={
                                "service_url": llm_service_url,
                                "timeout": 30,
                                "api_key": "dev-token-for-testing"
                            }
                        )
                        adapter = await adapter_registry.create_adapter("llm-service", llm_config)
                        critical_adapters.append("llm-service")
                        logger.info("LLM Service adapter instance created")
                    except Exception as e:
                        logger.warning(f"Failed to create LLM Service adapter instance: {e}")
                
                # ML Service Adapter (only if class registered and we're Business/Enterprise)
                if self.settings.EDITION in ["business", "enterprise"]:
                    if "ml-service" in adapter_registry.get_available_adapter_classes():
                        try:
                            from adapters.models import AdapterConfig
                            ml_config = AdapterConfig(
                                name="ml-service",
                                category="ai",
                                version="1.0.0",
                                description="Internal ML Service Adapter",
                                required_edition="business",
                                base_url=os.getenv("ML_SERVICE_URL", "http://ml-service:8003"),
                                timeout_seconds=60,
                                parameters={}
                            )
                            adapter = await adapter_registry.create_adapter("ml-service", ml_config)
                            critical_adapters.append("ml-service")
                            logger.info("ML Service adapter instance created")
                        except Exception as e:
                            logger.warning(f"Failed to create ML Service adapter instance: {e}")
                
                if critical_adapters:
                    logger.info(f"Created instances for critical adapters: {critical_adapters}")
                
                # No discovery mode - adapters are discovered from the database
                # Only runtime instances for configured adapters are kept in the registry
                    
            except Exception as e:
                logger.error(f"Failed to register adapter classes: {e}")
                # Don't fail startup if adapters can't be registered

            # Event-loop lag heartbeat for /health/detail (wedge early-warning)
            try:
                from core.loop_monitor import start_loop_monitor
                start_loop_monitor()
            except Exception as e:
                logger.warning(f"Loop monitor not started: {e}")
            # Community's event bus: nothing reached a subscriber (the live-run socket, usage
            # counts, the MCP server node, users' webhooks) until it was started here.
            try:
                from events.event_bus import event_bus
                from services import outbound_webhooks
                await event_bus.start()
                outbound_webhooks.register()
            except Exception as e:
                logger.warning(f"Event bus not started: {type(e).__name__}")
            # Outbound webhooks (and every 15 min the stranded-run sweep): Community has no scheduler,
            # so one poller.
            try:
                from core.background_workers import start_worker
                from services import outbound_webhooks
                await start_worker("outbound_webhooks", outbound_webhooks.start_poller)
            except Exception as e:
                logger.warning(f"Outbound webhook poller not started: {type(e).__name__}")
            # Runs a killed worker left RUNNING end FAILED, saying they were stopped. A sweep over
            # every tenant, so it runs only where the pollers do (off on a gate stack).
            try:
                from core.background_workers import start_worker
                from services.workflow_execution import end_stranded_runs
                await start_worker("stranded_run_sweep", end_stranded_runs)
            except Exception as e:
                logger.warning(f"Could not end stranded workflow runs: {type(e).__name__}")
            # Conversation jobs past their retention window (they can carry PHI).
            try:
                from services.conversation_jobs import schedule_purge
                schedule_purge()
            except Exception as e:
                logger.warning(f"Conversation job purge not scheduled: {e}")

            yield

            # Shutdown
            # First, inside Cloud Run's 10 s between SIGTERM and SIGKILL: runs this worker leaves
            # unfinished end FAILED ("stopped") instead of RUNNING, and their failed events reach
            # their subscribers while the database is still open. At most 5 s + 2 s, and 1 s to close the bus last.
            from core.background_tasks import stop_at_shutdown
            from events.event_bus import event_bus as _shutdown_bus
            await stop_at_shutdown(timeout=5)
            await _shutdown_bus.drain(timeout=2)

            try:
                # Background conversation jobs this worker was running cannot
                # finish now: say so instead of waiting for their lease to lapse.
                from services.conversation_jobs import fail_owned_on_shutdown
                await fail_owned_on_shutdown()
            except Exception as e:
                logger.warning(f"Could not close out running conversation jobs: {e}")
            try:
                from api.v1.endpoints.mcp_agent import cleanup_mcp_singletons
                await cleanup_mcp_singletons()
                logger.info("MCP singletons cleaned up")
            except Exception as e:
                logger.warning(f"MCP cleanup: {e}")

            # Last before the database closes: events the steps above published reach their
            # subscribers, and one published from here on is reported as dropped, not lost unseen.
            await _shutdown_bus.close(timeout=1)

            await close_db()
            logger.info("Database connections closed")

        # Withhold the interactive docs and the schema on deployed boxes. The
        # published spec is the whole internal API surface (1,061 paths on GA)
        # served anonymously, which is both an information disclosure and a
        # ready-made script for anything unauthenticated on it — the Aug 7
        # enterprise-inquiry flood replayed the schema's own example payload.
        # Local and CI keep Swagger, where it earns its keep.
        from core.config import exposes_interactive_docs
        _docs = exposes_interactive_docs(self.settings)

        self.app = FastAPI(
            title=f"{self.settings.PROJECT_NAME} {self.settings.EDITION.title()} Edition",
            description=self._get_description(),
            version=self.settings.VERSION,
            openapi_url=f"{self.settings.API_V1_STR}/openapi.json" if _docs else None,
            docs_url=f"{self.settings.API_V1_STR}/docs" if _docs else None,
            redoc_url=f"{self.settings.API_V1_STR}/redoc" if _docs else None,
            lifespan=lifespan,
        )

        # Q/G/S/M fails closed: a refused save answers 503 on any route (5 Dec 2026).
        from services.workflow_governance import register_governance_handler
        register_governance_handler(self.app)
        self._add_middleware()
        self._add_routes()
    
    def _get_description(self):
        """Get edition-specific description."""
        descriptions = {
            "community": "Open source AI workflow orchestration platform",
            "business": "Enterprise workflow orchestration with advanced features",
            "enterprise": "Full-featured platform with federation and compliance"
        }
        return descriptions.get(self.settings.EDITION, "AI Workflow Orchestration")
    
    def _add_middleware(self):
        """Add middleware to the application.

        Starlette middleware order: the LAST add_middleware() call wraps
        outermost and executes FIRST on every request/response.  CORS must
        be outermost so that even error responses from inner middleware
        (Tenant, Enforcement) carry CORS headers back to the browser.
        """
        # Enforcement middleware (innermost — runs last)
        from middleware.enforcement import EnforcementMiddleware, UpgradePromptMiddleware
        self.app.add_middleware(UpgradePromptMiddleware)
        self.app.add_middleware(EnforcementMiddleware)

        # Tenant middleware (middle — sets tenant context)
        from middleware.tenant import TenantMiddleware
        self.app.add_middleware(TenantMiddleware)

        # Directly inside CORS: an unhandled exception becomes a 500 that
        # still gets CORS headers (Starlette renders its own 500 outside CORS).
        from middleware.error_boundary import ErrorBoundaryMiddleware
        self.app.add_middleware(ErrorBoundaryMiddleware)

        # CORS MUST be added LAST so it wraps outermost — ALL responses
        # (including errors from Tenant/Enforcement) get CORS headers.
        cors_origins = list(self.settings.BACKEND_CORS_ORIGINS)
        frontend = self.settings.FRONTEND_URL.rstrip("/")
        if frontend and frontend not in cors_origins:
            cors_origins.append(frontend)

        self.app.add_middleware(
            CORSMiddleware,
            allow_origins=cors_origins,
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )
        # Outermost: /api/v1/public/* gets a body cap and its own, credential-less CORS (G105).
        from middleware.public_cors import add_public_entry_middleware
        add_public_entry_middleware(self.app)
        
        # Request timing and rate limit headers middleware
        import os as _os
        slow_request_seconds = float(_os.getenv("SLOW_REQUEST_LOG_SECONDS", "10"))

        @self.app.middleware("http")
        async def add_process_time_header(request, call_next):
            import time
            start_time = time.time()
            from core.client_disconnect import call_next_unless_disconnected
            response = await call_next_unless_disconnected(request, call_next)
            process_time = time.time() - start_time
            # Wedge early-warning: surface requests that should never be slow.
            # SSE/streaming responses report header-time only, so they don't
            # false-positive here.
            if process_time > slow_request_seconds:
                logger.warning(
                    f"slow_request method={request.method} path={request.url.path} "
                    f"ms={process_time * 1000:.0f}"
                )
            response.headers["X-Process-Time"] = str(process_time)
            response.headers["X-Edition"] = self.settings.EDITION
            
            # Add rate limit headers for A2A endpoints
            if request.url.path.startswith("/api/v1/a2a/"):
                # Get rate limit info from request state if available
                if hasattr(request.state, "rate_limit_info"):
                    rate_info = request.state.rate_limit_info
                    response.headers["X-RateLimit-Limit"] = str(rate_info.get("limit", 100))
                    response.headers["X-RateLimit-Remaining"] = str(rate_info.get("remaining", 100))
                    response.headers["X-RateLimit-Reset"] = str(rate_info.get("reset", 0))
            
            return response
    

        # Outermost of all, added last: every HTTP response carries the security headers, CORS
        # preflights and error responses included (middleware/security_headers.py).
        from middleware.security_headers import SecurityHeadersMiddleware
        self.app.add_middleware(SecurityHeadersMiddleware)

        # Outside even that, added last: the client address every later layer reads (tenant
        # middleware, sign-in limits, audit IPs) comes from our own proxy's forwarded headers
        # only (middleware/trusted_proxy.py); uvicorn's proxy-header handling is off.
        from middleware.trusted_proxy import TrustedProxyMiddleware
        self.app.add_middleware(TrustedProxyMiddleware)

    def _add_routes(self):
        """Add routes to the application. Override in subclasses to add more."""
        # Root endpoint
        @self.app.get("/")
        async def root():
            return {
                "name": self.settings.PROJECT_NAME,
                "edition": self.settings.EDITION,
                "version": self.settings.VERSION,
                "docs": f"{self.settings.API_V1_STR}/docs",
            }
        
        # Health check
        @self.app.get("/health")
        async def health():
            return {
                "status": "ok",
                "edition": self.settings.EDITION,
                "version": self.settings.VERSION,
            }
        
        # Edition info
        @self.app.get("/api/v1/edition")
        async def edition():
            return {
                "edition": self.settings.EDITION,
                "features": self._get_features(),
                "version": self.settings.VERSION,
            }
        
        # Well-known agent configuration
        @self.app.get("/.well-known/agent.json")
        async def well_known_agent():
            return {
                "name": f"AICtrlNet {self.settings.EDITION.title()} Edition",
                "description": self._get_description(),
                "version": self.settings.VERSION,
                "capabilities": {
                    "workflow_orchestration": True,
                    "ai_governance": self.settings.EDITION in ["business", "enterprise"],
                    "multi_tenancy": self.settings.EDITION == "enterprise",
                    "federation": self.settings.EDITION == "enterprise",
                },
                "api": {
                    "version": "v1",
                    "base_url": self.settings.API_V1_STR,
                    # None on deployed boxes, matching the FastAPI config above —
                    # advertising routes that 404 is worse than not advertising.
                    "docs_url": self.app.docs_url,
                    "openapi_url": self.app.openapi_url,
                },
                "edition": self.settings.EDITION,
                "features": self._get_features(),
            }
        
        # Add Community routes
        self._add_community_routes()
    
    def _add_community_routes(self):
        """Add Community edition routes."""
        from api.v1 import api_router
        self.app.include_router(api_router, prefix=self.settings.API_V1_STR)
        
        # Add WebSocket routes
        self._add_websocket_routes()
    
    def _add_websocket_routes(self):
        """Add WebSocket routes for real-time features."""
        from api.v1.websocket.workflow_ws import (
            workflow_execution_websocket,
            workflow_catalog_websocket
        )
        
        # Catalog updates, registered before the {execution_id} route, which
        # would otherwise take "catalog" as an execution id; then execution updates.
        self.app.websocket("/ws/workflows/catalog")(workflow_catalog_websocket)
        self.app.websocket("/ws/workflows/{execution_id}")(workflow_execution_websocket)
    
    def _get_features(self):
        """Get edition-specific features."""
        features = {
            "community": {
                "max_workflows": 10,
                "max_adapters": 5,
                "max_users": 1,
                "ai_enabled": True,
                "custom_branding": False,
            },
            "business": {
                "max_workflows": 100,
                "max_adapters": 20,
                "max_users": 50,
                "ai_enabled": True,
                "custom_branding": True,
                "approval_workflows": True,
                "rbac": True,
            },
            "enterprise": {
                "max_workflows": -1,  # Unlimited
                "max_adapters": -1,
                "max_users": -1,
                "ai_enabled": True,
                "custom_branding": True,
                "approval_workflows": True,
                "rbac": True,
                "multi_tenant": True,
                "federation": True,
                "audit_logging": True,
            }
        }
        return features.get(self.settings.EDITION, features["community"])
    
    def get_app(self) -> FastAPI:
        """Get the FastAPI application instance."""
        from core.serving_app import set_serving_app

        set_serving_app(self.app)
        return self.app


def create_app() -> FastAPI:
    """Create and return the FastAPI application."""
    app_instance = AICtrlNetApp()
    return app_instance.get_app()