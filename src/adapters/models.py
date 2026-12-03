"""Adapter models and schemas."""

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Union
from pydantic import BaseModel, Field
import uuid


class AdapterCategory(str, Enum):
    """Categories of adapters."""
    AI = "ai"
    AI_AGENT = "ai_agent"
    COMMUNICATION = "communication"
    DATABASE = "database"
    HUMAN = "human"
    PAYMENT = "payment"
    DATA = "data"
    INTEGRATION = "integration"
    UTILITY = "utility"
    # A-28: Business/Enterprise adapter constructors assign these categories
    # (jira/hubspot/salesforce; the compliance and industry adapters). They were
    # missing from the base enum, so those adapters raised AttributeError at
    # construction. The enum is a plain str-Enum (no DB column), so adding is safe.
    BUSINESS = "business"
    COMPLIANCE = "compliance"
    INDUSTRY = "industry"


class Edition(str, Enum):
    """Edition types."""
    COMMUNITY = "community"
    BUSINESS = "business"
    ENTERPRISE = "enterprise"


class AdapterStatus(str, Enum):
    """Adapter status."""
    INITIALIZING = "initializing"
    READY = "ready"
    BUSY = "busy"
    ERROR = "error"
    DISABLED = "disabled"


class AdapterCapability(BaseModel):
    """A capability provided by an adapter."""
    name: str
    description: str
    category: str = "general"
    
    # Parameters for this capability
    parameters: Dict[str, Any] = {}
    required_parameters: List[str] = []
    
    # Response format
    response_format: Dict[str, Any] = {}
    
    # Performance characteristics
    async_supported: bool = True
    estimated_duration_seconds: Optional[float] = None
    rate_limit: Optional[int] = None  # requests per minute

    # Whether calling it twice does no more than calling it once (a read, a search, a generation
    # with no side effect). Only an idempotent capability is retried; anything else (a send, a
    # create, a payment) is attempted once, so a retry can never duplicate it.
    idempotent: bool = False
    
    # Cost information
    cost_per_request: Optional[float] = None
    cost_currency: str = "USD"


class AdapterConfig(BaseModel):
    """Configuration for an adapter.
    
    NOTE: This is the Pydantic model for adapter registry metadata.
    For user-specific adapter configurations stored in the database,
    see models.adapter_config.UserAdapterConfig (SQLAlchemy model).
    
    This model defines the configuration structure for adapter instances
    in the registry, NOT user-specific settings.
    """
    # Basic info
    name: str
    version: str = "1.0.0"
    description: Optional[str] = None
    category: AdapterCategory

    # Authentication
    api_key: Optional[str] = None
    api_secret: Optional[str] = None
    credentials: Dict[str, Any] = {}
    
    # Connection settings
    base_url: Optional[str] = None
    timeout_seconds: int = 30
    max_retries: int = 3
    retry_delay_seconds: int = 1
    
    # Rate limiting
    rate_limit_per_minute: Optional[int] = None
    concurrent_requests: int = 10
    
    # Feature flags
    features: Dict[str, bool] = {}
    
    # Edition requirements
    required_edition: str = "community"
    
    # Custom settings
    custom_config: Dict[str, Any] = {}


class AdapterMetrics(BaseModel):
    """Runtime metrics for an adapter."""
    total_requests: int = 0
    successful_requests: int = 0
    failed_requests: int = 0
    
    average_response_time_ms: float = 0.0
    last_response_time_ms: Optional[float] = None
    
    total_cost: float = 0.0
    
    last_used: Optional[datetime] = None
    last_error: Optional[str] = None
    last_error_time: Optional[datetime] = None
    
    # Rate limiting
    requests_this_minute: int = 0
    minute_start: datetime = Field(default_factory=datetime.utcnow)


class AdapterRequest(BaseModel):
    """Request to an adapter."""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    capability: str
    parameters: Dict[str, Any] = {}
    
    # Request metadata
    user_id: Optional[str] = None
    session_id: Optional[str] = None
    request_id: Optional[str] = None
    
    # Options
    timeout_override: Optional[int] = None
    # A caller's cap on attempts (1: no retry, e.g. when the caller falls back itself). It can lower
    # what the capability allows, never raise it: a non-idempotent capability is attempted once.
    max_attempts: Optional[int] = None
    # A caller that handles adapter exceptions itself (the AI step: its fallback, its on_error
    # output's error_type) gets the original exception back instead of an error response.
    raise_errors: bool = False
    priority: str = "normal"  # low, normal, high
    
    # Context
    context: Dict[str, Any] = {}

    # Explicit sampling and structured input/output. Adapters that support them
    # apply them over anything in `parameters`; None means "not specified".
    temperature: Optional[float] = None
    response_format: Optional[Dict[str, Any]] = None
    images: Optional[List[str]] = None  # base64, no data-URI prefix
    # A reasoning model's thinking pass: False turns it off, True asks for it,
    # None leaves the provider's default. Adapters without the switch ignore it.
    think: Optional[bool] = None

    # Set for steps of a workflow marked `phi: true`. Under PHI mode such a
    # request is refused unless it carries an explicit temperature.
    phi_pipeline: bool = False


class AdapterResponse(BaseModel):
    """Response from an adapter."""
    request_id: str
    capability: str
    status: str = "success"  # success, error, partial
    
    # Response data
    data: Any = None
    error: Optional[str] = None
    error_code: Optional[str] = None
    
    # Metadata
    duration_ms: float
    cost: Optional[float] = None
    tokens_used: Optional[int] = None
    
    # Additional info
    metadata: Dict[str, Any] = {}
    warnings: List[str] = []


class AdapterInfo(BaseModel):
    """Information about a registered adapter."""
    id: str
    name: str
    category: AdapterCategory
    version: str
    description: Optional[str] = None
    
    # Status
    status: AdapterStatus
    status_message: Optional[str] = None
    
    # Capabilities
    capabilities: List[AdapterCapability] = []
    
    # Configuration
    required_config: List[str] = []
    optional_config: List[str] = []
    
    # Edition and availability
    required_edition: str = "community"
    available: bool = True
    availability_message: Optional[str] = None
    
    # Metrics
    metrics: AdapterMetrics = Field(default_factory=AdapterMetrics)
    
    # Registration
    registered_at: datetime = Field(default_factory=datetime.utcnow)
    last_health_check: Optional[datetime] = None

def probe_config(name: str, category: "AdapterCategory" = None) -> "AdapterConfig":
    """A config for building an adapter only to read its capabilities or probe its health.

    No credentials: an adapter that needs them reports itself unavailable, which is the truth for
    an adapter nobody configured. Callers built these probes as ``adapter_class({})``, which every
    adapter refuses (a dict has no .name), so every probe failed (3 Dec 2026).
    """
    return AdapterConfig(name=name, category=category or AdapterCategory.AI)
