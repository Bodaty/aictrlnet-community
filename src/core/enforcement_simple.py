"""Simplified license enforcement for Community Edition."""

import logging
from dataclasses import dataclass
from typing import Dict, Any, Optional, List
from datetime import datetime, timedelta, timezone
from enum import Enum

from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func, and_

from core.config import get_deployment_type, get_settings, plan_limits_enforced
from core.cache import get_cache

logger = logging.getLogger(__name__)


class EnforcementMode(str, Enum):
    """Enforcement modes."""
    NONE = "none"       # No enforcement
    SOFT = "soft"       # Log warnings only
    STRICT = "strict"   # Block operations


class LimitType(str, Enum):
    """Types of limits that can be enforced."""
    WORKFLOWS = "workflows"
    ADAPTERS = "adapters"
    USERS = "users"
    API_CALLS = "api_calls"
    STORAGE = "storage"
    EXECUTIONS = "executions"
    SESSIONS = "sessions"
    AGENTS = "agents"


class Edition(str, Enum):
    """Available editions."""
    COMMUNITY = "community"
    TEAM = "team"
    BUSINESS_STARTER = "business_starter"
    BUSINESS_GROWTH = "business_growth"
    BUSINESS_SCALE = "business_scale"
    ENTERPRISE = "enterprise"


# Deployment edition (settings.EDITION) -> the tier whose limits apply.
_EDITION_TIERS = {
    "community": Edition.COMMUNITY,
    "team": Edition.TEAM,
    "business": Edition.BUSINESS_STARTER,  # Default business tier
    "enterprise": Edition.ENTERPRISE,
}

# Tiers from fewest seats to most, to pick a tenant's best subscription.
_TIER_ORDER = [
    Edition.COMMUNITY,
    Edition.TEAM,
    Edition.BUSINESS_STARTER,
    Edition.BUSINESS_GROWTH,
    Edition.BUSINESS_SCALE,
    Edition.ENTERPRISE,
]


def plan_tier(plan_name: Optional[str], plan_edition: Optional[str]) -> Edition:
    """The tier a subscription plan's limits come from.

    Plans named for a tier (team, business_growth, ...) are that tier; any
    other plan (community_cloud, enterprise-cloud, business_onprem, ...) gets
    its edition's tier, as a deployment of that edition would.
    """
    try:
        return Edition(plan_name)
    except ValueError:
        return _EDITION_TIERS.get((plan_edition or "").lower(), Edition.COMMUNITY)


# Hosted limits come from the tenant's plan row (plan D3): the key in
# ``subscription_plans.features`` for each limit the hosted service enforces.
PLAN_LIMIT_KEYS = {
    LimitType.WORKFLOWS: "max_workflows",
    LimitType.EXECUTIONS: "max_executions_per_month",
    LimitType.USERS: "max_users",
    LimitType.AGENTS: "max_agents",
    LimitType.ADAPTERS: "max_adapters",
}

# Plan D7 (Bobby, 4 Dec): a hosted tenant with no current subscription gets this
# plan's limits; never unlimited.
NO_PLAN_FALLBACK = "community_cloud"

# A limit of -1 is unlimited (the plan rows' convention).
UNLIMITED = -1


def plan_limits_on() -> bool:
    """Limits come from the tenant's plan: the hosted service, with
    PLAN_LIMITS_ENFORCED switched on. Otherwise every limit takes the path it
    took before Phase C."""
    return get_deployment_type() == "cloud" and plan_limits_enforced()


@dataclass(frozen=True)
class ResolvedLimit:
    """A tenant's limit and where it came from.

    source: "grandfathered" (hosted default-tenant), "override"
    (tenant_limit_overrides), "plan" (the tenant's current plan rows),
    "no_plan" (D7's fallback row), or "edition" (self-hosted).
    """

    limit: int
    source: str
    plan_name: Optional[str] = None


async def resolve_limit(db: AsyncSession, tenant_id: Optional[str], limit_type: LimitType) -> Optional[ResolvedLimit]:
    """The hosted limit for ``tenant_id``, or None on self-hosted (the edition path applies).

    On hosted, in order:
    1. ``default-tenant`` is grandfathered: unlimited (plan D2).
    2. A current ``tenant_limit_overrides`` row wins.
    3. The tenant's current plans (active, trialing, or past due within the
       grace period): the most generous value of the limit's key among them.
       A plan row missing the key is a configuration error: it is logged and
       the plan's tier from ``EDITION_LIMITS`` applies, never unlimited.
    4. No current plan: the ``community_cloud`` row (D7).
    """
    if not plan_limits_on():
        return None
    from core.tenant_context import DEFAULT_TENANT_ID

    if tenant_id in (None, DEFAULT_TENANT_ID):
        return ResolvedLimit(UNLIMITED, "grandfathered")

    from models.enforcement import TenantLimitOverride

    now = datetime.utcnow()
    override = (await db.execute(
        select(TenantLimitOverride.limit_value).where(
            TenantLimitOverride.tenant_id == tenant_id,
            TenantLimitOverride.limit_type == limit_type.value,
            (TenantLimitOverride.expires_at.is_(None)) | (TenantLimitOverride.expires_at > now),
        )
    )).scalar_one_or_none()
    if override is not None:
        return ResolvedLimit(override, "override")

    key = PLAN_LIMIT_KEYS.get(limit_type)
    if key is None:
        return ResolvedLimit(UNLIMITED, "plan")  # not a hosted limit (G87)

    from mcp_server.plan_gate import active_tenant_plans
    from models.subscription import SubscriptionPlan

    current = await active_tenant_plans(db, tenant_id)
    names = [name for name, _ in current] or [NO_PLAN_FALLBACK]
    rows = {name: (edition, features or {}) for name, edition, features in (await db.execute(
        select(SubscriptionPlan.name, SubscriptionPlan.edition, SubscriptionPlan.features)
        .where(SubscriptionPlan.name.in_(names))
    )).all()}

    best: Optional[ResolvedLimit] = None
    source = "plan" if current else "no_plan"
    for name in names:
        edition, features = rows.get(name, (None, {}))
        value = features.get(key)
        if not isinstance(value, int) or isinstance(value, bool):
            logger.error("Plan %r has no %s; its tier's limit applies", name, key)
            tier = plan_tier(name, edition) if name in rows else Edition.COMMUNITY
            value = LicenseEnforcer.EDITION_LIMITS[tier].get(limit_type, 0)
        candidate = ResolvedLimit(value, source, name)
        if best is None or best.limit != UNLIMITED and (value == UNLIMITED or value > best.limit):
            best = candidate
    return best


class LimitExceededException(Exception):
    """Raised when a limit is exceeded in strict mode."""

    def __init__(self, limit_type: LimitType, current: int, limit: int,
                 edition: str = "community"):
        self.limit_type = limit_type
        self.current = current
        self.limit = limit
        self.status_code = 402  # Payment Required
        self.detail = {
            "error": "limit_exceeded",
            "limit_type": limit_type.value,
            "current": current,
            "limit": limit,
            "edition": edition,
            "message": f"You have reached the limit of {limit} {limit_type.value}",
            "upgrade_url": UPGRADE_URL,
        }
        super().__init__(self.detail["message"])


# Mapping of features to their minimum required edition
FEATURE_REQUIRED_EDITION = {
    # Team features
    "team_collaboration": Edition.TEAM,
    "shared_workspaces": Edition.TEAM,
    "team_management": Edition.TEAM,
    # Business Starter features
    "business_adapters": Edition.BUSINESS_STARTER,
    "approval_workflows": Edition.BUSINESS_STARTER,
    "rbac": Edition.BUSINESS_STARTER,
    "email_support": Edition.BUSINESS_STARTER,
    "sla_99_9": Edition.BUSINESS_STARTER,
    "ai_governance": Edition.BUSINESS_STARTER,
    "a2a_protocol": Edition.BUSINESS_STARTER,
    "sla_monitoring": Edition.BUSINESS_STARTER,
    "organization_management": Edition.BUSINESS_STARTER,
    "template_discovery": Edition.BUSINESS_STARTER,
    "subscription_licensing": Edition.BUSINESS_STARTER,
    # Business Growth features
    "custom_branding": Edition.BUSINESS_GROWTH,
    "advanced_analytics": Edition.BUSINESS_GROWTH,
    "priority_support": Edition.BUSINESS_GROWTH,
    "ml_enhanced_features": Edition.BUSINESS_GROWTH,
    "learning_loops": Edition.BUSINESS_GROWTH,
    "agent_performance_analytics": Edition.BUSINESS_GROWTH,
    "oauth2_oidc": Edition.BUSINESS_GROWTH,
    "phone_support": Edition.BUSINESS_GROWTH,
    # Business Scale features
    "api_access": Edition.BUSINESS_SCALE,
    "dedicated_support": Edition.BUSINESS_SCALE,
    "sla_99_95": Edition.BUSINESS_SCALE,
    "dedicated_account_manager": Edition.BUSINESS_SCALE,
    # Enterprise features
    "enterprise_adapters": Edition.ENTERPRISE,
    "multi_tenant": Edition.ENTERPRISE,
    "federation": Edition.ENTERPRISE,
    "compliance": Edition.ENTERPRISE,
    "custom_contracts": Edition.ENTERPRISE,
    "24_7_support": Edition.ENTERPRISE,
    "sla_99_99": Edition.ENTERPRISE,
    "audit_logging": Edition.ENTERPRISE,
    "saml_sso": Edition.ENTERPRISE,
    "geographic_routing": Edition.ENTERPRISE,
    "cross_tenant_workflows": Edition.ENTERPRISE,
    "dedicated_infrastructure": Edition.ENTERPRISE,
}

# Human-readable names for features
FEATURE_DISPLAY_NAMES = {
    # Team
    "team_collaboration": "Team Collaboration",
    "shared_workspaces": "Shared Workspaces",
    # Business Starter
    "approval_workflows": "Approval Workflows",
    "business_adapters": "Business Adapters",
    "rbac": "Role-Based Access Control",
    "ai_governance": "AI Governance & Risk Assessment",
    "a2a_protocol": "Google A2A Protocol",
    "sla_monitoring": "SLA Monitoring & Enforcement",
    "organization_management": "Organization Management",
    "team_management": "Team Management",
    "template_discovery": "ML Template Discovery",
    "subscription_licensing": "Subscription & Licensing",
    # Business Growth
    "advanced_analytics": "Advanced Analytics",
    "custom_branding": "Custom Branding",
    "ml_enhanced_features": "ML-Enhanced Features",
    "learning_loops": "Learning Loops",
    "agent_performance_analytics": "Agent Performance Analytics",
    "oauth2_oidc": "OAuth2/OIDC Integration",
    "phone_support": "Phone Support",
    # Business Scale
    "api_access": "API Access",
    "dedicated_account_manager": "Dedicated Account Manager",
    # Enterprise
    "multi_tenant": "Multi-Tenant Support",
    "federation": "Federation",
    "compliance": "Compliance Suite",
    "enterprise_adapters": "Enterprise Adapters",
    "audit_logging": "Audit Logging",
    "saml_sso": "SAML 2.0 SSO",
    "geographic_routing": "Geographic Routing",
    "cross_tenant_workflows": "Cross-Tenant Workflows",
    "dedicated_infrastructure": "Dedicated Infrastructure",
}

# Human-readable names for editions
EDITION_DISPLAY_NAMES = {
    Edition.COMMUNITY: "Community",
    Edition.TEAM: "Team",
    Edition.BUSINESS_STARTER: "Business Starter",
    Edition.BUSINESS_GROWTH: "Business Growth",
    Edition.BUSINESS_SCALE: "Business Scale",
    Edition.ENTERPRISE: "Enterprise",
}

UPGRADE_URL = "https://aictrlnet.com/pricing"


def get_feature_upgrade_info(feature: str, current_edition: Edition) -> Dict[str, Any]:
    """Build an enhanced 403 response body for a feature gate."""
    required_edition = FEATURE_REQUIRED_EDITION.get(feature, Edition.BUSINESS_STARTER)
    display_name = FEATURE_DISPLAY_NAMES.get(feature, feature.replace("_", " ").title())
    required_display = EDITION_DISPLAY_NAMES.get(required_edition, required_edition.value)

    return {
        "error": "feature_not_available",
        "feature": feature,
        "message": f"{display_name} is available in {required_display} Edition",
        "edition": current_edition.value,
        "required_edition": required_edition.value,
        "upgrade_url": UPGRADE_URL,
    }


class LicenseEnforcer:
    """Simplified license enforcement for Community Edition."""

    # Edition limits
    EDITION_LIMITS = {
        Edition.COMMUNITY: {
            LimitType.WORKFLOWS: 10,
            LimitType.ADAPTERS: 5,
            LimitType.USERS: 1,
            LimitType.API_CALLS: 10000,
            LimitType.STORAGE: 1024,  # 1GB in MB
            LimitType.EXECUTIONS: 1000,
            LimitType.SESSIONS: 5,
            LimitType.AGENTS: 2,
        },
        Edition.TEAM: {
            LimitType.WORKFLOWS: 30,
            LimitType.ADAPTERS: 10,
            LimitType.USERS: 3,
            LimitType.API_CALLS: 100000,
            LimitType.STORAGE: 10240,  # 10GB
            LimitType.EXECUTIONS: 10000,
            LimitType.SESSIONS: 20,
            LimitType.AGENTS: 5,
        },
        Edition.BUSINESS_STARTER: {
            LimitType.WORKFLOWS: 100,
            LimitType.ADAPTERS: 20,
            LimitType.USERS: 5,
            LimitType.API_CALLS: 1000000,
            LimitType.STORAGE: 10240,  # 10GB
            LimitType.EXECUTIONS: 10000,
            LimitType.SESSIONS: 50,
            LimitType.AGENTS: 10,
        },
        Edition.BUSINESS_GROWTH: {
            LimitType.WORKFLOWS: 500,
            LimitType.ADAPTERS: 50,
            LimitType.USERS: 20,
            LimitType.API_CALLS: 5000000,
            LimitType.STORAGE: 204800,  # 200GB
            LimitType.EXECUTIONS: 50000,
            LimitType.SESSIONS: 200,
            LimitType.AGENTS: 25,
        },
        Edition.BUSINESS_SCALE: {
            LimitType.WORKFLOWS: 1000,
            LimitType.ADAPTERS: 999999,  # Unlimited
            LimitType.USERS: 50,
            LimitType.API_CALLS: 20000000,
            LimitType.STORAGE: 512000,  # 500GB
            LimitType.EXECUTIONS: 100000,
            LimitType.SESSIONS: 500,
            LimitType.AGENTS: 50,
        },
        Edition.ENTERPRISE: {
            LimitType.WORKFLOWS: 999999,  # Unlimited
            LimitType.ADAPTERS: 999999,
            LimitType.USERS: 999999,
            LimitType.API_CALLS: 999999999,
            LimitType.STORAGE: 999999999,
            LimitType.EXECUTIONS: 999999999,
            LimitType.SESSIONS: 999999,
            LimitType.AGENTS: 999999,
        }
    }
    
    # Edition features (accretive — each tier includes all features from lower tiers)
    EDITION_FEATURES = {
        Edition.COMMUNITY: [
            "basic_workflows",
            "core_adapters",
            "single_user",
            "community_support",
        ],
        Edition.TEAM: [
            "basic_workflows",
            "core_adapters",
            "community_support",
            "team_collaboration",
            "shared_workspaces",
            "team_management",
        ],
        Edition.BUSINESS_STARTER: [
            "basic_workflows",
            "core_adapters",
            "business_adapters",
            "approval_workflows",
            "rbac",
            "email_support",
            "sla_99_9",
            "ai_governance",
            "a2a_protocol",
            "sla_monitoring",
            "organization_management",
            "team_management",
            "template_discovery",
            "subscription_licensing",
        ],
        Edition.BUSINESS_GROWTH: [
            "basic_workflows",
            "core_adapters",
            "business_adapters",
            "approval_workflows",
            "rbac",
            "email_support",
            "sla_99_9",
            "ai_governance",
            "a2a_protocol",
            "sla_monitoring",
            "organization_management",
            "team_management",
            "template_discovery",
            "subscription_licensing",
            "custom_branding",
            "advanced_analytics",
            "priority_support",
            "ml_enhanced_features",
            "learning_loops",
            "agent_performance_analytics",
            "oauth2_oidc",
            "phone_support",
        ],
        Edition.BUSINESS_SCALE: [
            "basic_workflows",
            "core_adapters",
            "business_adapters",
            "approval_workflows",
            "rbac",
            "email_support",
            "sla_99_9",
            "ai_governance",
            "a2a_protocol",
            "sla_monitoring",
            "organization_management",
            "team_management",
            "template_discovery",
            "subscription_licensing",
            "custom_branding",
            "advanced_analytics",
            "priority_support",
            "ml_enhanced_features",
            "learning_loops",
            "agent_performance_analytics",
            "oauth2_oidc",
            "phone_support",
            "api_access",
            "dedicated_support",
            "sla_99_95",
            "dedicated_account_manager",
        ],
        Edition.ENTERPRISE: [
            "basic_workflows",
            "core_adapters",
            "business_adapters",
            "enterprise_adapters",
            "approval_workflows",
            "rbac",
            "email_support",
            "sla_99_9",
            "ai_governance",
            "a2a_protocol",
            "sla_monitoring",
            "organization_management",
            "team_management",
            "template_discovery",
            "subscription_licensing",
            "custom_branding",
            "advanced_analytics",
            "priority_support",
            "ml_enhanced_features",
            "learning_loops",
            "agent_performance_analytics",
            "oauth2_oidc",
            "phone_support",
            "api_access",
            "dedicated_support",
            "sla_99_95",
            "dedicated_account_manager",
            "multi_tenant",
            "federation",
            "compliance",
            "custom_contracts",
            "24_7_support",
            "sla_99_99",
            "audit_logging",
            "saml_sso",
            "geographic_routing",
            "cross_tenant_workflows",
            "dedicated_infrastructure",
        ],
    }
    
    def __init__(
        self,
        db: AsyncSession,
        mode: Optional[EnforcementMode] = None
    ):
        self.db = db
        self.settings = get_settings()
        
        # Determine enforcement mode
        if mode:
            self.mode = mode
        else:
            # Default to NONE for community edition
            self.mode = EnforcementMode.NONE
        
        self.cache = None  # Will be initialized on first use
        logger.info(f"License enforcer initialized in {self.mode.value} mode")
    
    async def check_limit(
        self,
        tenant_id: str,
        limit_type: LimitType,
        increment: int = 0
    ) -> Dict[str, Any]:
        """Check if operation would exceed limit."""
        
        # In NONE mode, always allow
        if self.mode == EnforcementMode.NONE:
            return {
                "allowed": True,
                "current": 0,
                "limit": 999999,
                "percentage": 0.0,
                "warning": None
            }
        
        # Get tenant info and limits
        tenant_info = await self._get_tenant_info(tenant_id)
        edition = Edition(tenant_info["edition"])
        resolved = await resolve_limit(self.db, tenant_id, limit_type)
        if resolved is not None:
            if resolved.limit == UNLIMITED:
                return {"allowed": True, "current": 0, "limit": UNLIMITED, "percentage": 0.0,
                        "warning": None, "source": resolved.source, "plan": resolved.plan_name}
            limit = resolved.limit
            label = resolved.plan_name or edition.value
        else:
            if limit_type == LimitType.USERS:
                edition = await self._user_cap_tier(tenant_id) or edition
            limit = self.EDITION_LIMITS[edition].get(limit_type, 999999)
            label = edition.value
        
        # Get current usage (mock data for community edition)
        current = await self._get_current_usage(tenant_id, limit_type)
        projected = current + increment
        percentage = (projected / limit * 100) if limit > 0 else 0
        
        # Check if limit would be exceeded
        would_exceed = projected > limit
        
        result = {
            "allowed": not would_exceed,
            "current": current,
            "limit": limit,
            "percentage": round(percentage, 1),
            "warning": None
        }
        
        # Add warnings if approaching limit
        if percentage >= 80 and not would_exceed:
            result["warning"] = f"Approaching limit: {current}/{limit} {limit_type.value} used"
        elif would_exceed:
            result["warning"] = f"Limit exceeded: {projected} would exceed limit of {limit}"
        
        # In STRICT mode, raise exception if limit exceeded
        if self.mode == EnforcementMode.STRICT and would_exceed:
            raise LimitExceededException(limit_type, current, limit, edition=label)
        
        return result
    
    async def check_feature(self, tenant_id: str, feature: str) -> bool:
        """Check if tenant has access to a feature."""
        
        # In NONE mode, all features available
        if self.mode == EnforcementMode.NONE:
            return True
        
        tenant_info = await self._get_tenant_info(tenant_id)
        edition = Edition(tenant_info["edition"])
        
        return feature in self.EDITION_FEATURES.get(edition, [])
    
    async def get_usage_summary(self, tenant_id: str) -> Dict[str, Any]:
        """Get usage summary for tenant."""
        
        tenant_info = await self._get_tenant_info(tenant_id)
        edition = Edition(tenant_info["edition"])
        limits = dict(self.EDITION_LIMITS[edition])
        user_cap_tier = await self._user_cap_tier(tenant_id)
        if user_cap_tier:
            limits[LimitType.USERS] = self.EDITION_LIMITS[user_cap_tier][LimitType.USERS]
        
        summary = {}
        for limit_type in LimitType:
            if limit_type in limits:
                current = await self._get_current_usage(tenant_id, limit_type)
                limit = limits[limit_type]
                summary[limit_type.value] = {
                    "current": current,
                    "limit": limit,
                    "percentage": round((current / limit * 100) if limit > 0 else 0, 1)
                }
        
        return {
            "tenant_id": tenant_id,
            "edition": edition.value,
            "usage": summary,
            "features": self.EDITION_FEATURES[edition]
        }
    
    async def _get_tenant_info(self, tenant_id: str) -> Dict[str, Any]:
        """Get tenant information - uses actual edition from settings."""
        
        # Get the actual edition from settings
        edition = _EDITION_TIERS.get(self.settings.EDITION.lower(), Edition.COMMUNITY)
        
        return {
            "id": tenant_id,
            "edition": edition.value,
            "created_at": datetime.utcnow().isoformat()
        }
    
    async def _user_cap_tier(self, tenant_id: Optional[str]) -> Optional[Edition]:
        """The tier the tenant's seats come from: its best current subscription.

        None when the tenant has no subscription (a self-hosted deployment, for
        one), and the deployment's edition applies.
        """
        if not tenant_id:
            return None
        from mcp_server.plan_gate import active_tenant_plans

        tiers = [plan_tier(name, edition) for name, edition in await active_tenant_plans(self.db, tenant_id)]
        return max(tiers, key=_TIER_ORDER.index) if tiers else None

    async def _get_current_usage(self, tenant_id: str, limit_type: LimitType) -> int:
        """Get current usage from real database counts."""
        try:
            if limit_type == LimitType.WORKFLOWS:
                from models.community_complete import WorkflowDefinition
                query = select(func.count(WorkflowDefinition.id))
                if tenant_id:
                    query = query.where(WorkflowDefinition.tenant_id == tenant_id)
                return await self.db.scalar(query) or 0

            elif limit_type == LimitType.ADAPTERS and plan_limits_on():
                # The tenant's saved adapter configurations: every row carries
                # its tenant (ac1tn2rl3s4); platform ('system') keys count for none.
                from models.adapter_config import UserAdapterConfig
                query = (select(func.count(UserAdapterConfig.id))
                         .where(UserAdapterConfig.tenant_id == tenant_id))
                return await self.db.scalar(query) or 0
            elif limit_type == LimitType.ADAPTERS:
                from models.community_complete import Adapter
                # Adapter model has no tenant_id — count is global
                query = select(func.count(Adapter.id)).where(Adapter.enabled.is_(True))
                return await self.db.scalar(query) or 0

            elif limit_type == LimitType.USERS:
                from models.user import User
                query = select(func.count(User.id)).where(User.is_active == True)
                if tenant_id:
                    query = query.where(User.tenant_id == tenant_id)
                return await self.db.scalar(query) or 0

            elif limit_type == LimitType.EXECUTIONS:
                from models.workflow_execution import WorkflowExecution
                # Count executions in current month
                # created_at is a naive UTC column: compare it with a naive UTC
                # month start. An aware one made the query fail, and the
                # failure below counted as 0 runs, so no run was ever refused.
                month_start = datetime.utcnow().replace(day=1, hour=0, minute=0, second=0, microsecond=0)
                query = select(func.count(WorkflowExecution.id)).where(
                    WorkflowExecution.created_at >= month_start
                )
                if tenant_id:
                    query = query.where(WorkflowExecution.tenant_id == tenant_id)
                return await self.db.scalar(query) or 0

            elif limit_type == LimitType.API_CALLS:
                from models.usage_metrics import UsageMetric
                now = datetime.now(timezone.utc)
                query = select(func.coalesce(func.sum(UsageMetric.api_calls_month), 0)).where(
                    and_(
                        UsageMetric.tenant_id == (tenant_id or "community"),
                        UsageMetric.period_end >= now,
                    )
                )
                return await self.db.scalar(query) or 0

            elif limit_type == LimitType.STORAGE:
                from models.usage_metrics import UsageMetric
                query = select(func.coalesce(func.max(UsageMetric.storage_bytes), 0)).where(
                    UsageMetric.tenant_id == (tenant_id or "community")
                )
                storage_bytes = await self.db.scalar(query) or 0
                return storage_bytes // (1024 * 1024)  # Convert bytes to MB

            elif limit_type == LimitType.SESSIONS:
                # The tenant's live conversation sessions: its users' sessions not ended and active in
                # the last 24 hours (sessions are rarely ended, so "not ended" alone reads high). Bridge
                # connections were counted here, every tenant's, though they are the platform operator's.
                if not tenant_id:
                    return 0
                from models.conversation import ConversationSession
                from models.user import User
                query = select(func.count(ConversationSession.id)).where(
                    ConversationSession.ended_at.is_(None),
                    ConversationSession.last_activity >= datetime.utcnow() - timedelta(hours=24),
                    ConversationSession.user_id.in_(select(User.id).where(User.tenant_id == tenant_id)),
                )
                return await self.db.scalar(query) or 0

            elif limit_type == LimitType.AGENTS and plan_limits_on():
                # The tenant's agents that have an owner (D6, D8): the
                # tenant's system agents use no seat.
                from models.iam import IAMAgent
                query = select(func.count(IAMAgent.id)).where(
                    IAMAgent.tenant_id == tenant_id, IAMAgent.owner_user_id.isnot(None))
                return await self.db.scalar(query) or 0
            elif limit_type == LimitType.AGENTS:
                # Try to count agent pods if available (Business edition)
                try:
                    from models.community_complete import Task, TaskStatus
                    query = select(func.count(Task.id)).where(
                        Task.status == TaskStatus.IN_PROGRESS
                    )
                    if tenant_id:
                        query = query.where(Task.tenant_id == tenant_id)
                    return await self.db.scalar(query) or 0
                except Exception:
                    return 0

            return 0

        except Exception as e:
            # Counting 0 lets the request through: say so loudly.
            logger.error(f"Error getting usage for {limit_type.value}: {e}, returning 0")
            return 0
    
    def _get_upgrade_path(self, current_edition: str) -> Dict[str, Any]:
        """Get upgrade options from current edition."""
        
        upgrade_options = []
        
        if current_edition == "community":
            upgrade_options = [
                {
                    "edition": "business_starter",
                    "price": "$599/month",
                    "highlights": [
                        "100 workflows",
                        "20 adapters",
                        "5 users",
                        "Email support",
                        "99.9% uptime SLA",
                        "2 hrs/mo expert assistance"
                    ]
                },
                {
                    "edition": "business_growth",
                    "price": "$1,499/month",
                    "highlights": [
                        "500 workflows",
                        "50 adapters",
                        "20 users",
                        "Priority support",
                        "Advanced analytics",
                        "5 hrs/mo expert assistance"
                    ]
                }
            ]
        elif current_edition in ["business_starter", "business_growth"]:
            upgrade_options = [
                {
                    "edition": "business_scale",
                    "price": "$2,499/month",
                    "highlights": [
                        "1,000 workflows",
                        "Unlimited adapters",
                        "50 users",
                        "Dedicated support",
                        "API access",
                        "8 hrs/mo expert assistance"
                    ]
                },
                {
                    "edition": "enterprise",
                    "price": "Contact Sales",
                    "highlights": [
                        "Unlimited everything",
                        "Multi-tenant",
                        "24/7 support",
                        "Custom contracts"
                    ]
                }
            ]
        elif current_edition == "business_scale":
            upgrade_options = [
                {
                    "edition": "enterprise",
                    "price": "Contact Sales",
                    "highlights": [
                        "Unlimited everything",
                        "Multi-tenant support",
                        "24/7 phone support",
                        "Custom contracts",
                        "Professional services"
                    ]
                }
            ]
        
        return {
            "current_edition": current_edition,
            "upgrade_options": upgrade_options,
            "contact_sales": current_edition in ["business_scale", "enterprise"]
        }