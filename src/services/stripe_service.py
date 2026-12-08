"""Stripe payment processing service.

Production-ready implementation that:
- Uses pre-created Stripe Price IDs (no dynamic product/price creation)
- Handles invoice.paid and invoice.payment_failed for subscription renewals
- Properly manages subscription lifecycle and user access
"""

import logging
import uuid
from typing import Dict, Any, Optional
from datetime import datetime, timedelta
from decimal import Decimal
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from core.config import get_settings
from models.subscription import Subscription, SubscriptionPlan, PaymentMethod, SubscriptionStatus
from models import User
from core.exceptions import InvalidRequest

logger = logging.getLogger(__name__)


# Plan to Stripe Price ID mapping (monthly). Plan names match the seed
# (business_starter / business_growth / business_scale / enterprise) — previously
# this map said 'business_pro' but the seed creates 'business_growth', so any
# real call resolved to a missing price ID.
PLAN_PRICE_MAP = {
    "business_starter": "STRIPE_PRICE_BUSINESS_STARTER",
    "business_growth": "STRIPE_PRICE_BUSINESS_GROWTH",
    "business_scale": "STRIPE_PRICE_BUSINESS_SCALE",
    "enterprise": "STRIPE_PRICE_ENTERPRISE",
}

# Plan to Stripe Price ID mapping (annual)
PLAN_PRICE_MAP_ANNUAL = {
    "business_starter": "STRIPE_PRICE_BUSINESS_STARTER_ANNUAL",
    "business_growth": "STRIPE_PRICE_BUSINESS_GROWTH_ANNUAL",
    "business_scale": "STRIPE_PRICE_BUSINESS_SCALE_ANNUAL",
    "enterprise": "STRIPE_PRICE_ENTERPRISE_ANNUAL",
}


# Plans a customer can buy by card (core/plan_catalog.py).
from core.plan_catalog import SELF_SERVE_PLANS  # noqa: E402
from core.utc import as_utc, utc_now

BILLABLE_STATUSES = (
    SubscriptionStatus.ACTIVE,
    SubscriptionStatus.TRIALING,
    SubscriptionStatus.PAST_DUE,
)


_NOT_SELF_SERVE = (
    "Plan '{plan}' is not sold by card checkout. Business Starter, Growth and Scale "
    "are; Enterprise, On-Premise and Government are contact-sales."
)


PLAN_NOT_BUYABLE = "This plan isn't available to buy right now"


def missing_price_settings(settings) -> Dict[str, Any]:
    """The Stripe settings card checkout needs and lacks, by name (never a value).

    A card plan with no monthly price can't be bought (``unbuyable_plans``); one with no annual
    price sells annual at the monthly price.
    """
    missing, unbuyable = [], []
    for plan in SELF_SERVE_PLANS:
        for mapping in (PLAN_PRICE_MAP, PLAN_PRICE_MAP_ANNUAL):
            env_var = mapping.get(plan)
            if env_var and not getattr(settings, env_var, ""):
                missing.append(env_var)
                if mapping is PLAN_PRICE_MAP:
                    unbuyable.append(plan)
    if not getattr(settings, "STRIPE_SECRET_KEY", ""):
        missing.insert(0, "STRIPE_SECRET_KEY")
        unbuyable = list(SELF_SERVE_PLANS)
    return {"missing_settings": missing, "unbuyable_plans": unbuyable}


class CheckoutRequiredError(ValueError):
    """The user has no Stripe subscription to change; they must check out first."""


# _event_tenant: the event names a subscription and a buyer in different tenants.
_REFUSED = object()

class StripeService:
    """Service for handling Stripe payment operations.

    This service uses pre-created Stripe Price IDs to avoid creating
    duplicate products/prices on every checkout. Create your products
    and prices in the Stripe Dashboard, then configure the price IDs
    in your environment variables.
    """

    def __init__(self, db: AsyncSession):
        self.db = db
        self.settings = get_settings()
        self._stripe = None

    def _get_stripe(self):
        """Get Stripe client (lazy initialization)."""
        if not self._stripe:
            try:
                import stripe
                stripe.api_key = self.settings.STRIPE_SECRET_KEY
                self._stripe = stripe
            except ImportError:
                raise RuntimeError("stripe package not installed. Run: pip install stripe")
        return self._stripe

    def _get_price_id(self, plan: str, billing_period: str = "monthly") -> str:
        """Get Stripe Price ID for a plan and billing period from configuration."""
        if billing_period in ("annual", "yearly"):
            env_var = PLAN_PRICE_MAP_ANNUAL.get(plan)
            if env_var:
                price_id = getattr(self.settings, env_var, "")
                if price_id:
                    return price_id
            # Fall back to monthly if annual not configured
            logger.warning(f"Annual price not configured for {plan}, falling back to monthly")

        env_var = PLAN_PRICE_MAP.get(plan)
        if not env_var:
            raise InvalidRequest(f"Unknown plan: {plan}")

        price_id = getattr(self.settings, env_var, "")
        if not price_id:
            # The buyer gets a sentence and a reference; the plan and the setting to fill in go to
            # the log under the same reference and to GET /health/billing.
            ref = uuid.uuid4().hex[:12]
            logger.error("Checkout refused: plan %s has no Stripe price; set %s [ref %s]",
                         plan, env_var, ref)
            raise InvalidRequest(f"{PLAN_NOT_BUYABLE} (ref {ref})")
        return price_id

    def _plan_for_price_id(self, price_id: Optional[str]) -> Optional[str]:
        """Reverse-map a configured Stripe Price ID to its plan name."""
        if not price_id:
            return None
        for mapping in (PLAN_PRICE_MAP, PLAN_PRICE_MAP_ANNUAL):
            for plan, env_var in mapping.items():
                if getattr(self.settings, env_var, "") == price_id:
                    return plan
        return None

    @staticmethod
    def _item_price_id(item: Dict[str, Any]) -> Optional[str]:
        """Price ID of a subscription item; payloads carry `price` and/or the legacy `plan`."""
        for key in ("price", "plan"):
            value = item.get(key)
            if isinstance(value, dict) and value.get("id"):
                return value["id"]
            if isinstance(value, str) and value:
                return value
        return None

    async def _get_user_subscription(self, user_id: str) -> Optional[Subscription]:
        result = await self.db.execute(
            select(Subscription)
            .where(Subscription.user_id == user_id)
            .order_by(Subscription.started_at.desc())
            .limit(1)
        )
        return result.scalar_one_or_none()

    @staticmethod
    def _has_live_stripe_subscription(subscription: Optional[Subscription]) -> bool:
        return bool(
            subscription
            and subscription.stripe_subscription_id
            and subscription.status in BILLABLE_STATUSES
        )

    async def create_plan_checkout(
        self,
        user_id: str,
        plan: str,
        billing_period: str = "monthly",
    ) -> Dict[str, Any]:
        """The one self-serve purchase path: a Stripe Checkout Session.

        Only Business tiers are sold by card; Enterprise is contact-sales.
        A user who already pays through Stripe changes plan with
        change_plan() instead, so checkout never opens a second subscription.
        Any remaining in-app trial days carry over to the Stripe trial, with
        card entry required.
        """
        if plan not in SELF_SERVE_PLANS:
            raise InvalidRequest(_NOT_SELF_SERVE.format(plan=plan))

        existing = await self._get_user_subscription(user_id)
        if self._has_live_stripe_subscription(existing):
            raise InvalidRequest(
                "You already have a paid subscription. Change your plan from the billing page "
                "instead of starting a new checkout."
            )

        trial_days = 0
        if (
            existing
            and existing.status == SubscriptionStatus.TRIALING
            and not existing.stripe_subscription_id
            and existing.trial_end
        ):
            remaining_seconds = (as_utc(existing.trial_end) - utc_now()).total_seconds()
            if remaining_seconds > 0:
                trial_days = max(int(remaining_seconds // 86400) + 1, 1)

        return await self.create_checkout_session(
            user_id=user_id,
            plan=plan,
            billing_period=billing_period,
            trial_days=trial_days,
            collect_payment_method=trial_days > 0,
        )

    async def change_plan(
        self,
        user_id: str,
        plan: str,
        billing_period: str = "monthly",
    ) -> Dict[str, Any]:
        """Ask Stripe to move an existing paid subscription to another Business tier.

        The prorated difference is invoiced at once, and with
        payment_behavior=pending_if_incomplete Stripe applies the new price
        only once that invoice is paid. The local plan_id is NOT written here:
        the customer.subscription.updated webhook writes it from the price
        Stripe actually applied.
        """
        if plan not in SELF_SERVE_PLANS:
            raise InvalidRequest(_NOT_SELF_SERVE.format(plan=plan))

        subscription = await self._get_user_subscription(user_id)
        if not self._has_live_stripe_subscription(subscription):
            raise CheckoutRequiredError(
                "No paid subscription to change. Choose a plan and complete checkout first."
            )

        price_id = self._get_price_id(plan, billing_period)
        stripe = self._get_stripe()
        stripe_sub = stripe.Subscription.retrieve(subscription.stripe_subscription_id)
        items = (stripe_sub.get("items") or {}).get("data") or []
        if not items:
            raise InvalidRequest("The Stripe subscription has no items to change.")
        if self._item_price_id(items[0]) == price_id:
            raise InvalidRequest("You are already on that plan and billing period.")

        updated = stripe.Subscription.modify(
            subscription.stripe_subscription_id,
            items=[{"id": items[0]["id"], "price": price_id}],
            proration_behavior="always_invoice",
            payment_behavior="pending_if_incomplete",
        )
        pending = bool(updated.get("pending_update"))
        logger.info(
            f"Requested Stripe plan change: user={user_id}, plan={plan}, "
            f"billing_period={billing_period}, pending_payment={pending}"
        )
        return {
            "status": "pending_payment" if pending else "submitted",
            "plan": plan,
            "billing_period": billing_period,
        }

    async def resume_subscription(self, user_id: str) -> Dict[str, Any]:
        """Undo a scheduled cancellation in Stripe."""
        subscription = await self._get_user_subscription(user_id)
        if not self._has_live_stripe_subscription(subscription):
            raise InvalidRequest("No paid subscription to resume")

        stripe = self._get_stripe()
        stripe.Subscription.modify(
            subscription.stripe_subscription_id,
            cancel_at_period_end=False,
        )
        subscription.cancel_at_period_end = False
        subscription.canceled_at = None
        await self.db.commit()
        return {"success": True, "message": "Subscription resumed"}

    async def create_checkout_session(
        self,
        user_id: str,
        plan: str,
        billing_period: str = "monthly",
        trial_days: int = 0,
        collect_payment_method: bool = False
    ) -> Dict[str, Any]:
        """Create a Stripe checkout session for subscription upgrade.

        Args:
            user_id: The user's ID
            plan: Plan name (business_starter, business_growth, business_scale, enterprise)
            billing_period: "monthly" or "yearly" (yearly prices should be separate Price IDs)
            trial_days: Number of trial days (0 = no trial). When > 0, payment method
                collection is deferred until trial end unless collect_payment_method is set.
            collect_payment_method: Require card entry even for a $0-today trial checkout
                (card-on-file activation — auto-bills when the trial ends).

        Returns:
            Dict with checkout_url and session_id
        """
        stripe = self._get_stripe()

        # Get user
        user = await self.db.get(User, user_id)
        if not user:
            raise InvalidRequest("User not found")
        if not user.tenant_id:
            raise InvalidRequest("Your account has no organization; contact support to buy a plan.")

        # Get the pre-created Price ID from configuration
        price_id = self._get_price_id(plan, billing_period)

        # Check if user already has a Stripe customer ID
        existing_sub = await self.db.execute(
            select(Subscription).where(Subscription.user_id == user_id)
        )
        existing_subscription = existing_sub.scalar_one_or_none()

        # Build checkout session parameters
        checkout_params = {
            "mode": "subscription",
            "line_items": [{
                "price": price_id,
                "quantity": 1
            }],
            "success_url": f"{self.settings.FRONTEND_URL}/subscription/success?session_id={{CHECKOUT_SESSION_ID}}",
            "cancel_url": f"{self.settings.FRONTEND_URL}/subscription/cancel",
            # The buyer's tenant on the session and the subscription, so every
            # later webhook can be run as that tenant.
            "client_reference_id": user.tenant_id,
            "metadata": {
                "user_id": user_id,
                "plan": plan,
                "tenant_id": user.tenant_id,
            },
            "subscription_data": {
                "metadata": {
                    "user_id": user_id,
                    "plan": plan,
                    "tenant_id": user.tenant_id,
                }
            }
        }

        # Configure trial period
        if trial_days > 0:
            checkout_params["subscription_data"]["trial_period_days"] = trial_days
            checkout_params["payment_method_collection"] = (
                "always" if collect_payment_method else "if_required"
            )

        # Use existing customer if available, otherwise let Stripe create one
        if existing_subscription and existing_subscription.stripe_customer_id:
            checkout_params["customer"] = existing_subscription.stripe_customer_id
        else:
            checkout_params["customer_email"] = user.email

        # Create checkout session
        try:
            session = stripe.checkout.Session.create(**checkout_params)

            logger.info(f"Created checkout session {session.id} for user {user_id}, plan {plan}")

            return {
                "checkout_url": session.url,
                "session_id": session.id
            }
        except stripe.error.StripeError as e:
            logger.error(f"Stripe error creating checkout session: {e}")
            raise

    async def handle_webhook(
        self, event_type: str, event_data: Dict[str, Any], event_id: Optional[str] = None
    ) -> None:
        """Handle Stripe webhook events.

        Supported events:
        - checkout.session.completed: Initial subscription created
        - customer.subscription.updated: Plan changes, status changes
        - customer.subscription.deleted: Subscription canceled
        - invoice.paid: Successful payment (including renewals)
        - invoice.payment_failed: Failed payment attempt
        """
        handlers = {
            "checkout.session.completed": self._handle_checkout_completed,
            "customer.subscription.created": self._handle_subscription_created,
            "customer.subscription.updated": self._handle_subscription_updated,
            "customer.subscription.deleted": self._handle_subscription_deleted,
            "customer.subscription.trial_will_end": self._handle_trial_will_end,
            "invoice.paid": self._handle_invoice_paid,
            "invoice.payment_failed": self._handle_invoice_payment_failed,
        }

        handler = handlers.get(event_type)
        if handler:
            # A webhook carries no JWT, so its session starts as the default
            # tenant's, where row-level security hides every other tenant's
            # subscription: the handler would miss the buyer's row and create a
            # second one. Run it as the buyer's tenant.
            tenant_id = await self._event_tenant(event_type, event_data)
            if tenant_id is _REFUSED:
                return
            if not tenant_id:
                # No subscription row, buyer or stamped tenant: not a platform checkout's
                # event (the Institute flow shares this webhook). Answer 200 so Stripe
                # doesn't retry, and touch nothing: the request is in the default tenant.
                logger.warning(
                    "Stripe %s %s (object %s): no tenant can be traced; no action",
                    event_type, event_id, (event_data or {}).get("id"),
                )
                return
            from core.tenant_binding import bind_request_tenant
            await bind_request_tenant(self.db, tenant_id)
            await handler(event_data)
            await self._stamp_last_event(event_type, event_data)
        else:
            logger.debug(f"Unhandled webhook event type: {event_type}")

    async def _event_tenant(self, event_type: str, event_data: Dict[str, Any]):
        """The tenant a Stripe event belongs to, from the database where possible.

        The subscription row's tenant (found by its Stripe id) decides; else
        the buyer's own tenant (the metadata's user_id); else the metadata's
        tenant_id. The metadata tenant is stamped at checkout and goes stale if
        the account later moves tenant, so it never overrides the database.
        Returns _REFUSED when the subscription row and the buyer disagree.
        """
        from core.database import get_session_maker

        obj = event_data or {}
        metadata = dict(obj.get("metadata") or {})
        if not metadata and isinstance(obj.get("subscription_details"), dict):
            metadata = dict(obj["subscription_details"].get("metadata") or {})
        stripe_subscription_id = (
            obj.get("id") if event_type.startswith("customer.subscription.") else obj.get("subscription")
        )
        user_id = metadata.get("user_id")

        async with get_session_maker()() as admin:
            admin.info["is_admin"] = True
            row_tenant = None
            if stripe_subscription_id:
                row_tenant = (await admin.execute(
                    select(Subscription.tenant_id)
                    .where(Subscription.stripe_subscription_id == stripe_subscription_id)
                    .limit(1)
                )).scalar_one_or_none()
            user_tenant = None
            if user_id:
                user_tenant = (await admin.execute(
                    select(User.tenant_id).where(User.id == str(user_id))
                )).scalar_one_or_none()

        if row_tenant and user_tenant and row_tenant != user_tenant:
            logger.error(
                "Refused Stripe %s for subscription %s: its row is in tenant %s but its buyer %s is in %s",
                event_type, stripe_subscription_id, row_tenant, user_id, user_tenant,
            )
            return _REFUSED
        tenant_id = row_tenant or user_tenant or metadata.get("tenant_id")
        if metadata.get("tenant_id") and tenant_id and metadata["tenant_id"] != tenant_id:
            logger.warning(
                "Stripe %s for subscription %s names tenant %s; the account is in %s (moved since checkout)",
                event_type, stripe_subscription_id, metadata["tenant_id"], tenant_id,
            )
        return tenant_id

    async def _stamp_last_event(self, event_type: str, event_data: Dict[str, Any]) -> None:
        """Record the last Stripe event processed for a subscription.

        The admin billing view shows it, so "did Stripe tell us?" has an answer
        without opening the Stripe Dashboard. Never fails the webhook.
        """
        try:
            stripe_subscription_id = (
                event_data.get("id") if event_type.startswith("customer.subscription.")
                else event_data.get("subscription")
            )
            if not stripe_subscription_id:
                return
            subscription = (await self.db.execute(
                select(Subscription).where(Subscription.stripe_subscription_id == stripe_subscription_id)
            )).scalars().first()
            if not subscription:
                return
            meta = dict(subscription.meta_data or {})
            meta["last_stripe_event"] = {"type": event_type, "at": datetime.utcnow().isoformat()}
            subscription.meta_data = meta
            await self.db.commit()
        except Exception as exc:
            logger.warning(f"Could not record the last Stripe event ({event_type}): {exc}")

    async def _handle_checkout_completed(self, session_data: Dict[str, Any]) -> None:
        """Handle successful checkout completion.

        This fires when a customer completes the Checkout Session and
        the subscription is created. We create/update our local subscription
        record and upgrade the user's edition.
        """
        metadata = session_data.get("metadata", {})
        user_id = metadata.get("user_id")
        plan = metadata.get("plan")
        tenant_id = metadata.get("tenant_id")

        if not user_id or not plan:
            # Checkout sessions created outside the platform (e.g. the
            # marketing-leads Institute flow) share this live webhook but
            # carry different metadata — skipping them is expected.
            logger.info(f"Skipping checkout session {session_data.get('id')}: no user_id/plan metadata (not a platform checkout)")
            return

        # handle_webhook bound the session to the buyer's tenant; a new row goes there.
        from core.tenant_context import writer_tenant
        tenant_id = writer_tenant(self.db)

        stripe_subscription_id = session_data.get("subscription")
        stripe_customer_id = session_data.get("customer")

        # Create or update subscription record. Track "was this brand new?"
        # so we fire the welcome email only on first sub creation, not on
        # plan upgrades through the same handler.
        result = await self.db.execute(
            select(Subscription).where(Subscription.user_id == user_id)
        )
        subscription = result.scalar_one_or_none()
        was_new_subscription = subscription is None

        # Determine subscription status from Stripe (trialing vs active)
        stripe_sub_status = "active"
        trial_end_ts = None
        if stripe_subscription_id:
            try:
                stripe = self._get_stripe()
                stripe_sub = stripe.Subscription.retrieve(stripe_subscription_id)
                stripe_sub_status = stripe_sub.get("status", "active")
                if stripe_sub.get("trial_end"):
                    trial_end_ts = datetime.fromtimestamp(stripe_sub["trial_end"])
            except Exception:
                logger.warning(f"Could not fetch subscription {stripe_subscription_id} details")

        # Map Stripe status string to SubscriptionStatus enum
        status_map = {
            "active": SubscriptionStatus.ACTIVE,
            "trialing": SubscriptionStatus.TRIALING,
            "past_due": SubscriptionStatus.PAST_DUE,
            "canceled": SubscriptionStatus.CANCELED,
            "unpaid": SubscriptionStatus.PAST_DUE,
        }
        mapped_status = status_map.get(stripe_sub_status, SubscriptionStatus.ACTIVE)

        now = datetime.utcnow()

        # The plan by its exact name ("enterprise" must not match "enterprise_cloud").
        plan_result = await self.db.execute(
            select(SubscriptionPlan).where(SubscriptionPlan.name == plan).limit(1)
        )
        plan_record = plan_result.scalar_one_or_none()
        if not plan_record:
            logger.warning(f"No SubscriptionPlan found matching '{plan}' — using raw string as plan_id fallback")
        resolved_plan_id = plan_record.id if plan_record else plan

        if not subscription:
            subscription = Subscription(
                id=str(uuid.uuid4()),
                user_id=user_id,
                tenant_id=tenant_id,
                stripe_subscription_id=stripe_subscription_id,
                stripe_customer_id=stripe_customer_id,
                plan_id=resolved_plan_id,
                status=mapped_status,
                started_at=now,
                current_period_start=now,
                current_period_end=now + timedelta(days=30),
                trial_end=trial_end_ts,
            )
            self.db.add(subscription)
        else:
            subscription.stripe_subscription_id = stripe_subscription_id
            subscription.stripe_customer_id = stripe_customer_id
            subscription.plan_id = resolved_plan_id
            subscription.status = mapped_status
            subscription.trial_end = trial_end_ts
            subscription.payment_failed_at = None  # Clear any previous failure

        # Update user edition
        user = await self.db.get(User, user_id)
        if user:
            user.edition = self._get_edition_from_plan(plan)
            logger.info(f"Upgraded user {user_id} to {user.edition} edition")

        await self.db.commit()
        logger.info(f"Checkout completed: user={user_id}, plan={plan}, subscription={stripe_subscription_id}")

        # Publish welcome event for first-time subscribers. The companion
        # publish in _handle_subscription_created short-circuits on
        # "already exists" (which the row above just made true), so this is
        # the canonical fire point for the welcome email in the checkout
        # flow. Plan upgrades skip this branch.
        if was_new_subscription:
            try:
                from events.event_bus import event_bus
                await event_bus.publish("subscription.created", {
                    "user_id": str(user_id),
                    "subscription_id": str(subscription.id),
                    "plan": plan,
                    "trial_end": trial_end_ts.isoformat() if trial_end_ts else None,
                    "current_period_end": subscription.current_period_end.isoformat()
                        if subscription.current_period_end else None,
                })
            except Exception as notify_err:
                logger.warning(f"Failed to publish subscription.created (checkout): {notify_err}")

    async def _handle_subscription_created(self, subscription_data: Dict[str, Any]) -> None:
        """Handle subscription created event.

        This is redundant with checkout.session.completed for new subscriptions,
        but useful for subscriptions created via API or Stripe Dashboard.
        """
        stripe_subscription_id = subscription_data.get("id")
        metadata = subscription_data.get("metadata", {})
        user_id = metadata.get("user_id")
        plan = metadata.get("plan")

        if not user_id:
            logger.debug(f"Subscription {stripe_subscription_id} created without user_id metadata")
            return

        # Check if we already have a local record (from checkout.session.completed)
        existing = await self.db.execute(
            select(Subscription).where(
                Subscription.stripe_subscription_id == stripe_subscription_id
            )
        )
        if existing.scalar_one_or_none():
            logger.debug(f"Subscription {stripe_subscription_id} already exists locally, skipping")
            return

        # handle_webhook bound the session to the buyer's tenant; a new row goes there.
        from core.tenant_context import writer_tenant
        user = await self.db.get(User, user_id)
        tenant_id = writer_tenant(self.db)

        # Map Stripe status
        stripe_status = subscription_data.get("status", "active")
        status_map = {
            "active": SubscriptionStatus.ACTIVE,
            "trialing": SubscriptionStatus.TRIALING,
            "past_due": SubscriptionStatus.PAST_DUE,
            "canceled": SubscriptionStatus.CANCELED,
            "unpaid": SubscriptionStatus.PAST_DUE,
        }
        mapped_status = status_map.get(stripe_status, SubscriptionStatus.ACTIVE)

        # Parse period dates
        now = datetime.utcnow()
        period_start = now
        period_end = now + timedelta(days=30)
        if subscription_data.get("current_period_start"):
            period_start = datetime.fromtimestamp(subscription_data["current_period_start"])
        if subscription_data.get("current_period_end"):
            period_end = datetime.fromtimestamp(subscription_data["current_period_end"])

        trial_end_ts = None
        if subscription_data.get("trial_end"):
            trial_end_ts = datetime.fromtimestamp(subscription_data["trial_end"])

        # Look up plan ID from DB
        resolved_plan_id = plan
        plan_record = None
        if plan:
            plan_result = await self.db.execute(
                select(SubscriptionPlan).where(SubscriptionPlan.name == plan).limit(1)
            )
            plan_record = plan_result.scalar_one_or_none()
            if plan_record:
                resolved_plan_id = plan_record.id

        if not resolved_plan_id:
            logger.warning(f"No plan in metadata for subscription {stripe_subscription_id}")
            return

        # Create local subscription record
        subscription = Subscription(
            id=str(uuid.uuid4()),
            user_id=user_id,
            tenant_id=tenant_id,
            stripe_subscription_id=stripe_subscription_id,
            stripe_customer_id=subscription_data.get("customer"),
            plan_id=resolved_plan_id,
            status=mapped_status,
            started_at=now,
            current_period_start=period_start,
            current_period_end=period_end,
            trial_end=trial_end_ts,
        )
        self.db.add(subscription)

        # Set user edition
        if user:
            if plan:
                user.edition = self._get_edition_from_plan(plan)
            elif plan_record:
                user.edition = plan_record.edition or self._get_edition_from_plan(plan_record.name)

        await self.db.commit()
        logger.info(f"Subscription created: user={user_id}, plan={plan}, subscription={stripe_subscription_id}")

        # Publish so notification subscribers (e.g. SendGrid welcome email) can react.
        try:
            from events.event_bus import event_bus
            await event_bus.publish("subscription.created", {
                "user_id": str(user_id) if user_id else None,
                "subscription_id": str(subscription.id),
                "plan": plan,
                "trial_end": trial_end_ts.isoformat() if trial_end_ts else None,
                "current_period_end": period_end.isoformat() if period_end else None,
            })
        except Exception as notify_err:
            logger.warning(f"Failed to publish subscription.created event: {notify_err}")

    async def _handle_subscription_updated(self, subscription_data: Dict[str, Any]) -> None:
        """Handle subscription updates (plan changes, status changes)."""
        stripe_subscription_id = subscription_data.get("id")

        result = await self.db.execute(
            select(Subscription).where(
                Subscription.stripe_subscription_id == stripe_subscription_id
            )
        )
        subscription = result.scalar_one_or_none()

        if not subscription:
            logger.warning(f"Subscription not found for Stripe ID {stripe_subscription_id}")
            return

        # Update subscription status
        new_status_str = subscription_data.get("status", "active")
        status_map = {
            "active": SubscriptionStatus.ACTIVE,
            "trialing": SubscriptionStatus.TRIALING,
            "past_due": SubscriptionStatus.PAST_DUE,
            "canceled": SubscriptionStatus.CANCELED,
            "unpaid": SubscriptionStatus.PAST_DUE,
        }
        subscription.status = status_map.get(new_status_str, SubscriptionStatus.ACTIVE)
        new_status = new_status_str

        # Update period dates
        current_period_end = subscription_data.get("current_period_end")
        if current_period_end:
            subscription.current_period_end = datetime.fromtimestamp(current_period_end)

        current_period_start = subscription_data.get("current_period_start")
        if current_period_start:
            subscription.current_period_start = datetime.fromtimestamp(current_period_start)

        if "cancel_at_period_end" in subscription_data:
            subscription.cancel_at_period_end = bool(subscription_data.get("cancel_at_period_end"))

        # A plan change made in Stripe (change_plan, Customer Portal, Dashboard)
        # lands here. The applied price is the only source of the paid plan_id;
        # a change still waiting on payment sits in `pending_update` and the
        # items keep the old price until it is paid.
        items = (subscription_data.get("items") or {}).get("data") or []
        applied_plan = self._plan_for_price_id(self._item_price_id(items[0])) if items else None
        if applied_plan:
            plan_row = (await self.db.execute(
                select(SubscriptionPlan).where(SubscriptionPlan.name == applied_plan)
            )).scalar_one_or_none()
            if plan_row and plan_row.id != subscription.plan_id:
                logger.info(
                    f"Stripe applied plan {applied_plan} to {stripe_subscription_id} "
                    f"(was plan_id={subscription.plan_id})"
                )
                subscription.plan_id = plan_row.id
        elif items:
            logger.warning(
                f"Subscription {stripe_subscription_id} price {self._item_price_id(items[0])} "
                "matches no configured STRIPE_PRICE_*; plan_id left unchanged"
            )

        # Handle status-based access changes
        user = await self.db.get(User, subscription.user_id)
        if user:
            if new_status in ("active", "trialing"):
                # Ensure user has correct edition via DB plan lookup
                plan_result = await self.db.execute(
                    select(SubscriptionPlan).where(SubscriptionPlan.id == subscription.plan_id)
                )
                plan_obj = plan_result.scalar_one_or_none()
                if plan_obj:
                    user.edition = plan_obj.edition or self._get_edition_from_plan(plan_obj.name)
                else:
                    user.edition = self._get_edition_from_plan(subscription.plan_id)
            elif new_status in ("past_due", "unpaid"):
                # Keep edition but mark subscription as problematic
                logger.warning(f"Subscription {stripe_subscription_id} is {new_status}")
            elif new_status == "canceled":
                # Downgrade to community
                user.edition = "community"

        await self.db.commit()
        logger.info(f"Subscription updated: {stripe_subscription_id} -> status={new_status}")

    async def _handle_subscription_deleted(self, subscription_data: Dict[str, Any]) -> None:
        """Handle subscription cancellation/deletion."""
        stripe_subscription_id = subscription_data.get("id")

        result = await self.db.execute(
            select(Subscription).where(
                Subscription.stripe_subscription_id == stripe_subscription_id
            )
        )
        subscription = result.scalar_one_or_none()

        if not subscription:
            logger.warning(f"Subscription not found for Stripe ID {stripe_subscription_id}")
            return

        subscription.status = SubscriptionStatus.CANCELED
        subscription.canceled_at = datetime.utcnow()

        # Downgrade user to community edition
        user = await self.db.get(User, subscription.user_id)
        if user:
            user.edition = "community"
            logger.info(f"Downgraded user {subscription.user_id} to community edition")

        await self.db.commit()
        logger.info(f"Subscription canceled: {stripe_subscription_id}")

    async def _handle_trial_will_end(self, subscription_data: Dict[str, Any]) -> None:
        """Handle trial ending soon notification.

        Fires 3 days before the trial ends. We log the event so downstream
        systems (email, in-app notifications) can alert the user to add a
        payment method before they lose access.
        """
        stripe_subscription_id = subscription_data.get("id")
        trial_end = subscription_data.get("trial_end")
        metadata = subscription_data.get("metadata", {})
        user_id = metadata.get("user_id")

        result = await self.db.execute(
            select(Subscription).where(
                Subscription.stripe_subscription_id == stripe_subscription_id
            )
        )
        subscription = result.scalar_one_or_none()

        if not subscription:
            logger.warning(f"Trial will end but subscription not found: {stripe_subscription_id}")
            return

        trial_end_dt = datetime.fromtimestamp(trial_end) if trial_end else None
        days_remaining = (trial_end_dt - datetime.utcnow()).days if trial_end_dt else 0

        logger.info(
            f"Trial ending soon: subscription={stripe_subscription_id}, "
            f"user={subscription.user_id}, days_remaining={days_remaining}, "
            f"trial_end={trial_end_dt.isoformat() if trial_end_dt else 'unknown'}"
        )

        # Publish trial ending event so notification systems can react
        try:
            from events.event_bus import event_bus
            await event_bus.publish("subscription.trial_ending", {
                "user_id": str(subscription.user_id),
                "subscription_id": str(subscription.id),
                "days_remaining": days_remaining,
                "trial_end": trial_end_dt.isoformat() if trial_end_dt else None
            })
        except Exception as notify_err:
            logger.warning(f"Failed to publish trial_ending event: {notify_err}")

    async def _handle_invoice_paid(self, invoice_data: Dict[str, Any]) -> None:
        """Handle successful invoice payment.

        This fires for both initial payments and subscription renewals.
        It confirms the payment went through and updates the subscription period.
        """
        stripe_subscription_id = invoice_data.get("subscription")
        if not stripe_subscription_id:
            # One-time invoice, not subscription-related
            return

        result = await self.db.execute(
            select(Subscription).where(
                Subscription.stripe_subscription_id == stripe_subscription_id
            )
        )
        subscription = result.scalar_one_or_none()

        if not subscription:
            logger.warning(f"Invoice paid but subscription not found: {stripe_subscription_id}")
            return

        # Update subscription status to active (in case it was past_due)
        subscription.status = SubscriptionStatus.ACTIVE
        subscription.payment_failed_at = None

        # Update period from invoice lines
        lines = invoice_data.get("lines", {}).get("data", [])
        for line in lines:
            period = line.get("period", {})
            if period.get("end"):
                subscription.current_period_end = datetime.fromtimestamp(period["end"])
            if period.get("start"):
                subscription.current_period_start = datetime.fromtimestamp(period["start"])
            break  # Just use the first line item

        # Ensure user has access via DB plan lookup
        user = await self.db.get(User, subscription.user_id)
        if user:
            plan_result = await self.db.execute(
                select(SubscriptionPlan).where(SubscriptionPlan.id == subscription.plan_id)
            )
            plan_obj = plan_result.scalar_one_or_none()
            if plan_obj:
                user.edition = plan_obj.edition or self._get_edition_from_plan(plan_obj.name)
            else:
                user.edition = self._get_edition_from_plan(subscription.plan_id)

        await self.db.commit()

        amount_paid = invoice_data.get("amount_paid", 0) / 100  # Convert from cents
        logger.info(
            f"Invoice paid: subscription={stripe_subscription_id}, "
            f"amount={amount_paid:.2f}, user={subscription.user_id}"
        )

        # Publish so notification subscribers can send a receipt email.
        try:
            from events.event_bus import event_bus
            await event_bus.publish("invoice.paid", {
                "user_id": str(subscription.user_id),
                "subscription_id": str(subscription.id),
                "amount_paid": amount_paid,
                "currency": invoice_data.get("currency", "usd"),
                "invoice_id": invoice_data.get("id"),
                "hosted_invoice_url": invoice_data.get("hosted_invoice_url"),
                "period_end": subscription.current_period_end.isoformat() if subscription.current_period_end else None,
            })
        except Exception as notify_err:
            logger.warning(f"Failed to publish invoice.paid event: {notify_err}")

    async def _handle_invoice_payment_failed(self, invoice_data: Dict[str, Any]) -> None:
        """Handle failed invoice payment.

        This fires when a subscription renewal payment fails. We:
        1. Mark the subscription as past_due
        2. Record the failure timestamp
        3. Optionally restrict access after grace period

        Note: Stripe has its own dunning (retry) logic. This handler
        lets us track failures and take action if needed.
        """
        stripe_subscription_id = invoice_data.get("subscription")
        if not stripe_subscription_id:
            return

        result = await self.db.execute(
            select(Subscription).where(
                Subscription.stripe_subscription_id == stripe_subscription_id
            )
        )
        subscription = result.scalar_one_or_none()

        if not subscription:
            logger.warning(f"Invoice failed but subscription not found: {stripe_subscription_id}")
            return

        # Mark payment as failed
        subscription.status = SubscriptionStatus.PAST_DUE
        if not subscription.payment_failed_at:
            subscription.payment_failed_at = datetime.utcnow()

        # Calculate how long payment has been failing
        days_overdue = (utc_now() - as_utc(subscription.payment_failed_at)).days

        # Grace period: allow access for 7 days after first failure
        # After that, downgrade to community
        GRACE_PERIOD_DAYS = 7

        user = await self.db.get(User, subscription.user_id)
        if user:
            if days_overdue >= GRACE_PERIOD_DAYS:
                user.edition = "community"
                logger.warning(
                    f"User {subscription.user_id} downgraded after {days_overdue} days "
                    f"of failed payments"
                )
            else:
                logger.warning(
                    f"Payment failed for user {subscription.user_id}, "
                    f"grace period: {GRACE_PERIOD_DAYS - days_overdue} days remaining"
                )

        await self.db.commit()

        attempt_count = invoice_data.get("attempt_count", 1)
        logger.warning(
            f"Invoice payment failed: subscription={stripe_subscription_id}, "
            f"attempt={attempt_count}, user={subscription.user_id}"
        )

        # Publish so notification subscribers can send "action required" email.
        try:
            from events.event_bus import event_bus
            await event_bus.publish("invoice.payment_failed", {
                "user_id": str(subscription.user_id),
                "subscription_id": str(subscription.id),
                "amount_due": invoice_data.get("amount_due", 0) / 100,
                "currency": invoice_data.get("currency", "usd"),
                "attempt_count": attempt_count,
                "days_overdue": days_overdue,
                "grace_days_remaining": max(0, GRACE_PERIOD_DAYS - days_overdue),
                "hosted_invoice_url": invoice_data.get("hosted_invoice_url"),
            })
        except Exception as notify_err:
            logger.warning(f"Failed to publish invoice.payment_failed event: {notify_err}")

    def _get_edition_from_plan(self, plan: str) -> str:
        """Get edition name from plan name."""
        if plan.startswith("business"):
            return "business"
        elif plan == "enterprise":
            return "enterprise"
        else:
            return "community"

    async def cancel_subscription(self, user_id: str, immediate: bool = False) -> Dict[str, Any]:
        """Cancel a user's subscription.

        Args:
            user_id: The user's ID
            immediate: If True, cancel immediately. If False, cancel at period end.

        Returns:
            Dict with cancellation details
        """
        stripe = self._get_stripe()

        result = await self.db.execute(
            select(Subscription).where(Subscription.user_id == user_id)
        )
        subscription = result.scalar_one_or_none()

        if not subscription or not subscription.stripe_subscription_id:
            raise InvalidRequest("No active subscription found")

        try:
            if immediate:
                # Cancel immediately
                stripe.Subscription.delete(subscription.stripe_subscription_id)
                subscription.status = SubscriptionStatus.CANCELED
                subscription.canceled_at = datetime.utcnow()
            else:
                # Cancel at period end
                stripe.Subscription.modify(
                    subscription.stripe_subscription_id,
                    cancel_at_period_end=True
                )
                subscription.cancel_at_period_end = True

            await self.db.commit()

            logger.info(
                f"Subscription cancellation requested: user={user_id}, "
                f"immediate={immediate}"
            )

            return {
                "status": "canceled" if immediate else "cancel_scheduled",
                "effective_date": datetime.utcnow().isoformat() if immediate
                    else subscription.current_period_end.isoformat()
            }
        except stripe.error.StripeError as e:
            logger.error(f"Failed to cancel subscription: {e}")
            raise

    async def get_billing_portal_url(self, user_id: str) -> str:
        """Get Stripe Customer Portal URL for self-service billing management.

        Args:
            user_id: The user's ID

        Returns:
            URL to the Stripe Customer Portal
        """
        stripe = self._get_stripe()

        result = await self.db.execute(
            select(Subscription).where(Subscription.user_id == user_id)
        )
        subscription = result.scalar_one_or_none()

        if not subscription or not subscription.stripe_customer_id:
            raise InvalidRequest("No active subscription. Subscribe to a plan first to manage billing.")

        try:
            session = stripe.billing_portal.Session.create(
                customer=subscription.stripe_customer_id,
                return_url=f"{self.settings.FRONTEND_URL}/settings/billing"
            )
            return session.url
        except stripe.error.StripeError as e:
            logger.error(f"Failed to create billing portal session: {e}")
            raise

    async def list_invoices(
        self,
        user_id: str,
        limit: int = 10,
        starting_after: str = None
    ) -> Dict[str, Any]:
        """List invoices for a user.

        Args:
            user_id: The user's ID
            limit: Maximum number of invoices to return (1-100)
            starting_after: Invoice ID to paginate after

        Returns:
            Dict with invoices list and pagination info
        """
        stripe = self._get_stripe()

        result = await self.db.execute(
            select(Subscription).where(Subscription.user_id == user_id)
        )
        subscription = result.scalar_one_or_none()

        if not subscription or not subscription.stripe_customer_id:
            return {"invoices": [], "has_more": False}

        try:
            params = {
                "customer": subscription.stripe_customer_id,
                "limit": min(limit, 100),
            }
            if starting_after:
                params["starting_after"] = starting_after

            invoices = stripe.Invoice.list(**params)

            return {
                "invoices": [
                    {
                        "id": inv.id,
                        "number": inv.number,
                        "status": inv.status,
                        "amount_due": inv.amount_due / 100,  # Convert from cents
                        "amount_paid": inv.amount_paid / 100,
                        "currency": inv.currency.upper(),
                        "created": datetime.fromtimestamp(inv.created).isoformat(),
                        "due_date": datetime.fromtimestamp(inv.due_date).isoformat() if inv.due_date else None,
                        "paid_at": datetime.fromtimestamp(inv.status_transitions.paid_at).isoformat() if inv.status_transitions.paid_at else None,
                        "period_start": datetime.fromtimestamp(inv.period_start).isoformat() if inv.period_start else None,
                        "period_end": datetime.fromtimestamp(inv.period_end).isoformat() if inv.period_end else None,
                        "invoice_pdf": inv.invoice_pdf,
                        "hosted_invoice_url": inv.hosted_invoice_url,
                        "description": inv.description,
                    }
                    for inv in invoices.data
                ],
                "has_more": invoices.has_more,
            }
        except stripe.error.StripeError as e:
            logger.error(f"Failed to list invoices: {e}")
            raise

    async def get_invoice(self, user_id: str, invoice_id: str) -> Dict[str, Any]:
        """Get a single invoice by ID.

        Args:
            user_id: The user's ID (for authorization)
            invoice_id: The Stripe invoice ID

        Returns:
            Invoice details
        """
        stripe = self._get_stripe()

        # Verify the user owns this invoice
        result = await self.db.execute(
            select(Subscription).where(Subscription.user_id == user_id)
        )
        subscription = result.scalar_one_or_none()

        if not subscription or not subscription.stripe_customer_id:
            raise ValueError("No active subscription. Subscribe to a plan first to manage billing.")

        try:
            inv = stripe.Invoice.retrieve(invoice_id)

            # Security check: ensure invoice belongs to this customer
            if inv.customer != subscription.stripe_customer_id:
                raise ValueError("Invoice not found")

            return {
                "id": inv.id,
                "number": inv.number,
                "status": inv.status,
                "amount_due": inv.amount_due / 100,
                "amount_paid": inv.amount_paid / 100,
                "amount_remaining": inv.amount_remaining / 100,
                "currency": inv.currency.upper(),
                "created": datetime.fromtimestamp(inv.created).isoformat(),
                "due_date": datetime.fromtimestamp(inv.due_date).isoformat() if inv.due_date else None,
                "paid_at": datetime.fromtimestamp(inv.status_transitions.paid_at).isoformat() if inv.status_transitions.paid_at else None,
                "period_start": datetime.fromtimestamp(inv.period_start).isoformat() if inv.period_start else None,
                "period_end": datetime.fromtimestamp(inv.period_end).isoformat() if inv.period_end else None,
                "invoice_pdf": inv.invoice_pdf,
                "hosted_invoice_url": inv.hosted_invoice_url,
                "description": inv.description,
                "subtotal": inv.subtotal / 100,
                "tax": inv.tax / 100 if inv.tax else 0,
                "total": inv.total / 100,
                "line_items": [
                    {
                        "description": item.description,
                        "amount": item.amount / 100,
                        "quantity": item.quantity,
                        "period_start": datetime.fromtimestamp(item.period.start).isoformat() if item.period else None,
                        "period_end": datetime.fromtimestamp(item.period.end).isoformat() if item.period else None,
                    }
                    for item in inv.lines.data
                ],
            }
        except stripe.error.StripeError as e:
            logger.error(f"Failed to retrieve invoice: {e}")
            raise

    async def get_upcoming_invoice(self, user_id: str) -> Optional[Dict[str, Any]]:
        """Get the upcoming invoice for a subscription.

        This shows what the user will be charged at the next billing cycle.

        Args:
            user_id: The user's ID

        Returns:
            Upcoming invoice details, or None if no upcoming invoice
        """
        stripe = self._get_stripe()

        result = await self.db.execute(
            select(Subscription).where(Subscription.user_id == user_id)
        )
        subscription = result.scalar_one_or_none()

        if not subscription or not subscription.stripe_customer_id:
            return None

        try:
            inv = stripe.Invoice.upcoming(customer=subscription.stripe_customer_id)

            return {
                "amount_due": inv.amount_due / 100,
                "currency": inv.currency.upper(),
                "next_payment_attempt": datetime.fromtimestamp(inv.next_payment_attempt).isoformat() if inv.next_payment_attempt else None,
                "period_start": datetime.fromtimestamp(inv.period_start).isoformat() if inv.period_start else None,
                "period_end": datetime.fromtimestamp(inv.period_end).isoformat() if inv.period_end else None,
                "subtotal": inv.subtotal / 100,
                "tax": inv.tax / 100 if inv.tax else 0,
                "total": inv.total / 100,
                "line_items": [
                    {
                        "description": item.description,
                        "amount": item.amount / 100,
                        "quantity": item.quantity,
                    }
                    for item in inv.lines.data
                ],
            }
        except stripe.error.InvalidRequestError:
            # No upcoming invoice (e.g., subscription canceled)
            return None
        except stripe.error.StripeError as e:
            logger.error(f"Failed to retrieve upcoming invoice: {e}")
            raise
