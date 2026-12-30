"""Authentication endpoints."""

from datetime import datetime, timedelta
from core.trial_days import trial_days_left
from typing import Optional, Dict, Tuple
from collections import defaultdict
from fastapi import APIRouter, Depends, HTTPException, status, Request
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from pydantic import BaseModel, EmailStr, Field
import uuid
import secrets

# Login throttle, in the shared rate-limit store (Redis; a per-process window where there
# is none), so every instance sees the same counts. Three windows of 15 minutes:
# - account+address: 10 attempts. Reserved atomically before the password is checked, so a
#   parallel burst can't get past it; a correct password clears it.
# - account: 50 attempts from all addresses, reserved the same way: the backstop against
#   guessing one account from a pool of addresses, high enough that locking a person out
#   takes far more than a few tries from one place.
# - address: 30 failures. Only failures count, so an office signing in from one address
#   never trips it.
_LOGIN_FAILURE_WINDOW = 900  # 15 minutes
_LOGIN_FAILURE_LIMITS = {"ip": 30, "user": 50, "acctip": 10}

_TOO_MANY_LOGINS = "Too many failed sign-in attempts. Try again later."


def _login_bucket(key: str) -> Tuple[str, str, int]:
    kind, _, ident = key.partition(":")
    return f"login_fail_{kind}", ident, _LOGIN_FAILURE_LIMITS.get(kind, 10)


def _too_many_logins() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        detail=_TOO_MANY_LOGINS,
        headers={"Retry-After": str(_LOGIN_FAILURE_WINDOW)},
    )


async def _check_login_rate_limit(key: str):
    """Refuse with 429 while this window is at its limit (counts nothing)."""
    bucket, ident, limit = _login_bucket(key)
    if await window_count(bucket, ident) >= limit:
        raise _too_many_logins()


async def _reserve_login_attempt(key: str):
    """Count this attempt in the window, atomically, and refuse with 429 once it's over."""
    bucket, ident, limit = _login_bucket(key)
    if await count_in_window(bucket, ident, _LOGIN_FAILURE_WINDOW) > limit:
        raise _too_many_logins()


async def _record_failed_login(key: str):
    bucket, ident, _ = _login_bucket(key)
    await count_in_window(bucket, ident, _LOGIN_FAILURE_WINDOW)


async def _clear_login_attempts(key: str):
    bucket, ident, _ = _login_bucket(key)
    await clear_window(bucket, ident)

from core.database import bind_session_tenant, get_db, get_session_maker
from core.published_credentials import hash_user_password
from core.security import (
    pwd_context,
    verify_password_async,
    get_password_hash_async,
    create_access_token,
    create_refresh_token,
    get_current_active_user,
)
from core.config import get_settings
from core import auth_challenges
from core.rate_limit import clear_window, client_ip, count_in_window, enforce_rate_limit, window_count
from core.tenant_binding import account_taken, bind_request_tenant, tenant_of_account, tenant_of_user
from services.tenant_provisioning import tenant_for_signup

from core.tenant_context import get_current_tenant_id
from core.user_utils import get_safe_attr
import logging

from models import User
from models.subscription import Subscription, SubscriptionPlan, SubscriptionStatus, BillingPeriod
from services.mfa_service import MFAService
from schemas.mfa import (
    LoginRequest, LoginResponse, MFAVerifyRequest, MFAVerifyResponse,
    MFAEnrollStartRequest, MFAEnrollStartResponse, MFAEnrollCompleteRequest, MFAEnrollCompleteResponse,
)
from schemas.user import UserCreate
from core.utc import as_utc, utc_now

logger = logging.getLogger(__name__)

# auth_challenges kinds: the session token a sign-in returns when MFA is needed.
MFA_SESSION = "mfa_session"
MFA_ENROLLMENT_SESSION = "mfa_enrollment_session"


router = APIRouter()


class UserResponse(BaseModel):
    """User response schema."""
    id: str
    email: str
    username: Optional[str]
    full_name: Optional[str]
    is_active: bool
    is_superuser: bool
    edition: str
    trial_active: Optional[bool] = None
    trial_days_remaining: Optional[int] = None
    trial_end: Optional[str] = None
    subscription_mismatch: Optional[bool] = None
    created_at: datetime

    class Config:
        from_attributes = True


class Token(BaseModel):
    """Token response schema."""
    access_token: str
    refresh_token: Optional[str] = None
    token_type: str = "bearer"


class TokenData(BaseModel):
    """Token data schema."""
    username: Optional[str] = None


@router.post("/register", response_model=UserResponse)
async def register(
    user_data: UserCreate,
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> User:
    """Register a new user."""
    # Every anonymous call here mints a user AND a 14-day Business trial
    # subscription below — real product quota, no card required. Unthrottled,
    # a script could mint those indefinitely.
    #
    # The per-IP ceiling is deliberately high: Institute cohorts sign up from
    # one venue, so a workshop room sharing a NAT must not trip it. It still
    # stops the thousands-of-accounts case, which is the one that costs money.
    # The global ceiling is set well above any organic signup hour so it only
    # engages in a runaway, never during a launch.
    ip = client_ip(request)
    await enforce_rate_limit(
        "register_ip", ip, limit=20, window_seconds=3600,
        detail="Too many accounts created from this network. Please try again later.",
    )
    # Per address being signed up, so one inbox isn't sent confirmation after confirmation.
    await enforce_rate_limit(
        "register_email", (user_data.email or "").strip().lower(), limit=3, window_seconds=3600,
        detail="Too many sign-up attempts for this email. Please try again later.",
    )
    await enforce_rate_limit(
        "register_global", "global", limit=200, window_seconds=3600,
        detail="We're processing a high volume of signups right now. Please try again shortly.",
    )

    # Across every tenant: the request's session sees only its own tenant's users.
    if await account_taken(email=user_data.email):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Email already registered"
        )
    if user_data.username and await account_taken(username=user_data.username):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Username already taken"
        )
    
    # Create new user
    settings = get_settings()
    verification_token = create_access_token(
        data={"sub": str(uuid.uuid4()), "email": user_data.email, "type": "email_verification"},
        expires_delta=timedelta(hours=24)
    )
    
    now = datetime.utcnow()
    trial_end = now + timedelta(days=settings.TRIAL_DAYS)
    user_id = str(uuid.uuid4())
    hashed_password = await hash_user_password(user_data.password)
    # Hosted: a tenant of its own, which the user administers. Self-hosted:
    # the default tenant, as before.
    tenant_id = await tenant_for_signup(
        db, owner_user_id=user_id, owner_email=user_data.email, display_name=user_data.full_name,
    )

    user = User(
        id=user_id,
        email=user_data.email,
        username=user_data.username,
        full_name=user_data.full_name,
        hashed_password=hashed_password,
        edition="business",  # All new users start with 14-day Business trial
        tenant_id=tenant_id,
        is_active=True,
        is_superuser=False,
        email_verified=False,
        email_verification_token=verification_token,
    )

    db.add(user)

    # Auto-create 14-day Business trial subscription (no credit card required)
    try:
        plan_result = await db.execute(
            select(SubscriptionPlan).where(SubscriptionPlan.name == "business_starter")
        )
        plan = plan_result.scalar_one_or_none()
        if plan:
            trial_subscription = Subscription(
                id=str(uuid.uuid4()),
                user_id=user_id,
                tenant_id=tenant_id,
                plan_id=plan.id,
                status=SubscriptionStatus.TRIALING,
                billing_period=BillingPeriod.MONTHLY,
                started_at=now,
                current_period_start=now,
                current_period_end=trial_end,
                trial_end=trial_end,
            )
            db.add(trial_subscription)
        else:
            # A Community-only install has no Business plans, so this is not an
            # error per request; Business startup reports a missing plan loudly
            # (lifespan_helpers._check_signup_trial_plan).
            logger.warning(
                "Signup created user %s without a trial: the business_starter plan is not seeded",
                user_id,
            )
    except Exception:
        logger.warning("Signup created user %s without a trial: the plan lookup failed", user_id, exc_info=True)

    await db.commit()
    await db.refresh(user)

    await _publish_account_email(
        "auth.email_verification_requested",
        user,
        f"{settings.FRONTEND_URL.rstrip('/')}/verify-email/{verification_token}",
    )

    return user


async def _publish_account_email(event_name: str, user: "User", link: str) -> None:
    """Ask the account-email handler (Business: SendGrid) to send a link.

    The event bus is in-process and nothing persists or logs its payloads,
    so the one-time link does not leave this process except in the email.
    """
    try:
        from events.event_bus import event_bus
        await event_bus.publish(event_name, {
            "user_id": str(user.id),
            "email": user.email,
            "full_name": getattr(user, "full_name", None),
            "link": link,
        })
    except Exception as exc:
        logger.error(f"Could not queue {event_name} for user {user.id}: {exc}")


_DUMMY_PASSWORD_HASH: Optional[str] = None


async def _dummy_password_hash() -> str:
    """A hash of a random secret, made once: an unknown account's sign-in
    checks against it, so it costs the same bcrypt time as a real one."""
    global _DUMMY_PASSWORD_HASH
    if _DUMMY_PASSWORD_HASH is None:
        _DUMMY_PASSWORD_HASH = await get_password_hash_async(secrets.token_urlsafe(24))
    return _DUMMY_PASSWORD_HASH


async def _bind_tenant(db: AsyncSession, tenant_id: Optional[str]) -> None:
    """Run the rest of a pre-tenant auth step under the account's tenant, from
    a source the server signed or stored (never a client-supplied value)."""
    await bind_request_tenant(db, tenant_id)

def _password_hash(user) -> Optional[str]:
    """The account's stored password hash, or None when it has none the
    password context recognises: SAML-provisioned users store "", service
    accounts "no-login". Such an account can't sign in with a password."""
    stored = getattr(user, "hashed_password", None) if user else None
    if not stored:
        return None
    try:
        return stored if pwd_context.identify(stored) else None
    except ValueError:
        return None


async def _password_matches(password: str, stored: Optional[str]) -> bool:
    """One bcrypt check, always: against the account's hash when it has a
    usable one, else against the dummy hash, refused. A hash that looks like
    bcrypt but is malformed counts as no password (refused, never a 500)."""
    if stored:
        try:
            return await verify_password_async(password, stored)
        except ValueError:
            pass
    await verify_password_async(password, await _dummy_password_hash())
    return False


async def _tenant_of_token(column, token: str) -> Optional[str]:
    """The tenant of the one account holding this single-use token (a password
    reset or email verification token, stored on the user row). Read on a
    session allowed to see every tenant, the tenant id only, like
    _account_tenant; the step then runs under that tenant."""
    async with get_session_maker()() as admin:
        admin.info["is_admin"] = True
        tenants = set((await admin.execute(
            select(User.tenant_id).where(column == token))).scalars().all())
    return next(iter(tenants)) if len(tenants) == 1 else None


async def _account_tenant(identifier: str) -> Optional[str]:
    """The tenant the account named by this email or username belongs to.

    Sign-in comes before any tenant is known, so the request's session is the
    default tenant's, and row-level security hides every other tenant's users
    from it. None when nothing (or more than one tenant) matches, and the
    login proceeds as before. See core/tenant_binding.py.
    """
    return await tenant_of_account(identifier)

@router.post("/login", response_model=LoginResponse)
async def login(
    request: Request,
    form_data: OAuth2PasswordRequestForm = Depends(),
    db: AsyncSession = Depends(get_db),
) -> LoginResponse:
    """Login and get access token - with MFA support."""
    # Rate limit check — by username and by IP
    login_ip = client_ip(request)
    login_account = (form_data.username or "").strip().lower()
    await _check_login_rate_limit(f"ip:{login_ip}")
    await _reserve_login_attempt(f"acctip:{login_account}|{login_ip}")
    await _reserve_login_attempt(f"user:{login_account}")

    await _bind_tenant(db, await _account_tenant(form_data.username))

    # Find user by email or username
    result = await db.execute(
        select(User).where(
            (User.email == form_data.username) |
            (User.username == form_data.username)
        )
    )
    user = result.scalar_one_or_none()

    # An unknown account, or one with no usable password (SSO, service
    # account), is checked against a dummy hash and refused: same bcrypt cost
    # and the same 401, so neither the response nor its timing tells them apart.
    password_ok = await _password_matches(form_data.password, _password_hash(user))  # always runs
    if not user or not password_ok:
        await _record_failed_login(f"ip:{login_ip}")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    
    # The right password clears its account's windows (MFA, if on, follows), never its
    # address's: signing in to one's own account must not reset the guesses made from there.
    await _clear_login_attempts(f"acctip:{login_account}|{login_ip}")
    await _clear_login_attempts(f"user:{login_account}")

    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Inactive user"
        )

    # Check tenant MFA policy — require enrollment if tenant mandates MFA
    if user.tenant_id and not user.mfa_enabled:
        try:
            from models.tenant import Tenant
            tenant = await db.get(Tenant, user.tenant_id)
            if tenant and getattr(tenant, 'mfa_required', False):
                # Check grace period
                mfa_grace_days = getattr(tenant, 'mfa_grace_period_days', 7)
                user_created = getattr(user, 'created_at', None)
                grace_expired = True
                if user_created and mfa_grace_days > 0:
                    from datetime import timezone
                    created = user_created if user_created.tzinfo else user_created.replace(tzinfo=timezone.utc)
                    grace_expired = datetime.now(timezone.utc) > created + timedelta(days=mfa_grace_days)
                if grace_expired:
                    session_token = secrets.token_urlsafe(32)
                    await auth_challenges.put(MFA_ENROLLMENT_SESSION, session_token, str(user.id), 600)
                    return LoginResponse(
                        mfa_required=True,
                        mfa_enrollment_required=True,
                        session_token=session_token,
                        expires_in=600
                    )
        except ImportError:
            logger.debug("Tenant model not available for MFA policy check")
        except Exception as e:
            logger.error(f"Error checking tenant MFA policy: {e}")
            raise HTTPException(
                status_code=500,
                detail="Error verifying security policy"
            )

    # Check if MFA is enabled
    if user.mfa_enabled:
        # Create temporary session
        session_token = secrets.token_urlsafe(32)
        # In the database, so the verify step works on any instance and
        # without Redis; 10 minutes is enough to open the authenticator app.
        await auth_challenges.put(MFA_SESSION, session_token, str(user.id), 600)

        return LoginResponse(
            mfa_required=True,
            session_token=session_token,
            expires_in=600
        )
    
    # Update last login
    user.last_login_at = datetime.utcnow()
    await db.commit()
    
    # No MFA, generate tokens directly
    settings = get_settings()
    access_token_expires = timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES)
    access_token = create_access_token(
        data={
            "sub": str(user.id),
            "email": user.email,
            "is_superuser": user.is_superuser,
            "mfa_verified": False,
            "tenant_id": user.tenant_id or get_current_tenant_id(),
            "token_version": user.token_version or 0,
        },
        expires_delta=access_token_expires
    )
    refresh_token = create_refresh_token(data={
        "sub": str(user.id),
        "tenant_id": user.tenant_id or get_current_tenant_id(),
        "token_version": user.token_version or 0,
    })
    

    return LoginResponse(
        access_token=access_token,
        refresh_token=refresh_token,
        token_type="bearer",
        mfa_required=False
    )


@router.get("/me", response_model=UserResponse)
async def read_users_me(
    current_user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
):
    """Get current user with trial status."""
    # Check for trial subscription
    result = await db.execute(
        select(Subscription).where(
            Subscription.user_id == current_user.id,
            Subscription.status.in_([SubscriptionStatus.TRIALING, SubscriptionStatus.EXPIRED])
        )
    )
    trial_sub = result.scalar_one_or_none()

    trial_active = False
    trial_days = None
    trial_end_str = None

    if trial_sub and trial_sub.trial_end:
        now = datetime.utcnow()
        trial_active = trial_sub.status == SubscriptionStatus.TRIALING and as_utc(trial_sub.trial_end) > as_utc(now)
        trial_days = trial_days_left(trial_sub.trial_end, now) if trial_active else 0
        trial_end_str = trial_sub.trial_end.isoformat()

    # Check for edition/subscription mismatch
    subscription_mismatch = None
    if current_user.edition in ("business", "enterprise"):
        # Check if there's an active subscription backing this edition
        active_sub_result = await db.execute(
            select(Subscription).where(
                Subscription.user_id == current_user.id,
                Subscription.status.in_([SubscriptionStatus.ACTIVE, SubscriptionStatus.TRIALING])
            )
        )
        active_sub = active_sub_result.scalar_one_or_none()
        if not active_sub:
            subscription_mismatch = True

    return UserResponse(
        id=current_user.id,
        email=current_user.email,
        username=current_user.username,
        full_name=current_user.full_name,
        is_active=current_user.is_active,
        is_superuser=current_user.is_superuser,
        edition=current_user.edition,
        trial_active=trial_active,
        trial_days_remaining=trial_days,
        trial_end=trial_end_str,
        subscription_mismatch=subscription_mismatch,
        created_at=current_user.created_at,
    )


class LogoutRequest(BaseModel):
    """Optional logout body carrying the refresh token to revoke."""
    refresh_token: Optional[str] = None


@router.post("/logout")
async def logout(
    body: Optional[LogoutRequest] = None,
    current_user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
) -> dict:
    """Log the user out for real.

    Previously a no-op (tokens stayed valid for their full lifetime). Now it
    bumps token_version — the reliable revoke-all switch, so every outstanding
    access/refresh token for this user stops validating — and, if the client
    sends its refresh_token, also denylists that token's jti.
    """
    # Reliable revoke: bump token_version (access tokens fail get_current_user;
    # refresh tokens fail the version check at /token/refresh).
    try:
        current_user.token_version = (get_safe_attr(current_user, "token_version", 0) or 0) + 1
        await db.commit()
    except Exception:
        await db.rollback()

    # Best-effort per-token denylist if the refresh token was supplied.
    if body and body.refresh_token:
        try:
            import jwt as _jwt
            from core.token_revocation import revoke_refresh_jti
            settings = get_settings()
            payload = _jwt.decode(
                body.refresh_token, settings.SECRET_KEY, algorithms=[settings.ALGORITHM]
            )
            if payload.get("jti"):
                await revoke_refresh_jti(payload["jti"])
        except Exception:
            pass  # invalid token — nothing to revoke

    return {"message": "Successfully logged out"}


class PasswordResetRequest(BaseModel):
    """Password reset request schema."""
    email: EmailStr


class PasswordResetConfirm(BaseModel):
    """Password reset confirmation schema."""
    token: str
    new_password: str


@router.post("/password-reset/request")
async def request_password_reset(
    reset_request: PasswordResetRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> dict:
    """Request password reset token."""
    # Throttle reset-token generation per IP and per target email (Redis-backed,
    # multi-instance; per-process window without Redis). Stops flooding a mailbox / farming valid tokens.
    ip = client_ip(request)
    await enforce_rate_limit("pwreset_req_ip", ip, limit=10, window_seconds=3600)
    await enforce_rate_limit("pwreset_req_email", (reset_request.email or "").strip().lower(), limit=5, window_seconds=3600)

    # The request has no tenant; the account's own tenant holds its row (and
    # so the token). Unknown and known accounts take the same lookups.
    await _bind_tenant(db, await _account_tenant(reset_request.email))

    # Find user by email
    result = await db.execute(
        select(User).where(User.email == reset_request.email)
    )
    user = result.scalar_one_or_none()
    
    # Always return success to prevent email enumeration. An account with no
    # usable password (single sign-on, service account) is never given one:
    # a reset would let it sign in past its identity provider.
    if user and _password_hash(user) is not None:
        # Generate reset token (valid for 1 hour)
        reset_token = create_access_token(
            data={"sub": user.id, "type": "password_reset"},
            expires_delta=timedelta(hours=1)
        )
        
        # Store token in database for validation
        user.password_reset_token = reset_token
        user.password_reset_expires = datetime.utcnow() + timedelta(hours=1)
        await db.commit()

        await _publish_account_email(
            "auth.password_reset_requested",
            user,
            f"{get_settings().FRONTEND_URL.rstrip('/')}/password-reset?token={reset_token}",
        )
    
    return {"message": "If the email exists, a password reset link has been sent"}


@router.post("/password-reset/confirm")
async def confirm_password_reset(
    reset_data: PasswordResetConfirm,
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> dict:
    """Confirm password reset with token."""
    import jwt

    # Throttle token-guessing per IP.
    await enforce_rate_limit("pwreset_confirm_ip", client_ip(request), limit=20, window_seconds=3600)

    try:
        # Decode token
        settings = get_settings()
        payload = jwt.decode(reset_data.token, settings.SECRET_KEY, algorithms=[settings.ALGORITHM])
        user_id = payload.get("sub")
        token_type = payload.get("type")
        
        if not user_id or token_type != "password_reset":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid reset token"
            )
    except jwt.PyJWTError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid or expired reset token"
        )
    
    # The account holding this token decides the tenant; a token stored for
    # one tenant's user can't act on another's.
    await _bind_tenant(db, await _tenant_of_token(User.password_reset_token, reset_data.token))

    # Find user and verify token
    result = await db.execute(
        select(User).where(User.id == user_id)
    )
    user = result.scalar_one_or_none()
    
    if not user or user.password_reset_token != reset_data.token or _password_hash(user) is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid reset token"
        )
    
    # Check if token is expired
    if user.password_reset_expires and as_utc(user.password_reset_expires) < utc_now():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Reset token has expired"
        )
    
    # Update password and invalidate all existing tokens
    user.hashed_password = await hash_user_password(reset_data.new_password)
    user.token_version = (user.token_version or 0) + 1
    user.password_reset_token = None
    user.password_reset_expires = None
    await db.commit()
    
    return {"message": "Password successfully reset"}


class ChangePasswordRequest(BaseModel):
    """Change password request schema."""
    current_password: str
    new_password: str


@router.post("/password/change")
async def change_password(
    password_data: ChangePasswordRequest,
    current_user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
) -> dict:
    """Change password for authenticated user."""
    # Verify current password
    if not await verify_password_async(password_data.current_password, current_user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Incorrect current password"
        )
    
    # Update password and invalidate existing tokens
    current_user.hashed_password = await hash_user_password(password_data.new_password)
    current_user.token_version = (current_user.token_version or 0) + 1
    await db.commit()

    return {"message": "Password successfully changed"}


@router.post("/verify-email/{token}")
async def verify_email(
    token: str,
    db: AsyncSession = Depends(get_db),
) -> dict:
    """Verify email with token."""
    import jwt
    
    try:
        # Decode token
        settings = get_settings()
        payload = jwt.decode(token, settings.SECRET_KEY, algorithms=[settings.ALGORITHM])
        email = payload.get("email")
        token_type = payload.get("type")
        
        if not email or token_type != "email_verification":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid verification token"
            )
    except jwt.PyJWTError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid or expired verification token"
        )
    
    await _bind_tenant(db, await _tenant_of_token(User.email_verification_token, token))

    # Find user by email and token
    result = await db.execute(
        select(User).where(
            (User.email == email) & 
            (User.email_verification_token == token)
        )
    )
    user = result.scalar_one_or_none()
    
    if not user:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid verification token"
        )
    
    # Mark email as verified
    user.email_verified = True
    user.email_verification_token = None
    await db.commit()
    
    return {"message": "Email successfully verified"}


@router.post("/resend-verification")
async def resend_verification_email(
    current_user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
) -> dict:
    """Resend verification email."""
    if current_user.email_verified:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Email already verified"
        )
    # Each call sends an email: cap it like the password-reset request.
    await enforce_rate_limit("verify_resend_user", str(current_user.id), limit=5, window_seconds=3600)
    
    # Generate new verification token
    verification_token = create_access_token(
        data={"sub": current_user.id, "email": current_user.email, "type": "email_verification"},
        expires_delta=timedelta(hours=24)
    )
    
    current_user.email_verification_token = verification_token
    await db.commit()

    await _publish_account_email(
        "auth.email_verification_requested",
        current_user,
        f"{get_settings().FRONTEND_URL.rstrip('/')}/verify-email/{verification_token}",
    )
    
    return {"message": "Verification email sent"}


class RefreshTokenRequest(BaseModel):
    """Refresh token request schema."""
    refresh_token: str


@router.post("/token/refresh", response_model=Token)
async def refresh_access_token(
    token_data: RefreshTokenRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> Token:
    """Refresh access token using refresh token."""
    import jwt

    # Throttle refresh-token guessing/replay per IP.
    await enforce_rate_limit("token_refresh_ip", client_ip(request), limit=60, window_seconds=3600)

    try:
        # Decode refresh token
        settings = get_settings()
        payload = jwt.decode(token_data.refresh_token, settings.SECRET_KEY, algorithms=[settings.ALGORITHM])
        user_id = payload.get("sub")
        token_type = payload.get("type")
        
        if not user_id or token_type != "refresh":
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid refresh token"
            )
    except jwt.PyJWTError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired refresh token"
        )

    # A refresh request carries no access token, so the session is the default
    # tenant's; the user is found under the tenant the refresh token was signed
    # with (login issues it from the account's own tenant).
    await _bind_tenant(db, payload.get("tenant_id"))

    # Find user
    result = await db.execute(
        select(User).where(User.id == user_id)
    )
    user = result.scalar_one_or_none()
    
    if not user or not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User not found or inactive"
        )

    # Validate token_version — reject tokens revoked by a password change/reset
    # (or logout, which bumps it).
    token_version = payload.get("token_version", 0)
    if token_version != (user.token_version or 0):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token has been revoked"
        )

    # Reject a refresh token whose jti was explicitly revoked (e.g. logout with
    # the refresh token supplied). Fails open if the denylist store is down.
    from core.token_revocation import is_refresh_revoked
    if await is_refresh_revoked(payload.get("jti")):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token has been revoked"
        )

    # NOTE: token_version is deliberately NOT incremented here. Rotating it on
    # every refresh invalidated all of the user's other outstanding tokens, so
    # two tabs (or one page using several API clients) crossing the access-token
    # expiry boundary together would knock each other out -> forced-logout
    # cascade. token_version stays a revoke-all switch flipped only by password
    # change/reset; refresh just re-issues tokens carrying the current version.
    current_version = user.token_version or 0

    # Create new access token
    access_token_expires = timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES)
    access_token = create_access_token(
        data={
            "sub": user.id,
            "tenant_id": user.tenant_id or payload.get("tenant_id"),
            "token_version": current_version,
        },
        expires_delta=access_token_expires
    )

    # Create new refresh token carrying the current (unchanged) version
    new_refresh_token = create_refresh_token(data={
        "sub": user.id,
        "tenant_id": user.tenant_id or payload.get("tenant_id"),
        "token_version": current_version,
    })

    return Token(access_token=access_token, refresh_token=new_refresh_token)


async def _forced_enrollment_session(session_token: str, db: AsyncSession) -> dict:
    """The server-side session a sign-in stored when the tenant requires MFA,
    with the request bound to the tenant stored in it (never the client's)."""
    session_data = await auth_challenges.get(MFA_ENROLLMENT_SESSION, session_token)
    if not session_data:
        raise HTTPException(401, "Sign-in session expired. Please log in again.")
    # The account's tenant, read from the user row (server-side).
    await _bind_tenant(db, await tenant_of_user(session_data["user_id"]))
    return session_data


@router.post("/mfa/enroll/start", response_model=MFAEnrollStartResponse)
async def start_forced_mfa_enrollment(
    request: MFAEnrollStartRequest,
    db: AsyncSession = Depends(get_db),
):
    """Begin the MFA enrollment a tenant's policy requires, before any access token.

    The sign-in returned ``mfa_enrollment_required`` and a session token; until
    now nothing could use it, so a user of a tenant that mandates MFA could
    never finish signing in.
    """
    await enforce_rate_limit(
        "mfa_enroll", request.session_token, limit=10, window_seconds=600,
        detail="Too many attempts. Please log in again.",
    )
    session_data = await _forced_enrollment_session(request.session_token, db)
    enrollment = await MFAService(db).init_mfa_enrollment(session_data["user_id"])
    return MFAEnrollStartResponse(**enrollment)


@router.post("/mfa/enroll/complete", response_model=MFAEnrollCompleteResponse)
async def complete_forced_mfa_enrollment(
    request: MFAEnrollCompleteRequest,
    db: AsyncSession = Depends(get_db),
):
    """Confirm the authenticator code, turn MFA on, and finish signing in.

    The session token is single-use: it is deleted once the sign-in completes.
    """
    await enforce_rate_limit(
        "mfa_enroll", request.session_token, limit=10, window_seconds=600,
        detail="Too many attempts. Please log in again.",
    )
    session_data = await _forced_enrollment_session(request.session_token, db)
    service = MFAService(db)
    user = await service.get_user(session_data["user_id"])
    # Deactivated after the password step: the sign-in can't finish.
    if not user or not user.is_active:
        raise HTTPException(401, "Sign-in session expired. Please log in again.")
    result = await service.complete_mfa_enrollment(session_data["user_id"], request.code)

    settings = get_settings()
    access_token = create_access_token(
        data={
            "sub": session_data["user_id"],
            "email": user.email,
            "is_superuser": user.is_superuser,
            "mfa_verified": True,
            "tenant_id": user.tenant_id or get_current_tenant_id(),
            "token_version": user.token_version or 0,
        },
        expires_delta=timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES)
    )
    refresh_token = create_refresh_token(data={
        "sub": session_data["user_id"],
        "tenant_id": user.tenant_id or get_current_tenant_id(),
        "token_version": user.token_version or 0,
    })

    if not await auth_challenges.consume(MFA_ENROLLMENT_SESSION, request.session_token):
        raise HTTPException(401, "Sign-in session expired. Please log in again.")
    user.last_login_at = datetime.utcnow()
    await db.commit()

    return MFAEnrollCompleteResponse(
        access_token=access_token,
        refresh_token=refresh_token,
        backup_codes=result.get("backup_codes", []),
    )


@router.post("/mfa/verify", response_model=MFAVerifyResponse)
async def verify_mfa_login(
    request: MFAVerifyRequest,
    db: AsyncSession = Depends(get_db)
):
    """Verify MFA code during login."""
    
    # Throttle MFA-code guessing per session token: a 6-digit code is only 1e6
    # possibilities, so cap attempts hard within the session window.
    await enforce_rate_limit(
        "mfa_verify", request.session_token, limit=10, window_seconds=600,
        detail="Too many MFA attempts. Please log in again to get a new code.",
    )

    # Get temporary session from login
    session_data = await auth_challenges.get(MFA_SESSION, request.session_token)
    if not session_data:
        raise HTTPException(401, "MFA session expired. Please log in again to get a new verification code.")
    # The account's tenant, read from the user row (server-side), not anything
    # the client sends.
    await _bind_tenant(db, await tenant_of_user(session_data["user_id"]))

    service = MFAService(db)
    result = await service.verify_mfa_code(
        session_data["user_id"],
        request.code
    )
    
    if not result["valid"]:
        raise HTTPException(401, "Invalid MFA code. Check that the code is current and try again.")
    
    # Generate final JWT token
    settings = get_settings()
    user = await service.get_user(session_data["user_id"])
    # Deactivated after the password step: the sign-in can't finish.
    if not user or not user.is_active:
        raise HTTPException(401, "MFA session expired. Please log in again to get a new verification code.")
    access_token = create_access_token(
        data={
            "sub": session_data["user_id"],
            "email": user.email,
            "is_superuser": user.is_superuser,
            "mfa_verified": True,
            "tenant_id": user.tenant_id or get_current_tenant_id(),
            "token_version": user.token_version or 0,
        },
        expires_delta=timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES)
    )
    
    refresh_token = create_refresh_token(data={
        "sub": session_data["user_id"],
        "tenant_id": user.tenant_id or get_current_tenant_id(),
        "token_version": user.token_version or 0,
    })

    # The session works once: of two requests with the same code, one wins.
    if not await auth_challenges.consume(MFA_SESSION, request.session_token):
        raise HTTPException(401, "MFA session expired. Please log in again to get a new verification code.")

    # Update last login (user already fetched above)
    user.last_login_at = datetime.utcnow()
    await db.commit()

    return MFAVerifyResponse(
        access_token=access_token,
        refresh_token=refresh_token,
        token_type="bearer",
        backup_code_used=result.get("backup_code_used", False),
        remaining_backup_codes=result.get("remaining_codes")
    )