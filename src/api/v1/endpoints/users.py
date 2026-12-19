"""User-related endpoints."""

from datetime import datetime
from core.trial_days import trial_days_left
from typing import Dict, Any, Optional, List
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func, or_
from sqlalchemy.orm import selectinload

from core.database import get_db
from core.published_credentials import hash_user_password
from core.security import get_current_active_user
from core.dependencies import EDITION_RANK, get_current_user_safe, require_superuser
from core.tenant_context import writer_tenant
from core.enforcement_dependency import enforce_user_limit
from models.user import User
from models.subscription import Subscription, SubscriptionPlan, SubscriptionStatus
from schemas.user import UserCreate, UserUpdate, UserResponse
from api.v1.endpoints._auth_helpers import get_safe_user_id, get_safe_attr

# Import sub-routers
from .api_keys import router as api_keys_router
from .webhooks import router as webhooks_router
from core.utc import as_utc

router = APIRouter()

# Include sub-routers
router.include_router(api_keys_router)
router.include_router(webhooks_router)


async def _get_edition_from_subscription(db: AsyncSession, user_id: str) -> Optional[str]:
    """Derive user's edition from their active subscription plan."""
    try:
        result = await db.execute(
            select(SubscriptionPlan.name)
            .join(Subscription, Subscription.plan_id == SubscriptionPlan.id)
            .where(
                Subscription.user_id == user_id,
                Subscription.status == SubscriptionStatus.ACTIVE,
            )
            .limit(1)
        )
        plan_name = result.scalar_one_or_none()
        if not plan_name:
            return None
        plan_lower = plan_name.lower()
        if "enterprise" in plan_lower:
            return "enterprise"
        elif "business" in plan_lower:
            return "business"
        return "community"
    except Exception:
        return None


async def effective_edition(db: AsyncSession, user_id: str, stored_edition: Optional[str]) -> str:
    """The edition a user is served as: their active subscription's plan, else
    their own `edition` (what /users/me reports and HitLai gates features on)."""
    return await _get_edition_from_subscription(db, user_id) or stored_edition or "community"


async def _granted_edition(db: AsyncSession, creator, requested: Optional[str]) -> str:
    """The edition an administrator may give a login: their own by default, and
    never above it."""
    creator_edition = await effective_edition(
        db, str(get_safe_user_id(creator)), get_safe_attr(creator, "edition")
    )
    if requested is None:
        return creator_edition
    if EDITION_RANK.get(requested, 0) > EDITION_RANK.get(creator_edition, 0):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Cannot grant the {requested} edition: your own is {creator_edition}",
        )
    return requested


@router.get("/me")
async def get_current_user(
    current_user = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
):
    """Get current user information."""
    # Handle both User object and dict
    if hasattr(current_user, 'id'):
        # Derive edition from active subscription (not the static user field)
        edition = await effective_edition(db, str(current_user.id), current_user.edition)

        # Get trial status
        trial_active = False
        trial_days_remaining = None
        trial_end_str = None
        try:
            trial_result = await db.execute(
                select(Subscription).where(
                    Subscription.user_id == current_user.id,
                    Subscription.status.in_([SubscriptionStatus.TRIALING, SubscriptionStatus.EXPIRED])
                )
            )
            trial_sub = trial_result.scalar_one_or_none()
            if trial_sub and trial_sub.trial_end:
                now = datetime.utcnow()
                trial_active = trial_sub.status == SubscriptionStatus.TRIALING and as_utc(trial_sub.trial_end) > as_utc(now)
                trial_days_remaining = trial_days_left(trial_sub.trial_end, now) if trial_active else 0
                trial_end_str = trial_sub.trial_end.isoformat()
        except Exception:
            pass

        # User object
        return {
            "id": str(current_user.id),
            "email": current_user.email,
            "name": current_user.full_name or current_user.username or "Test User",
            "edition": edition,
            "roles": ["admin"] if current_user.is_superuser else ["user"],
            "is_superuser": bool(current_user.is_superuser),
            "permissions": [],
            "trial_active": trial_active,
            "trial_days_remaining": trial_days_remaining,
            "trial_end": trial_end_str,
            "email_verified": bool(get_safe_attr(current_user, 'email_verified', False)),
            "metadata": {
                "last_login": str(get_safe_attr(current_user, 'last_login_at')) if get_safe_attr(current_user, 'last_login_at') else None,
                "created_at": str(get_safe_attr(current_user, 'created_at')) if get_safe_attr(current_user, 'created_at') else None,
                "preferences": get_safe_attr(current_user, 'preferences') or {
                    "language": "en",
                    "timezone": "UTC",
                    "theme": "light"
                }
            }
        }
    else:
        # Dict (legacy)
        return {
            "id": current_user.get("sub", "anonymous"),
            "email": current_user.get("email", "user@example.com"),
            "name": current_user.get("name", "Test User"),
            "edition": current_user.get("edition", "community"),
            "roles": ["admin"] if current_user.get("is_superuser") else ["user"],
            "permissions": current_user.get("permissions", []),
            "trial_active": False,
            "trial_days_remaining": None,
            "trial_end": None,
            "metadata": {
                "last_login": current_user.get("last_login"),
                "created_at": current_user.get("created_at"),
                "preferences": {
                    "language": "en",
                    "timezone": "UTC",
                    "theme": "light"
                }
            }
        }


@router.put("/me")
async def update_current_user(
    updates: dict,
    current_user = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
):
    """Update current user's profile (name, etc.)."""
    if not hasattr(current_user, 'id'):
        raise HTTPException(status_code=400, detail="Cannot update dev token user")

    allowed_fields = {"name", "full_name", "username"}
    for key, value in updates.items():
        if key in ("name", "full_name"):
            current_user.full_name = value
        elif key == "username":
            current_user.username = value

    await db.commit()
    await db.refresh(current_user)

    return {
        "id": str(current_user.id),
        "email": current_user.email,
        "name": current_user.full_name or current_user.username or "Test User",
        "message": "Profile updated successfully"
    }


@router.get("/me/preferences")
async def get_current_user_preferences(
    current_user = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
):
    """Get current user's preferences."""
    # Handle both User object and dict
    if get_safe_attr(current_user, 'preferences') is not None:
        # User object - return actual preferences from database
        preferences = get_safe_attr(current_user, 'preferences') or {}
        
        # Merge with defaults to ensure all expected fields exist
        default_preferences = {
            "notifications": {
                "email": True,
                "in_app": True,
                "browser": False,
                "approval_requests": True,
                "workflow_completion": True,
                "system_alerts": True
            },
            "ui_preferences": {
                "theme": "light",
                "compact_mode": False,
                "show_welcome": True,
                "default_view": "workflows"
            }
        }
        
        # Deep merge preferences with defaults
        merged_preferences = default_preferences.copy()
        if preferences:
            if "notifications" in preferences:
                merged_preferences["notifications"].update(preferences["notifications"])
            if "ui_preferences" in preferences:
                merged_preferences["ui_preferences"].update(preferences["ui_preferences"])
            # Add any other top-level preferences
            for key, value in preferences.items():
                if key not in ["notifications", "ui_preferences"]:
                    merged_preferences[key] = value
        
        return {"preferences": merged_preferences}
    else:
        # Dict (legacy) - return default preferences
        return {
            "preferences": {
                "notifications": {
                    "email": True,
                    "in_app": True,
                    "browser": False,
                    "approval_requests": True,
                    "workflow_completion": True,
                    "system_alerts": True
                },
                "ui_preferences": {
                    "theme": "light",
                    "compact_mode": False,
                    "show_welcome": True,
                    "default_view": "workflows"
                }
            }
        }


@router.put("/me/preferences")
async def update_current_user_preferences(
    preferences_data: Dict[str, Any],
    current_user = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
):
    """Update current user's preferences."""
    # Handle both User object and dict
    if hasattr(current_user, 'id'):
        # User object - update preferences in database
        # Get fresh user object to ensure we have write access
        result = await db.execute(
            select(User).where(User.id == current_user.id)
        )
        user = result.scalar_one_or_none()
        
        if not user:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="User not found"
            )
        
        # Extract preferences from request body
        # The frontend sends { preferences: {...} }
        new_preferences = preferences_data.get("preferences", preferences_data)
        
        # Merge with existing preferences
        existing_preferences = user.preferences or {}
        
        # Create a deep copy to avoid mutation issues
        import copy
        updated_preferences = copy.deepcopy(existing_preferences)
        
        # Deep merge for nested objects
        if "notifications" in new_preferences:
            if "notifications" not in updated_preferences:
                updated_preferences["notifications"] = {}
            updated_preferences["notifications"].update(new_preferences["notifications"])
        
        if "ui_preferences" in new_preferences:
            if "ui_preferences" not in updated_preferences:
                updated_preferences["ui_preferences"] = {}
            updated_preferences["ui_preferences"].update(new_preferences["ui_preferences"])
        
        # Add any other top-level preferences
        for key, value in new_preferences.items():
            if key not in ["notifications", "ui_preferences"]:
                updated_preferences[key] = value
        
        # Update user preferences with the new object
        user.preferences = updated_preferences
        
        # Ensure the update is marked as dirty for SQLAlchemy
        from sqlalchemy.orm.attributes import flag_modified
        flag_modified(user, "preferences")
        
        await db.commit()
        await db.refresh(user)
        
        return {"preferences": user.preferences}
    else:
        # Dict (legacy) - just return the updated preferences
        new_preferences = preferences_data.get("preferences", preferences_data)
        return {"preferences": new_preferences}


@router.get("/app-settings")
async def get_app_settings(
    current_user = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
):
    """Get user's application settings."""
    # Default settings — empty model values = system auto-select
    # The LLM tier resolver dynamically picks the best available Ollama model per tier
    default_settings = {
        "aiModel": "",  # Legacy field (empty = auto-select)
        "preferredFastModel": "",  # Auto-select from available models
        "preferredBalancedModel": "",  # Auto-select from available models
        "preferredQualityModel": "",  # Auto-select from available models
        "theme": "light",
        "notifications": {
            "email": True,
            "inApp": True,
            "workflow": True
        },
        "workspace": {
            "defaultView": "grid",
            "autoSave": True,
            "saveInterval": 30
        },
        "nlp": {
            "enabled": True,
            "streaming": True,
            "suggestions": True
        }
    }

    # Handle both User object and dict
    if hasattr(current_user, 'id'):
        user_id = str(current_user.id)

        # Try to get saved settings from database
        result = await db.execute(
            select(User).where(User.id == current_user.id)
        )
        user = result.scalar_one_or_none()

        if user and user.preferences and 'app_settings' in user.preferences:
            # Merge saved settings with defaults
            saved_settings = user.preferences.get('app_settings', {})
            settings = {**default_settings, **saved_settings}
            return {
                "userId": user_id,
                **settings
            }
    else:
        user_id = current_user.get("sub", "anonymous")

    return {
        "userId": user_id,
        **default_settings
    }


@router.put("/app-settings")
async def update_app_settings(
    settings: Dict[str, Any],
    current_user = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
):
    """Update user's application settings."""
    # Handle both User object and dict
    if hasattr(current_user, 'id'):
        # User object - update preferences in database
        result = await db.execute(
            select(User).where(User.id == current_user.id)
        )
        user = result.scalar_one_or_none()

        if user:
            # Store app settings in user preferences
            if not user.preferences:
                user.preferences = {}

            # Store app settings under 'app_settings' key
            user.preferences['app_settings'] = settings

            # ALSO store aiModel and tier models at top level for LLM service to find
            if 'aiModel' in settings:
                user.preferences['aiModel'] = settings['aiModel']
            if 'preferredFastModel' in settings:
                user.preferences['preferredFastModel'] = settings['preferredFastModel']
            if 'preferredBalancedModel' in settings:
                user.preferences['preferredBalancedModel'] = settings['preferredBalancedModel']
            if 'preferredQualityModel' in settings:
                user.preferences['preferredQualityModel'] = settings['preferredQualityModel']

            # Ensure the update is marked as dirty for SQLAlchemy
            from sqlalchemy.orm.attributes import flag_modified
            flag_modified(user, "preferences")

            await db.commit()
            await db.refresh(user)

            return {
                **settings,
                "userId": str(user.id),
                "updated": True
            }

    # Fallback for dict or if user not found
    user_id = get_safe_user_id(current_user) or "anonymous"
    return {
        **settings,
        "userId": user_id,
        "updated": True
    }

@router.patch("/app-settings")
async def update_app_settings_patch(
    settings: Dict[str, Any],
    current_user = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
):
    """Update user's application settings (PATCH method for backwards compatibility)."""
    return await update_app_settings(settings, current_user, db)


def _serialize_user_profile(user) -> Dict[str, Any]:
    """Build the canonical profile-response shape from a User row.

    PUT and GET both round-trip through this so the UI sees the persisted
    values (notifications, phone, timezone, language) on either path.
    """
    prefs = user.preferences or {}
    return {
        "id": str(user.id),
        "email": user.email,
        "name": user.full_name or user.username or "User",
        "phone": prefs.get("phone"),
        "timezone": prefs.get("timezone", "UTC"),
        "language": prefs.get("language", "en"),
        "notifications": prefs.get("notifications") or {
            "email": True, "sms": False, "push": False
        },
        "edition": getattr(user, "edition", "community"),
        "roles": [],
        "permissions": [],
    }


@router.get("/profile")
async def get_user_profile(
    current_user = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
):
    """Get user's profile information from DB (incl. notifications + prefs)."""
    if not hasattr(current_user, "id"):
        # Dev-token / synthetic user — no DB row to read; return what the
        # token carries so the UI still hydrates.
        return {
            "id": "anonymous",
            "email": "user@example.com",
            "name": "Test User",
            "phone": None,
            "timezone": "UTC",
            "language": "en",
            "notifications": {"email": True, "sms": False, "push": False},
            "edition": "community",
            "roles": ["user"],
            "permissions": [],
        }
    return _serialize_user_profile(current_user)


@router.put("/profile")
async def update_user_profile(
    profile_data: Dict[str, Any],
    current_user = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
):
    """Update user's profile information."""
    if not hasattr(current_user, 'id'):
        raise HTTPException(status_code=400, detail="Cannot update dev token user")

    if "name" in profile_data:
        current_user.full_name = profile_data["name"]

    prefs = dict(current_user.preferences or {})
    for key in ("phone", "timezone", "language", "notifications"):
        if key in profile_data:
            prefs[key] = profile_data[key]
    current_user.preferences = prefs

    current_user.updated_at = datetime.utcnow()
    await db.commit()
    await db.refresh(current_user)

    response = _serialize_user_profile(current_user)
    response["message"] = "Profile updated successfully"
    return response


@router.get("/preferences")
async def get_user_preferences(
    current_user: dict = Depends(get_current_user_safe),
    db: AsyncSession = Depends(get_db),
):
    """Get user's preferences."""
    return {
        "language": "en",
        "timezone": "UTC",
        "dateFormat": "MM/DD/YYYY",
        "timeFormat": "12h",
        "firstDayOfWeek": "sunday"
    }


@router.patch("/preferences")
async def update_user_preferences(
    preferences: Dict[str, Any],
    current_user: dict = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
):
    """Update user's preferences."""
    return {
        **preferences,
        "updated": True
    }


# User Management endpoints (admin only)
@router.get("", response_model=Dict[str, Any])
async def list_users(
    limit: int = Query(10, ge=1, le=100),
    offset: int = Query(0, ge=0),
    search: Optional[str] = Query(None),
    db: AsyncSession = Depends(get_db),
    current_user: Dict[str, Any] = Depends(get_current_user_safe),
    _: None = Depends(require_superuser)
):
    """
    List all users with pagination and search.
    
    Requires admin privileges.
    """
    # Build query
    query = select(User)
    
    # Add search filter if provided
    if search:
        query = query.where(
            or_(
                User.email.ilike(f"%{search}%"),
                User.username.ilike(f"%{search}%"),
                User.full_name.ilike(f"%{search}%")
            )
        )
    
    # Get total count
    count_query = select(func.count()).select_from(query.subquery())
    total_result = await db.execute(count_query)
    total = total_result.scalar()
    
    # Apply pagination
    query = query.limit(limit).offset(offset).order_by(User.created_at.desc())
    
    # Execute query
    result = await db.execute(query)
    users = result.scalars().all()
    
    # Convert to response format
    users_data = []
    for user in users:
        users_data.append({
            "id": str(user.id),
            "email": user.email,
            "name": user.full_name or user.username or user.email.split("@")[0],
            "username": user.username,
            "edition": user.edition,
            "roles": ["admin"] if user.is_superuser else ["user"],
            "is_active": user.is_active,
            "is_superuser": user.is_superuser,
            "created_at": user.created_at.isoformat() if user.created_at else None,
            "last_login": user.last_login_at.isoformat() if get_safe_attr(user, 'last_login_at') else None
        })
    
    return {
        "users": users_data,
        "total": total,
        "limit": limit,
        "offset": offset
    }


@router.get("/{user_id}", response_model=Dict[str, Any])
async def get_user(
    user_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: Dict[str, Any] = Depends(get_current_user_safe),
    _: None = Depends(require_superuser)
):
    """
    Get a specific user by ID.
    
    Requires admin privileges.
    """
    # Query user
    result = await db.execute(
        select(User).where(User.id == user_id)
    )
    user = result.scalar_one_or_none()
    
    if not user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found"
        )
    
    return {
        "id": str(user.id),
        "email": user.email,
        "name": user.full_name or user.username or user.email.split("@")[0],
        "full_name": user.full_name,
        "username": user.username,
        "edition": user.edition,
        "roles": ["admin"] if user.is_superuser else ["user"],
        "is_active": user.is_active,
        "is_superuser": user.is_superuser,
        "created_at": user.created_at.isoformat() if user.created_at else None,
        "last_login": user.last_login_at.isoformat() if get_safe_attr(user, 'last_login_at') else None,
        "metadata": {
            "preferences": {
                "language": "en",
                "timezone": "UTC",
                "theme": "light"
            }
        }
    }


@router.post("", response_model=Dict[str, Any], status_code=status.HTTP_201_CREATED)
async def create_user(
    user_data: UserCreate,
    db: AsyncSession = Depends(get_db),
    current_user: Dict[str, Any] = Depends(get_current_user_safe),
    _: None = Depends(require_superuser),
    _limit=Depends(enforce_user_limit),
):
    """
    Create a new user.
    
    Requires admin privileges.
    """
    # Across every tenant: emails are unique platform-wide, and this request's
    # session sees only its own tenant's users.
    from core.tenant_binding import account_taken
    if await account_taken(email=user_data.email):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="User with this email already exists"
        )

    edition = await _granted_edition(db, current_user, user_data.edition)

    # Create new user
    user = User(
        email=user_data.email,
        username=user_data.username or user_data.email.split("@")[0],
        full_name=user_data.full_name,
        hashed_password=await hash_user_password(user_data.password),
        is_active=user_data.is_active if hasattr(user_data, 'is_active') else True,
        is_superuser=user_data.is_superuser if hasattr(user_data, 'is_superuser') else False,
        edition=edition,
        # The creating request's tenant ("default-tenant" when self-hosted).
        # NULL was refused by row-level security on `users`, so this endpoint
        # answered 500 on every edition.
        tenant_id=writer_tenant(db),
    )
    
    db.add(user)
    await db.commit()
    await db.refresh(user)

    # Ids only: editions that keep people in step (human agents) listen for it.
    from events.event_bus import event_bus
    await event_bus.publish("user.created", {"user_id": str(user.id), "tenant_id": user.tenant_id})

    return {
        "id": str(user.id),
        "email": user.email,
        "name": user.full_name or user.username,
        "username": user.username,
        "edition": user.edition,
        "roles": ["admin"] if user.is_superuser else ["user"],
        "is_active": user.is_active,
        "is_superuser": user.is_superuser,
        "created_at": user.created_at.isoformat() if user.created_at else None
    }


@router.put("/{user_id}", response_model=Dict[str, Any])
async def update_user(
    user_id: str,
    user_data: UserUpdate,
    db: AsyncSession = Depends(get_db),
    current_user: Dict[str, Any] = Depends(get_current_user_safe),
    _: None = Depends(require_superuser)
):
    """
    Update a user.
    
    Requires admin privileges.
    """
    # Get user
    result = await db.execute(
        select(User).where(User.id == user_id)
    )
    user = result.scalar_one_or_none()
    
    if not user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found"
        )
    
    # Update fields
    update_data = user_data.dict(exclude_unset=True)

    # Only a change of edition is capped: an admin may still save other
    # fields of a user whose edition is above their own.
    if update_data.get("edition") is not None and update_data["edition"] != user.edition:
        update_data["edition"] = await _granted_edition(db, current_user, update_data["edition"])
    
    # A new password or a deactivation ends every session the user holds, as the self-service
    # reset and change do (auth.py): tokens carry token_version, and an old one no longer matches.
    revoke = "password" in update_data or (update_data.get("is_active") is False and user.is_active)
    if "password" in update_data:
        update_data["hashed_password"] = await hash_user_password(update_data.pop("password"))
        update_data["password_reset_token"] = None  # an outstanding reset link can't undo this one
        update_data["password_reset_expires"] = None
    
    for field, value in update_data.items():
        # A null for a column that can't hold one (the users flags) leaves it as it was.
        if value is None and field in User.__table__.c and not User.__table__.c[field].nullable:
            continue
        if hasattr(user, field):
            setattr(user, field, value)
    if revoke:
        user.token_version = (user.token_version or 0) + 1

    await db.commit()
    await db.refresh(user)
    
    return {
        "id": str(user.id),
        "email": user.email,
        "name": user.full_name or user.username or user.email.split("@")[0],
        "username": user.username,
        "edition": user.edition,
        "roles": ["admin"] if user.is_superuser else ["user"],
        "is_active": user.is_active,
        "is_superuser": user.is_superuser,
        "created_at": user.created_at.isoformat() if user.created_at else None,
        "last_login": user.last_login_at.isoformat() if get_safe_attr(user, 'last_login_at') else None
    }


@router.delete("/{user_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_user(
    user_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: Dict[str, Any] = Depends(get_current_user_safe),
    _: None = Depends(require_superuser)
):
    """
    Delete a user.
    
    Requires admin privileges.
    """
    # Get user
    result = await db.execute(
        select(User).where(User.id == user_id)
    )
    user = result.scalar_one_or_none()
    
    if not user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found"
        )
    
    # Don't allow deleting your own account
    current_user_id = current_user.get("id") or current_user.get("sub")
    if str(user.id) == str(current_user_id):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cannot delete your own account"
        )
    
    await db.delete(user)
    await db.commit()
    
    return None