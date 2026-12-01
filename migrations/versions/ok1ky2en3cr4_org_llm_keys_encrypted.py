"""Organization LLM keys saved in the clear move into encrypted credentials.

The AI model settings page stored the API key an administrator typed in
``tenants.settings -> 'llm' -> 'api_key_refs'``, unencrypted. Each such value becomes the tenant's
encrypted credential for the provider's adapter (``adapter_configs``, as the settings endpoint now
saves keys) and the settings keep only that credential's id. A value that can't be moved is
removed: one for a provider that takes no organization key, one in a tenant with no user to own the
credential, and any in the default tenant on the hosted service, where every self-signup shares
that tenant and a key stored there would pay for all of them. A credential is owned by the
tenant's earliest superuser, else its earliest user (counted). Trial mode is not changed: the
engine's other call paths don't read an organization key yet (G109). References that already name
the tenant's own credential are kept, so a second run changes nothing. Only counts are logged,
never a key.

The downgrade does nothing: the keys are not put back in the clear.

Revision ID: ok1ky2en3cr4
Revises: mi1te2na3nt4
"""

import json
import logging
import os
import uuid

import sqlalchemy as sa
from alembic import op

revision = "ok1ky2en3cr4"
down_revision = "mi1te2na3nt4"
branch_labels = None
depends_on = None

log = logging.getLogger("alembic.runtime.migration")

DEFAULT_TENANT = "default-tenant"
ALIASES = {"claude": "anthropic", "google": "gemini", "google-gemini": "gemini",
           "vertex-ai": "vertex_ai", "vertexai": "vertex_ai"}
# As llm.org_llm_settings.ORG_KEY_ADAPTERS when this migration was written.
ORG_KEY_ADAPTERS = {"openai": "openai", "anthropic": "claude", "gemini": "gemini",
                    "deepseek": "deepseek", "dashscope": "dashscope"}


def _provider(name):
    key = str(name or "").strip().lower()
    return ALIASES.get(key, key)


def _hosted():
    return bool(os.getenv("K_SERVICE") or os.getenv("CLOUD_RUN_JOB")
                or (os.getenv("DEPLOYMENT_TYPE") or "").strip().lower() == "cloud")


def _own_filter(tenant_id):
    if tenant_id == DEFAULT_TENANT:
        return "(tenant_id IS NULL OR tenant_id = 'default-tenant')", {}
    return "tenant_id = :tenant", {"tenant": tenant_id}


def _is_own_credential(conn, tenant_id, provider, ref):
    adapter = ORG_KEY_ADAPTERS.get(provider)
    try:
        ref_id = str(uuid.UUID(str(ref)))
    except (TypeError, ValueError):
        return False
    if adapter is None:
        return False
    where, params = _own_filter(tenant_id)
    return conn.execute(sa.text(
        f"SELECT 1 FROM adapter_configs WHERE id = CAST(:id AS uuid) AND adapter_type = :adapter AND {where}"
    ), {"id": ref_id, "adapter": adapter, **params}).first() is not None


def _owner(conn, tenant_id):
    """(user id, is a superuser) of the user to own the tenant's credential, or (None, False)."""
    where = ("(tenant_id IS NULL OR tenant_id = 'default-tenant')" if tenant_id == DEFAULT_TENANT
             else "tenant_id = :tenant")
    row = conn.execute(sa.text(
        f"SELECT id, is_superuser FROM users WHERE {where} "
        "ORDER BY is_superuser DESC, created_at ASC NULLS LAST, id LIMIT 1"
    ), {"tenant": tenant_id}).first()
    return (row[0], bool(row[1])) if row else (None, False)


def _store(conn, tenant_id, provider, key, owner):
    from core.crypto import encrypt_data

    adapter = ORG_KEY_ADAPTERS[provider]
    name = f"org-llm-{provider}"
    credentials = json.dumps(encrypt_data({"api_key": key}))
    where, params = _own_filter(tenant_id)
    existing = conn.execute(sa.text(
        f"SELECT id FROM adapter_configs WHERE adapter_type = :adapter AND name = :name AND {where} "
        "ORDER BY updated_at DESC LIMIT 1"), {"adapter": adapter, "name": name, **params}).scalar()
    if existing is not None:
        conn.execute(sa.text(
            "UPDATE adapter_configs SET credentials = CAST(:c AS json), enabled = true, updated_at = now() "
            "WHERE id = :id"), {"c": credentials, "id": existing})
        return str(existing)
    new_id = str(uuid.uuid4())
    conn.execute(sa.text(
        "INSERT INTO adapter_configs (id, user_id, tenant_id, adapter_type, name, display_name, "
        "credentials, enabled, test_status, created_at, updated_at, metadata) VALUES "
        "(CAST(:id AS uuid), :user, :tenant, :adapter, :name, :display, CAST(:c AS json), true, "
        "'untested', now(), now(), CAST('{}' AS json))"
    ), {"id": new_id, "user": owner, "tenant": None if tenant_id == DEFAULT_TENANT else tenant_id,
        "adapter": adapter, "name": name, "display": f"Organization {provider} key", "c": credentials})
    return new_id


def migrate(conn, hosted):
    """Move every clear-text key; returns the counts
    {tenants, kept, moved, moved_to_non_superuser, removed}."""
    counts = {"tenants": 0, "kept": 0, "moved": 0, "moved_to_non_superuser": 0, "removed": 0}
    conn.execute(sa.text("SELECT set_config('app.is_admin', 'true', true)"))
    rows = conn.execute(sa.text(
        "SELECT id, settings FROM tenants WHERE settings IS NOT NULL "
        "AND json_typeof(settings::json -> 'llm' -> 'api_key_refs') = 'object'")).all()
    for tenant_id, settings in rows:
        settings = settings if isinstance(settings, dict) else json.loads(settings)
        llm = dict(settings.get("llm") or {})
        refs = llm.get("api_key_refs") or {}
        if not refs:
            continue
        counts["tenants"] += 1
        kept = {}
        owner = None
        owner_is_superuser = False
        for name, value in refs.items():
            provider = _provider(name)
            if _is_own_credential(conn, tenant_id, provider, value):
                kept[provider] = str(value)
                counts["kept"] += 1
                continue
            movable = (provider in ORG_KEY_ADAPTERS and isinstance(value, str) and value.strip()
                       and not (tenant_id == DEFAULT_TENANT and hosted))
            if movable and owner is None:
                owner, owner_is_superuser = _owner(conn, tenant_id)
            if movable and owner:
                kept[provider] = _store(conn, tenant_id, provider, value.strip(), owner)
                counts["moved"] += 1
                if not owner_is_superuser:
                    counts["moved_to_non_superuser"] += 1
            else:
                counts["removed"] += 1
        if kept == refs:
            continue
        llm["api_key_refs"] = kept
        conn.execute(sa.text("UPDATE tenants SET settings = CAST(:s AS json) WHERE id = :id"),
                     {"s": json.dumps({**settings, "llm": llm}), "id": tenant_id})
    return counts


def upgrade():
    counts = migrate(op.get_bind(), _hosted())
    log.info("Organization LLM keys: %(tenants)s tenants, %(kept)s already credentials, "
             "%(moved)s moved to encrypted credentials (%(moved_to_non_superuser)s owned by a "
             "user who is not a superuser), %(removed)s removed", counts)


def downgrade():
    pass
