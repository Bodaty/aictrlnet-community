"""Migration ``ok1ky2en3cr4`` moves clear-text organization LLM keys into encrypted credentials.

Each test seeds tenants, users and settings in one transaction, runs the migration's ``migrate``
on that transaction's connection, checks the result, and rolls back (the default tenant's settings
included).
"""
import importlib.util
import json
import uuid
from datetime import datetime
from pathlib import Path

import pytest
from sqlalchemy import text

from core.crypto import decrypt_data, encrypt_data

MIGRATION = (Path(__file__).resolve().parents[2] / "migrations" / "versions"
             / "ok1ky2en3cr4_org_llm_keys_encrypted.py")
RUN = uuid.uuid4().hex[:8]
RAW = {name: f"sk-{name}-{RUN}" for name in ("a", "c", "d", "e")}


def _migration():
    spec = importlib.util.spec_from_file_location("ok1ky2en3cr4", MIGRATION)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


async def _exec(conn, sql, **params):
    return await conn.execute(text(sql), params)


async def _tenant(conn, tenant_id, refs, trial=False):
    await _exec(conn, "INSERT INTO tenants (id, name, display_name, status, settings, created_at, updated_at) "
                      "VALUES (:id, :id, :id, 'active', CAST(:s AS json), now(), now())",
                id=tenant_id, s=json.dumps({"llm": {"api_key_refs": refs, "trial_mode": trial}}))


async def _user(conn, user_id, tenant_id, superuser=False, created="2026-01-01"):
    await _exec(conn, "INSERT INTO users (id, email, hashed_password, is_active, is_superuser, tenant_id, created_at) "
                      "VALUES (:id, :email, 'x', true, :su, :t, :c)",
                id=user_id, email=f"{user_id}@example.test", su=superuser, t=tenant_id,
                c=datetime.fromisoformat(created))


async def _settings(conn, tenant_id):
    raw = (await _exec(conn, "SELECT settings FROM tenants WHERE id = :id", id=tenant_id)).scalar()
    if raw is None:
        return {}
    return raw if isinstance(raw, dict) else json.loads(raw)


async def _credential(conn, ref):
    return (await _exec(conn, "SELECT tenant_id, adapter_type, user_id, credentials FROM adapter_configs "
                              "WHERE id = CAST(:id AS uuid)", id=ref)).first()


async def _run(conn, hosted):
    return await conn.run_sync(lambda sync: _migration().migrate(sync, hosted))


@pytest.mark.asyncio
async def test_clear_keys_become_encrypted_credentials_and_a_second_run_changes_nothing(loop_local_app_sessions):
    a, b, c = (f"t-okm-{x}-{RUN}" for x in "abc")
    async with loop_local_app_sessions() as session:
        conn = await session.connection()
        await _exec(conn, "SELECT set_config('app.is_admin', 'true', true)")
        await _tenant(conn, a, {"claude": RAW["a"], "ollama": "not-a-key"})
        await _user(conn, f"u-a-plain-{RUN}", a, created="2025-01-01")
        await _user(conn, f"u-a-admin-{RUN}", a, superuser=True)
        await _user(conn, f"u-b-{RUN}", b)
        own = str(uuid.uuid4())
        await _exec(conn, "INSERT INTO adapter_configs (id, user_id, tenant_id, adapter_type, name, credentials, "
                          "enabled, created_at, updated_at) VALUES (CAST(:id AS uuid), :u, :t, 'openai', 'org-llm-openai', "
                          "CAST(:c AS json), true, now(), now())",
                    id=own, u=f"u-b-{RUN}", t=b, c=json.dumps(encrypt_data({"api_key": "kept"})))
        await _tenant(conn, b, {"openai": own})
        await _tenant(conn, c, {"openai": RAW["c"]})   # no user to own a credential
        e = f"t-okm-e-{RUN}"
        await _tenant(conn, e, {"openai": RAW["e"]})
        await _user(conn, f"u-e-{RUN}", e)               # no superuser: the earliest user owns it
        default_before = await _settings(conn, "default-tenant")
        await _exec(conn, "UPDATE tenants SET settings = CAST(:s AS json) WHERE id = 'default-tenant'",
                    s=json.dumps({**default_before, "llm": {"api_key_refs": {"openai": RAW["d"]}}}))

        counts = await _run(conn, hosted=True)

        a_settings = await _settings(conn, a)
        refs = a_settings["llm"]["api_key_refs"]
        assert list(refs) == ["anthropic"]
        tenant, adapter, owner, creds = await _credential(conn, refs["anthropic"])
        assert (tenant, adapter, owner) == (a, "claude", f"u-a-admin-{RUN}")
        assert decrypt_data(creds) == {"api_key": RAW["a"]}

        assert (await _settings(conn, b))["llm"]["api_key_refs"] == {"openai": own}
        c_llm = (await _settings(conn, c))["llm"]
        assert (c_llm["api_key_refs"], c_llm["trial_mode"]) == ({}, False)   # trial untouched (G109)
        e_ref = (await _settings(conn, e))["llm"]["api_key_refs"]["openai"]
        assert (await _credential(conn, e_ref))[2] == f"u-e-{RUN}"
        d_llm = (await _settings(conn, "default-tenant"))["llm"]
        assert d_llm["api_key_refs"] == {}      # hosted: never a credential every signup would share

        everything = json.dumps([await _settings(conn, t) for t in (a, b, c, e, "default-tenant")])
        assert not any(key in everything for key in RAW.values())
        assert counts["moved"] >= 2 and counts["kept"] >= 1 and counts["removed"] >= 3
        assert counts["moved_to_non_superuser"] >= 1

        rows_before = (await _exec(conn, "SELECT count(*) FROM adapter_configs WHERE tenant_id IN (:a, :b)",
                                   a=a, b=b)).scalar()
        await _run(conn, hosted=True)
        assert (await _settings(conn, a))["llm"]["api_key_refs"] == refs
        assert (await _settings(conn, b))["llm"]["api_key_refs"] == {"openai": own}
        assert (await _exec(conn, "SELECT count(*) FROM adapter_configs WHERE tenant_id IN (:a, :b)",
                            a=a, b=b)).scalar() == rows_before
        await session.rollback()


@pytest.mark.asyncio
async def test_a_self_hosted_default_tenant_key_becomes_the_shared_credential(loop_local_app_sessions):
    async with loop_local_app_sessions() as session:
        conn = await session.connection()
        await _exec(conn, "SELECT set_config('app.is_admin', 'true', true)")
        await _user(conn, f"u-default-{RUN}", None, superuser=True, created="2000-01-01")
        before = await _settings(conn, "default-tenant")
        await _exec(conn, "UPDATE tenants SET settings = CAST(:s AS json) WHERE id = 'default-tenant'",
                    s=json.dumps({**before, "llm": {"api_key_refs": {"deepseek": RAW["e"]}}}))

        await _run(conn, hosted=False)

        refs = (await _settings(conn, "default-tenant"))["llm"]["api_key_refs"]
        tenant, adapter, _, creds = await _credential(conn, refs["deepseek"])
        assert (tenant, adapter) == (None, "deepseek")
        assert decrypt_data(creds) == {"api_key": RAW["e"]}
        await session.rollback()
