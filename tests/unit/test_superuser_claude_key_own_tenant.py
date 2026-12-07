"""Migration ``ck1ow2nt3nt4``: on hosted, a superuser's Claude key is not the platform's.

ac1tn2rl3s4 made every adapter config a superuser saved with no tenant a 'system' row, which every
tenant falls back to. Bobby, 6 Dec 2026: "keep my Claude key private". Each test seeds the rows ac1
leaves on a hosted-shaped database in one transaction, runs the migration's ``move`` on that
connection, and rolls back.
"""
import importlib.util
import json
import uuid
from pathlib import Path

import pytest
from sqlalchemy import text

from core.crypto import encrypt_data

MIGRATION = (Path(__file__).resolve().parents[2] / "migrations" / "versions"
             / "ck1ow2nt3nt4_superuser_claude_key_own_tenant.py")
RUN = uuid.uuid4().hex[:8]


def _migration():
    spec = importlib.util.spec_from_file_location("ck1ow2nt3nt4", MIGRATION)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


async def _exec(conn, sql, **params):
    return await conn.execute(text(sql), params)


async def _user(conn, user_id, tenant_id, superuser):
    await _exec(conn, "INSERT INTO users (id, email, hashed_password, is_active, is_superuser, tenant_id) "
                      "VALUES (:id, :email, 'x', true, :su, :t)",
                id=user_id, email=f"{user_id}@example.test", su=superuser, t=tenant_id)


async def _config(conn, user_id, adapter_type, tenant_id="system"):
    config_id = str(uuid.uuid4())
    await _exec(conn, "INSERT INTO adapter_configs (id, user_id, tenant_id, adapter_type, name, credentials, "
                      "enabled, created_at, updated_at) VALUES (CAST(:id AS uuid), :u, :t, :a, :n, "
                      "CAST(:c AS json), true, now(), now())",
                id=config_id, u=user_id, t=tenant_id, a=adapter_type, n=f"{adapter_type}-{RUN}",
                c=json.dumps(encrypt_data({"api_key": f"sk-{RUN}"})))
    return config_id


async def _tenant_of(conn, config_id):
    return (await _exec(conn, "SELECT tenant_id FROM adapter_configs WHERE id = CAST(:id AS uuid)",
                        id=config_id)).scalar_one()


async def _hosted_shaped(conn):
    """What ac1 leaves on hosted: the superuser's Claude key and a platform key of another adapter,
    both 'system'; a user's own key in the user's tenant."""
    own_tenant = f"t-ck1-{RUN}"
    owner, user = f"u-ck1-su-{RUN}", f"u-ck1-user-{RUN}"
    await _exec(conn, "SELECT set_config('app.is_admin', 'true', true)")
    await _exec(conn, "INSERT INTO tenants (id, name, display_name, status, settings, created_at, updated_at) "
                      "VALUES (:id, :id, :id, 'active', '{}'::json, now(), now())", id=own_tenant)
    await _user(conn, owner, own_tenant, superuser=True)
    await _user(conn, user, own_tenant, superuser=False)
    return {
        "own_tenant": own_tenant,
        "claude": await _config(conn, owner, "claude"),
        "platform_openai": await _config(conn, owner, "openai"),
        "users_own": await _config(conn, user, "claude", tenant_id=own_tenant),
    }


async def _run(conn, hosted):
    return await conn.run_sync(lambda sync: _migration().move(sync, hosted))


@pytest.mark.asyncio
async def test_on_hosted_no_superuser_claude_key_stays_the_platforms(loop_local_app_sessions):
    async with loop_local_app_sessions() as session:
        conn = await session.connection()
        rows = await _hosted_shaped(conn)

        counts = await _run(conn, hosted=True)

        assert await _tenant_of(conn, rows["claude"]) == rows["own_tenant"]
        assert await _tenant_of(conn, rows["platform_openai"]) == "system"
        assert await _tenant_of(conn, rows["users_own"]) == rows["own_tenant"]
        left = (await _exec(conn, "SELECT count(*) FROM adapter_configs c JOIN users u ON u.id = c.user_id "
                                  "WHERE c.tenant_id = 'system' AND c.adapter_type = 'claude' "
                                  "AND u.is_superuser")).scalar_one()
        assert left == 0, "a superuser's Claude key is still every tenant's fallback"
        assert counts["moved"] >= 1
        assert await _run(conn, hosted=True) == {"moved": 0, "moved_to_default_tenant": 0}
        await session.rollback()


@pytest.mark.asyncio
async def test_self_hosted_keeps_its_platform_keys(loop_local_app_sessions):
    async with loop_local_app_sessions() as session:
        conn = await session.connection()
        rows = await _hosted_shaped(conn)

        assert await _run(conn, hosted=False) == {"moved": 0, "moved_to_default_tenant": 0}
        assert await _tenant_of(conn, rows["claude"]) == "system"
        await session.rollback()


def test_hosted_is_detected_on_the_seed_job_and_the_service(monkeypatch):
    module = _migration()
    for name in ("K_SERVICE", "CLOUD_RUN_JOB", "DEPLOYMENT_TYPE"):
        monkeypatch.delenv(name, raising=False)
    assert module._hosted() is False
    monkeypatch.setenv("CLOUD_RUN_JOB", "aictrlnet-seed")
    assert module._hosted() is True
    monkeypatch.delenv("CLOUD_RUN_JOB")
    monkeypatch.setenv("K_SERVICE", "enterprise")
    assert module._hosted() is True
