"""Expired staged files and their blobs are purged (G97).

The blob-guard tests run anywhere; the row tests need Postgres (the `db` fixture).
"""
import os
import uuid
from datetime import datetime, timedelta

import pytest
import pytest_asyncio
from sqlalchemy import delete, select

from models.staged_file import StagedFile
from models.user import User
from services import file_staging
from services.file_staging import delete_staged_file, purge_expired_staged_files


@pytest.fixture
def staged_dir(tmp_path, monkeypatch):
    d = tmp_path / "staged"
    d.mkdir()

    class _S:
        STAGED_FILES_DIR = str(d)

    monkeypatch.setattr(file_staging, "get_settings", lambda: _S)
    return d


def test_blob_outside_staged_dir_is_never_deleted(staged_dir, tmp_path):
    outside = tmp_path / "precious.txt"
    outside.write_text("keep")
    assert file_staging._remove_blob(str(outside)) is True
    assert outside.exists()
    assert file_staging._remove_blob(str(staged_dir / ".." / "precious.txt")) is True
    assert outside.exists()


def test_symlink_escaping_staged_dir_is_not_followed(staged_dir, tmp_path):
    outside = tmp_path / "precious.txt"
    outside.write_text("keep")
    link = staged_dir / "link"
    os.symlink(outside, link)
    assert file_staging._remove_blob(str(link)) is True
    assert outside.exists()


def test_blob_inside_staged_dir_is_deleted_and_missing_is_tolerated(staged_dir):
    blob = staged_dir / "a"
    blob.write_bytes(b"x")
    assert file_staging._remove_blob(str(blob)) is True
    assert not blob.exists()
    assert file_staging._remove_blob(str(blob)) is True


def _age(path, hours):
    t = os.path.getmtime(path) - hours * 3600
    os.utime(path, (t, t), follow_symlinks=False)


def test_sweep_deletes_only_blobs_older_than_the_ttl_plus_margin(staged_dir):
    old, fresh, edge = staged_dir / "old", staged_dir / "fresh", staged_dir / "edge"
    for p in (old, fresh, edge):
        p.write_bytes(b"x")
    _age(old, 26)
    _age(edge, 24.5)
    assert file_staging.sweep_stale_staged_blobs() == 1
    assert not old.exists()
    assert fresh.exists() and edge.exists()


def test_sweep_never_follows_symlinks_or_touches_directories_or_outside_files(staged_dir, tmp_path):
    outside = tmp_path / "precious.txt"
    outside.write_text("keep")
    _age(outside, 48)
    link = staged_dir / "link"
    os.symlink(outside, link)
    _age(link, 48)
    sub = staged_dir / "sub"
    sub.mkdir()
    nested = sub / "nested"
    nested.write_bytes(b"x")
    _age(nested, 48)
    _age(sub, 48)
    assert file_staging.sweep_stale_staged_blobs() == 0
    assert outside.exists() and link.is_symlink() and nested.exists()


def test_sweep_of_a_missing_staged_dir_is_a_no_op(tmp_path, monkeypatch):
    class _S:
        STAGED_FILES_DIR = str(tmp_path / "never-created")

    monkeypatch.setattr(file_staging, "get_settings", lambda: _S)
    assert file_staging.sweep_stale_staged_blobs() == 0


@pytest.mark.asyncio
async def test_schedule_purge_runs_the_blob_sweep_on_this_instance(staged_dir, monkeypatch):
    import asyncio

    from core import background_workers
    from services import conversation_jobs

    async def nothing(*a, **k):
        return 0

    old = staged_dir / "old"
    old.write_bytes(b"x")
    _age(old, 30)
    monkeypatch.setattr(background_workers, "background_workers_enabled", lambda: True)
    monkeypatch.setattr(conversation_jobs, "purge_expired", nothing)
    monkeypatch.setattr(file_staging, "purge_expired_staged_files", nothing)
    monkeypatch.setattr(conversation_jobs, "_last_purge", float("-inf"))
    conversation_jobs.schedule_purge()
    await asyncio.gather(*list(conversation_jobs._tasks))
    assert not old.exists()


@pytest.fixture
def app_session_maker(test_engine, monkeypatch):
    """The purge and the file step open the app's own sessions; give this test's loop a
    NullPool engine for them, as the app's pooled one is bound to the first test's loop."""
    import core.database as database
    from core.config import get_settings
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
    from sqlalchemy.pool import NullPool

    engine = create_async_engine(str(get_settings().DATABASE_URL), poolclass=NullPool,
                                 connect_args={"server_settings": database._SESSION_DEFAULTS})
    maker = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    monkeypatch.setattr(database, "get_session_maker", lambda: maker)
    return maker


@pytest_asyncio.fixture
async def user_id(db, app_session_maker):
    uid = str(uuid.uuid4())
    db.add(User(id=uid, email=f"staged-{uid}@test.local", username=f"st-{uid[:8]}",
                hashed_password="x", edition="community", is_active=True, tenant_id="default-tenant"))
    await db.commit()
    yield uid
    await db.execute(delete(StagedFile).where(StagedFile.user_id == uid))
    await db.execute(delete(User).where(User.id == uid))
    await db.commit()


async def _stage(db, user_id, staged_dir, expires_in, write_blob=True):
    fid = uuid.uuid4()
    path = staged_dir / str(fid)
    if write_blob:
        path.write_bytes(b"x")
    db.add(StagedFile(id=fid, user_id=user_id, filename="f.txt", content_type="text/plain",
                      file_size=1, storage_path=str(path),
                      expires_at=datetime.utcnow() + expires_in))
    await db.commit()
    return fid, path


async def _exists(db, fid):
    db.expire_all()
    return (await db.execute(select(StagedFile.id).where(StagedFile.id == fid))).first() is not None


@pytest.mark.asyncio
async def test_expired_row_and_blob_deleted(db, user_id, staged_dir):
    fid, path = await _stage(db, user_id, staged_dir, timedelta(hours=-1))
    assert await purge_expired_staged_files() >= 1
    assert not await _exists(db, fid)
    assert not path.exists()


@pytest.mark.asyncio
async def test_unexpired_kept(db, user_id, staged_dir):
    fid, path = await _stage(db, user_id, staged_dir, timedelta(hours=1))
    await purge_expired_staged_files()
    assert await _exists(db, fid)
    assert path.exists()


@pytest.mark.asyncio
async def test_missing_blob_does_not_stop_purge(db, user_id, staged_dir):
    gone, _ = await _stage(db, user_id, staged_dir, timedelta(hours=-2), write_blob=False)
    other, other_path = await _stage(db, user_id, staged_dir, timedelta(hours=-1))
    assert await purge_expired_staged_files() >= 2
    assert not await _exists(db, gone)
    assert not await _exists(db, other)
    assert not other_path.exists()


@pytest.mark.asyncio
async def test_bad_row_path_outside_dir_drops_row_keeps_file(db, user_id, staged_dir, tmp_path):
    outside = tmp_path / "precious.txt"
    outside.write_text("keep")
    fid = uuid.uuid4()
    db.add(StagedFile(id=fid, user_id=user_id, filename="f.txt", content_type="text/plain",
                      file_size=1, storage_path=str(outside),
                      expires_at=datetime.utcnow() - timedelta(hours=1)))
    await db.commit()
    await purge_expired_staged_files()
    assert not await _exists(db, fid)
    assert outside.exists()


@pytest.mark.asyncio
async def test_delete_staged_file_removes_one_row_and_blob(db, user_id, staged_dir):
    victim, victim_path = await _stage(db, user_id, staged_dir, timedelta(hours=5))
    bystander, bystander_path = await _stage(db, user_id, staged_dir, timedelta(hours=5))
    await delete_staged_file(str(victim))
    assert not await _exists(db, victim) and not victim_path.exists()
    assert await _exists(db, bystander) and bystander_path.exists()
    await delete_staged_file(str(victim))


def test_blob_that_cannot_be_removed_reports_false(staged_dir):
    stuck = staged_dir / "stuck"
    stuck.mkdir()
    assert file_staging._remove_blob(str(stuck)) is False
    assert stuck.exists()


async def _stage_stuck(db, user_id, staged_dir, expired_ago):
    fid = uuid.uuid4()
    stuck = staged_dir / str(fid)
    stuck.mkdir()
    db.add(StagedFile(id=fid, user_id=user_id, filename="f.txt", content_type="text/plain",
                      file_size=1, storage_path=str(stuck),
                      expires_at=datetime.utcnow() - expired_ago))
    await db.commit()
    return fid


@pytest.mark.asyncio
async def test_row_kept_for_retry_within_grace_when_blob_will_not_delete(db, user_id, staged_dir):
    fid = await _stage_stuck(db, user_id, staged_dir, timedelta(hours=2))
    await purge_expired_staged_files()
    assert await _exists(db, fid)


@pytest.mark.asyncio
async def test_row_dropped_after_grace_even_if_blob_will_not_delete(db, user_id, staged_dir):
    fid = await _stage_stuck(db, user_id, staged_dir, timedelta(hours=25))
    await purge_expired_staged_files()
    assert not await _exists(db, fid)


@pytest.mark.asyncio
async def test_purge_handles_more_rows_than_one_batch(db, user_id, staged_dir, monkeypatch):
    monkeypatch.setattr(file_staging, "_PURGE_BATCH", 2)
    ids = [(await _stage(db, user_id, staged_dir, timedelta(hours=-1)))[0] for _ in range(5)]
    assert await purge_expired_staged_files() >= 5
    for fid in ids:
        assert not await _exists(db, fid)


@pytest.mark.asyncio
async def test_batch_loop_terminates_when_a_row_is_kept_for_retry(db, user_id, staged_dir, monkeypatch):
    monkeypatch.setattr(file_staging, "_PURGE_BATCH", 1)
    stuck = await _stage_stuck(db, user_id, staged_dir, timedelta(hours=2))
    ok, _ = await _stage(db, user_id, staged_dir, timedelta(hours=-1))
    await purge_expired_staged_files()
    assert await _exists(db, stuck)
    assert not await _exists(db, ok)


@pytest.mark.asyncio
async def test_expired_file_is_not_found_by_the_upload_endpoint(db, user_id, staged_dir):
    from fastapi import HTTPException
    from api.v1.endpoints.file_upload import get_staged_file

    live, _ = await _stage(db, user_id, staged_dir, timedelta(hours=1))
    dead, _ = await _stage(db, user_id, staged_dir, timedelta(hours=-1))
    user = {"id": user_id}
    assert (await get_staged_file(live, db=db, current_user=user)).id == live
    with pytest.raises(HTTPException) as exc:
        await get_staged_file(dead, db=db, current_user=user)
    assert exc.value.status_code == 404


@pytest.mark.asyncio
async def test_expired_file_is_not_listed_or_fetched_by_mcp_tools(db, user_id, staged_dir):
    from mcp_server.tool_executor import ToolExecutionError, _handle_get_staged_file, _handle_list_staged_files

    live, _ = await _stage(db, user_id, staged_dir, timedelta(hours=1))
    dead, _ = await _stage(db, user_id, staged_dir, timedelta(hours=-1))
    listed = await _handle_list_staged_files({}, db, user_id)
    ids = {f["file_id"] for f in listed["files"]}
    assert str(live) in ids and str(dead) not in ids
    assert (await _handle_get_staged_file({"file_id": str(live)}, db, user_id))["file_id"] == str(live)
    with pytest.raises(ToolExecutionError):
        await _handle_get_staged_file({"file_id": str(dead)}, db, user_id)


@pytest.mark.asyncio
async def test_file_process_node_refuses_expired_or_unknown_file_id(db, user_id, staged_dir):
    from nodes.implementations.file_process_node import FileProcessNode

    dead, _ = await _stage(db, user_id, staged_dir, timedelta(hours=-1))
    run = {"tenant_id": "default-tenant"}
    for bad in (str(dead), str(uuid.uuid4())):
        with pytest.raises(ValueError, match="not found"):
            await FileProcessNode._staged_file_for_run(bad, None, run)
    live, _ = await _stage(db, user_id, staged_dir, timedelta(hours=1))
    assert (await FileProcessNode._staged_file_for_run(str(live), None, run)).id == live


@pytest.mark.asyncio
async def test_file_process_node_refuses_malformed_file_id():
    from nodes.implementations.file_process_node import FileProcessNode

    with pytest.raises(ValueError, match="not found"):
        await FileProcessNode._staged_file_for_run("not-a-uuid", None, {"tenant_id": "default-tenant"})
