"""Stage an uploaded file: one validation and storage path for every entry point.

POST /file-upload/upload and the MCP `upload_file` tool both stage files here,
so the type allow-list, size cap, magic-byte check, governance risk check
(Business+), audit (Enterprise) and optional workflow trigger apply to both.
"""

import asyncio
import logging
import os
import re
import uuid
from datetime import datetime, timedelta
from typing import Any, Dict, Optional

from core.config import get_settings
from core.tenant_context import get_current_tenant_id
from sqlalchemy import delete, select, text

from models.staged_file import StagedFile

logger = logging.getLogger(__name__)


STAGED_TTL = timedelta(hours=24)


class UploadRejected(Exception):
    """The upload is refused; `status` is the HTTP status the endpoint returns."""

    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status = status
        self.detail = detail


MAX_FILE_SIZE = 50 * 1024 * 1024  # 50 MB
ALLOWED_TYPES = {
    "application/pdf",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",  # xlsx
    "application/vnd.ms-excel",  # xls
    "text/csv",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",  # docx
    "text/plain",
    "image/png",
    "image/jpeg",
    "image/webp",
    "application/json",
}

# Magic byte signatures for content verification
MAGIC_BYTES = {
    "application/pdf": [b"%PDF"],
    "image/png": [b"\x89PNG"],
    "image/jpeg": [b"\xff\xd8\xff"],
    "image/tiff": [b"II*\x00", b"MM\x00*"],  # little- and big-endian
    "application/json": [b"{", b"["],  # JSON starts with { or [
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": [b"PK"],  # ZIP-based
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": [b"PK"],
    "application/vnd.ms-excel": [b"\xd0\xcf\x11\xe0"],  # OLE2
}

MAX_FILENAME_LENGTH = 255


def _sanitize_filename(filename: str) -> str:
    """Strip path components and dangerous characters from filename."""
    # Take only the basename (strip directory components)
    name = os.path.basename(filename)
    # Remove any null bytes or control characters
    name = re.sub(r'[\x00-\x1f]', '', name)
    # Limit length
    if len(name) > MAX_FILENAME_LENGTH:
        base, ext = os.path.splitext(name)
        name = base[:MAX_FILENAME_LENGTH - len(ext)] + ext
    return name or "unnamed"


def _validate_magic_bytes(content: bytes, declared_type: str) -> bool:
    """Verify file content matches declared MIME type via magic bytes."""
    if declared_type == "image/webp":  # RIFF <size> WEBP: the signature is split by the size field
        return content[:4] == b"RIFF" and content[8:12] == b"WEBP"
    signatures = MAGIC_BYTES.get(declared_type)
    if not signatures:
        return True  # No signature to check (e.g., text/csv, text/plain)
    return any(content[:len(sig)] == sig for sig in signatures)


def check_size(size: int) -> None:
    if size > MAX_FILE_SIZE:
        raise UploadRejected(413, f"File too large. Max size: {MAX_FILE_SIZE // (1024*1024)} MB")


async def stage_upload(
    db,
    user_id: str,
    filename: str,
    content_type: Optional[str],
    contents: bytes,
    workflow_id: Optional[str] = None,
    source: str = "web_upload",
) -> Dict[str, Any]:
    """Validate, store and record the file; optionally start a workflow with it."""
    safe_filename = _sanitize_filename(filename or "unnamed")
    if content_type not in ALLOWED_TYPES:
        logger.warning(f"File upload rejected: unsupported type {content_type} from user {user_id}")
        raise UploadRejected(400, f"Unsupported file type: {content_type}. Allowed: {', '.join(sorted(ALLOWED_TYPES))}")
    check_size(len(contents))
    if not _validate_magic_bytes(contents, content_type):
        logger.warning(
            f"File upload rejected: magic bytes mismatch for {safe_filename} "
            f"(declared={content_type}) from user {user_id}"
        )
        raise UploadRejected(400, "File content does not match declared type. The file may be corrupted or mislabeled.")

    logger.info(f"File upload accepted: {safe_filename} ({content_type}, {len(contents)} bytes) from user {user_id}")

    # Business+ governance: risk assessment on file uploads
    try:
        from aictrlnet_business.services.ai_governance import RiskAssessmentEngine
        risk_result = RiskAssessmentEngine(db).assess_file_risk({
            "filename": safe_filename,
            "content_type": content_type,
            "file_size": len(contents),
            "source": source,
        })
        if risk_result.get("risk_level") in ("very_high", "critical"):
            logger.warning(f"File upload blocked by governance: {risk_result}")
            raise UploadRejected(
                403,
                f"File upload blocked: risk level {risk_result.get('risk_level')} — "
                f"{risk_result.get('summary', 'policy violation')}",
            )
        logger.info(f"File governance: risk={risk_result.get('risk_level', 'n/a')}, score={risk_result.get('risk_score', 0):.2f}")
    except ImportError:
        pass  # Community edition — no governance

    # Enterprise audit logging
    try:
        from aictrlnet_enterprise.services.audit_service import AuditService
        await AuditService.audit_file_upload(
            db=db,
            user_id=str(user_id),
            tenant_id=get_current_tenant_id(),
            file_metadata={"filename": safe_filename, "content_type": content_type, "file_size": len(contents)},
        )
    except ImportError:
        pass  # Community/Business edition — no audit service

    file_id = uuid.uuid4()
    # Read at call time, not import time: PHI deployments point this at the
    # encrypted volume, and the startup guard has already refused to boot if
    # it still resolves under /tmp.
    upload_dir = get_settings().STAGED_FILES_DIR
    storage_path = os.path.join(upload_dir, str(file_id))

    def _write_upload():
        os.makedirs(upload_dir, exist_ok=True)
        with open(storage_path, "wb") as f:
            f.write(contents)

    await asyncio.to_thread(_write_upload)

    staged = StagedFile(
        id=file_id,
        user_id=str(user_id),
        filename=safe_filename,
        content_type=content_type or "application/octet-stream",
        file_size=len(contents),
        storage_path=storage_path,
        stage="uploaded",
        created_at=datetime.utcnow(),
        expires_at=datetime.utcnow() + STAGED_TTL,
    )
    db.add(staged)
    await db.commit()

    execution_id = None
    if workflow_id:
        try:
            from services.workflow_execution import WorkflowExecutionService
            execution = await WorkflowExecutionService(db).create_execution(
                workflow_id=workflow_id,
                input_data={
                    "file_id": str(file_id),
                    "filename": staged.filename,
                    "content_type": staged.content_type,
                    "storage_path": storage_path,
                },
                triggered_by="file_upload",
                trigger_metadata={"file_id": str(file_id), "user_id": str(user_id)},
                tenant_id=get_current_tenant_id(),
                user_id=str(user_id),
            )
            execution_id = str(execution.id)
            logger.info(f"File upload triggered workflow {workflow_id}, execution {execution_id}")
        except Exception as e:
            logger.error(f"Failed to trigger workflow from file upload: {e}")

    return {
        "file_id": file_id,
        "filename": staged.filename,
        "content_type": staged.content_type,
        "file_size": staged.file_size,
        "execution_id": execution_id,
    }


_PURGE_BATCH = 1000
_RETRY_GRACE = timedelta(hours=24)
_SWEEP_MARGIN = timedelta(hours=1)


def _remove_blob(storage_path: str) -> bool:
    """Delete one staged blob. False means it could not be removed (retry may help).

    A path outside STAGED_FILES_DIR is never touched (a bad row must not turn the
    purge into an arbitrary-file delete); a blob that is already gone is fine.
    """
    root = os.path.realpath(get_settings().STAGED_FILES_DIR)
    target = os.path.realpath(storage_path or "")
    if not target.startswith(root + os.sep):
        logger.error("Staged file path %r is outside %s; blob not deleted", storage_path, root)
        return True
    try:
        os.remove(target)
    except FileNotFoundError:
        logger.warning("Staged file blob %s already missing", target)
    except OSError as exc:
        logger.error("Staged file blob %s not deleted: %s", target, exc)
        return False
    return True


async def _purge_rows(db, condition, now: datetime) -> int:
    """Delete matching rows in batches. A row whose blob will not delete is kept
    for retry until 24 h past expiry, then dropped (it no longer serves content:
    every reader filters on expires_at)."""
    total = 0
    skipped: list = []
    while True:
        stmt = select(StagedFile.id, StagedFile.storage_path, StagedFile.expires_at).where(condition)
        if skipped:
            stmt = stmt.where(StagedFile.id.notin_(skipped))
        rows = (await db.execute(stmt.limit(_PURGE_BATCH))).all()
        if not rows:
            return total
        gone = []
        for file_id, storage_path, expires_at in rows:
            if await asyncio.to_thread(_remove_blob, storage_path):
                gone.append(file_id)
            elif now >= expires_at + _RETRY_GRACE:
                logger.error("Staged file blob at %s could not be deleted; dropping row %s anyway", storage_path, file_id)
                gone.append(file_id)
            else:
                skipped.append(file_id)
        if gone:
            await db.execute(delete(StagedFile).where(StagedFile.id.in_(gone)))
        total += len(gone)


async def purge_expired_staged_files(now: Optional[datetime] = None) -> int:
    """Delete staged files (any user) whose expires_at has passed, blob first. Returns rows deleted."""
    from core.database import get_session_maker

    cutoff = now or datetime.utcnow()
    async with get_session_maker()() as db:
        async with db.begin():
            await db.execute(text("SET LOCAL app.is_admin = 'true'"))
            count = await _purge_rows(db, StagedFile.expires_at < cutoff, cutoff)
    if count:
        logger.info("[files] purged %d expired staged files", count)
    return count


async def delete_staged_file(file_id: str) -> None:
    """Delete one staged file's blob and row now; absent is a no-op."""
    from core.database import get_session_maker

    async with get_session_maker()() as db:
        async with db.begin():
            await db.execute(text("SET LOCAL app.is_admin = 'true'"))
            await _purge_rows(db, StagedFile.id == uuid.UUID(str(file_id)), datetime.max)


def sweep_stale_staged_blobs(now: Optional[float] = None) -> int:
    """Delete this instance's staged blobs older than the staged TTL plus a margin.

    STAGED_FILES_DIR is local to each instance, so a purge on another instance
    deletes the row but cannot reach the blob here. This sweep runs on every
    instance and removes regular files directly in STAGED_FILES_DIR whose mtime
    is past STAGED_TTL + 1 h. Symlinks and directories are never followed or
    deleted. Returns the number of files removed."""
    import time

    root = os.path.realpath(get_settings().STAGED_FILES_DIR)
    if not os.path.isdir(root):
        return 0
    cutoff = (time.time() if now is None else now) - (STAGED_TTL + _SWEEP_MARGIN).total_seconds()
    removed = 0
    with os.scandir(root) as entries:
        for entry in entries:
            try:
                if entry.is_symlink() or not entry.is_file(follow_symlinks=False):
                    continue
                if entry.stat(follow_symlinks=False).st_mtime >= cutoff:
                    continue
                os.unlink(os.path.join(root, entry.name))
                removed += 1
            except FileNotFoundError:
                continue
            except OSError as exc:
                logger.error("Stale staged blob %s not deleted: %s", entry.name, exc)
    if removed:
        logger.info("[files] swept %d stale staged blobs from %s", removed, root)
    return removed
