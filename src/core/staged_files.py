"""Files a workflow run generates for another step, kept per tenant and handed on by reference.

A ``doc_generation`` step writes its file under ``STAGED_FILES_DIR/<tenant>/<file_id>`` and outputs only
the ``file_id``. A later step names the file by that id (an email adapter's ``attachments[].file_id``),
and the adapter reads it from the calling run's own tenant folder. So a file's bytes never travel
through a run's output, and one tenant's run can't reach another tenant's file: the tenant comes from
the run, never from the reference.
"""
import os
import re
from typing import Optional

from core.config import get_settings

MAX_ATTACHMENT_BYTES = 10 * 1024 * 1024
_TENANT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_FILE_ID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")


class StagedFileRefused(ValueError):
    """A staged-file reference that can't be honoured (unknown, another tenant's, too large)."""


def _root() -> str:
    return os.path.realpath(get_settings().STAGED_FILES_DIR)


def tenant_folder(tenant_id: str) -> str:
    """The folder holding ``tenant_id``'s generated files."""
    if not isinstance(tenant_id, str) or not _TENANT.match(tenant_id) or tenant_id in (".", ".."):
        raise StagedFileRefused("no usable tenant for a staged file")
    return os.path.join(_root(), tenant_id)


def staged_path(tenant_id: Optional[str], file_id: str) -> str:
    """Where a new file is written: the tenant's folder when the run has a tenant, else the shared
    folder (the old layout, which no reference by id can reach)."""
    if tenant_id:
        return os.path.join(tenant_folder(tenant_id), file_id)
    return os.path.join(_root(), file_id)


def read_staged_file(tenant_id: Optional[str], file_id: str, max_bytes: int = MAX_ATTACHMENT_BYTES) -> bytes:
    """The bytes of ``file_id`` from ``tenant_id``'s folder, or ``StagedFileRefused``."""
    if not tenant_id:
        raise StagedFileRefused("a staged file can be read only by a run with a tenant")
    if not isinstance(file_id, str) or not _FILE_ID.match(file_id):
        raise StagedFileRefused("not a staged file id")
    folder = tenant_folder(tenant_id)
    path = os.path.realpath(os.path.join(folder, file_id))
    if os.path.dirname(path) != folder or not os.path.isfile(path):
        raise StagedFileRefused("no such staged file for this tenant")
    if os.path.getsize(path) > max_bytes:
        raise StagedFileRefused(f"staged file is larger than {max_bytes} bytes")
    with open(path, "rb") as f:
        return f.read()
