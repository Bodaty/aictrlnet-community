"""File processing node — reads StagedFile, extracts structured data.

Supports PDF (pdfplumber), Excel (openpyxl), and CSV (stdlib).
Output: structured dict to next node in the workflow.
"""

import asyncio
import csv
import io
import logging
import os
from datetime import datetime
from typing import Any, Dict

from ..base_node import BaseNode
from ..models import NodeConfig, NodeExecutionResult, NodeStatus
from core.config import get_settings
from events.event_bus import event_bus
from core.error_refs import log_failure

logger = logging.getLogger(__name__)


class FileProcessNode(BaseNode):
    """Node for extracting structured data from uploaded files.

    Reads a StagedFile by file_id, detects format, and extracts content
    into a structured dict that downstream nodes can consume.

    Supported formats:
    - PDF  → page-by-page text extraction via pdfplumber
    - XLSX → sheet-by-sheet rows via openpyxl
    - CSV  → list of row dicts via csv.DictReader
    - TXT  → raw text content
    """

    async def execute(self, input_data: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
        """Execute file processing."""
        start_time = datetime.utcnow()

        try:
            # Get file reference — from node config or input data
            file_id = self.config.parameters.get("file_id") or input_data.get("file_id")
            file_path = self.config.parameters.get("file_path") or input_data.get("file_path")
            content_type = self.config.parameters.get("content_type") or input_data.get("content_type", "")

            if not file_path and not file_id:
                raise ValueError("Either file_id or file_path is required")

            # Every tenant's uploads share the staged-files directory, so a file is read only
            # through its StagedFile row: live, owned by a user of this run's tenant, and from the
            # row's own storage_path. A path from the input (file_path, storage_path) only names
            # which row; it is never read directly.
            staged = await self._staged_file_for_run(file_id, file_path, context)
            file_id = str(staged.id)
            file_path = staged.storage_path
            name = staged.filename or file_path  # stored files are named by id; the upload's name has the extension
            if not content_type and staged.content_type not in (None, "", "application/octet-stream"):
                content_type = staged.content_type

            # Path-traversal containment: file_path/storage_path are user-editable
            # (workflow input_data), so confine reads to the staged-files base dir.
            # Without this, a node could read /etc/passwd, /app/.env, or another
            # tenant's staged file.
            # The base dir MUST be the same setting the upload paths write to
            # (settings.STAGED_FILES_DIR), which is where staged uploads actually
            # land. Deriving it from DATA_PATH here would reject legitimate staged
            # reads whenever DATA_PATH != the staged-files parent.
            # Containment check and read happen together in the worker thread so
            # the path cannot change between them, and so neither the realpath
            # syscalls nor the read block the event loop.
            def _validate_and_read():
                base_dir = os.path.realpath(get_settings().STAGED_FILES_DIR)
                resolved = os.path.realpath(file_path)
                if os.path.commonpath([resolved, base_dir]) != base_dir:
                    raise ValueError("file_path is outside the allowed staged-files directory")
                with open(resolved, "rb") as f:
                    return f.read()

            raw_bytes = await asyncio.to_thread(_validate_and_read)

            # Detect content type from extension if not provided
            if not content_type:
                content_type = self._detect_content_type(name)

            # Route to format-specific processor
            if content_type.startswith("image/"):
                # F-3: an image has no text layer. Before this, .png/.jpg fell
                # through to _process_text and decode(errors="replace") garbage
                # was reported as the document's text.
                raise ValueError(
                    f"{name} is an image ({content_type}) with no text "
                    f"layer. This document needs OCR before it can be processed; "
                    f"refusing to report decoded bytes as text."
                )
            if "pdf" in content_type:
                extracted = self._process_pdf(raw_bytes)
            elif "spreadsheet" in content_type or "excel" in content_type or name.endswith((".xlsx", ".xls")):
                extracted = self._process_excel(raw_bytes)
            elif "csv" in content_type or name.endswith(".csv"):
                extracted = self._process_csv(raw_bytes)
            else:
                # Fallback: treat as plain text
                extracted = self._process_text(raw_bytes)

            duration_ms = (datetime.utcnow() - start_time).total_seconds() * 1000

            await event_bus.publish(
                "node.executed",
                {
                    "node_id": self.config.id,
                    "node_type": "fileProcess",
                    "content_type": content_type,
                    "duration_ms": duration_ms,
                },
            )

            return {
                "file_id": file_id,
                "content_type": content_type,
                "extracted": extracted,
                "row_count": extracted.get("row_count", 0),
                "page_count": extracted.get("page_count", 0),
            }

        except Exception as e:
            log_failure(logger, f"FileProcessNode {self.config.id}", e)
            raise

    @staticmethod
    async def _staged_file_for_run(file_id, file_path, context: Dict[str, Any]):
        """The live StagedFile a step may read: by id, or by the path an input names, owned by
        a user of the run's tenant. Anything else (another tenant's, expired, unknown) is
        "not found", so the step never confirms another tenant's file exists."""
        import uuid as _uuid

        from sqlalchemy import or_, select

        from core.database import bind_session_tenant, get_session_maker
        from core.tenant_context import get_current_tenant_id
        from models.staged_file import StagedFile
        from models.user import User
        from services.run_as import _same_tenant

        tenant = (context or {}).get("tenant_id") or get_current_tenant_id()
        reference = file_id or file_path
        query = select(StagedFile, User.tenant_id).join(User, User.id == StagedFile.user_id).where(
            StagedFile.expires_at > datetime.utcnow())
        if file_id:
            try:
                query = query.where(StagedFile.id == _uuid.UUID(str(file_id)))
            except ValueError:
                raise ValueError(f"Staged file {reference} not found")
        else:
            resolved = await asyncio.to_thread(os.path.realpath, str(file_path))
            base_dir = await asyncio.to_thread(os.path.realpath, get_settings().STAGED_FILES_DIR)
            if os.path.commonpath([resolved, base_dir]) != base_dir:
                # Outside every tenant's uploads: refused before any lookup, naming no one's file.
                raise ValueError("file_path is outside the allowed staged-files directory")
            query = query.where(or_(StagedFile.storage_path == str(file_path),
                                    StagedFile.storage_path == resolved))
        async with get_session_maker()() as db:
            bind_session_tenant(db, tenant)
            row = (await db.execute(query)).first()
        if row is None or not _same_tenant(row[1], tenant):
            raise ValueError(f"Staged file {reference} not found or expired")
        return row[0]

    def _process_pdf(self, raw_bytes: bytes) -> Dict[str, Any]:
        """Extract text from PDF using pdfplumber."""
        try:
            import pdfplumber
        except ImportError:
            raise ImportError("pdfplumber is required for PDF processing. Install with: pip install pdfplumber")

        pages = []
        with pdfplumber.open(io.BytesIO(raw_bytes)) as pdf:
            for i, page in enumerate(pdf.pages):
                text = page.extract_text() or ""
                tables = page.extract_tables() or []
                pages.append({
                    "page_number": i + 1,
                    "text": text,
                    "tables": tables,
                    "width": float(page.width),
                    "height": float(page.height),
                })

        # Combine all text for convenience
        full_text = "\n\n".join(p["text"] for p in pages if p["text"])

        # F-3 (HIPAA R-09, "silent extraction error written to the chart"): a
        # scanned fax or lab report arrives as an image-only PDF, extract_text()
        # returns None on every page, and this used to complete successfully
        # with full_text="" — the model was then prompted on nothing. There is
        # no OCR path in the platform today, so the only correct answer is to
        # fail loudly. Whitespace-only counts as no text layer.
        if not pages:
            raise ValueError("PDF has no pages; nothing to extract.")
        if not full_text.strip():
            raise ValueError(
                f"PDF has {len(pages)} page(s) but no text layer (scanned or "
                f"image-only). This document needs OCR before it can be "
                f"processed; refusing to report empty text as a successful extraction."
            )

        return {
            "type": "pdf",
            "page_count": len(pages),
            "pages": pages,
            "full_text": full_text,
            "total_tables": sum(len(p["tables"]) for p in pages),
        }

    def _process_excel(self, raw_bytes: bytes) -> Dict[str, Any]:
        """Extract data from Excel using openpyxl."""
        try:
            import openpyxl
        except ImportError:
            raise ImportError("openpyxl is required for Excel processing. Install with: pip install openpyxl")

        wb = openpyxl.load_workbook(io.BytesIO(raw_bytes), read_only=True, data_only=True)
        sheets = {}
        total_rows = 0

        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            rows = []
            headers = []

            for i, row in enumerate(ws.iter_rows(values_only=True)):
                row_data = [str(cell) if cell is not None else "" for cell in row]
                if i == 0:
                    headers = row_data
                else:
                    if headers:
                        rows.append(dict(zip(headers, row_data)))
                    else:
                        rows.append(row_data)

            sheets[sheet_name] = {
                "headers": headers,
                "rows": rows,
                "row_count": len(rows),
            }
            total_rows += len(rows)

        wb.close()

        return {
            "type": "excel",
            "sheet_count": len(sheets),
            "sheets": sheets,
            "row_count": total_rows,
        }

    def _process_csv(self, raw_bytes: bytes) -> Dict[str, Any]:
        """Extract data from CSV using stdlib."""
        text = raw_bytes.decode("utf-8-sig")  # Handle BOM
        reader = csv.DictReader(io.StringIO(text))
        rows = list(reader)

        return {
            "type": "csv",
            "headers": reader.fieldnames or [],
            "rows": rows,
            "row_count": len(rows),
        }

    def _process_text(self, raw_bytes: bytes) -> Dict[str, Any]:
        """Process plain text file."""
        text = raw_bytes.decode("utf-8", errors="replace")
        lines = text.splitlines()

        return {
            "type": "text",
            "text": text,
            "line_count": len(lines),
            "char_count": len(text),
        }

    def _detect_content_type(self, file_path: str) -> str:
        """Detect content type from file extension."""
        ext = file_path.rsplit(".", 1)[-1].lower() if "." in file_path else ""
        mapping = {
            "pdf": "application/pdf",
            "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            "xls": "application/vnd.ms-excel",
            "csv": "text/csv",
            "txt": "text/plain",
            "json": "application/json",
            # F-3: images are routed to a loud failure, not to the text fallback.
            "png": "image/png",
            "jpg": "image/jpeg",
            "jpeg": "image/jpeg",
            "gif": "image/gif",
            "bmp": "image/bmp",
            "tif": "image/tiff",
            "tiff": "image/tiff",
            "webp": "image/webp",
        }
        return mapping.get(ext, "application/octet-stream")

    def validate_config(self) -> bool:
        """Validate node configuration."""
        # file_id or file_path can come from input_data at runtime
        return True
