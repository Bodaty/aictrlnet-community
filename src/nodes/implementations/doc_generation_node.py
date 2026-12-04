"""Document generation node — creates PDF, Excel, or HTML from workflow data.

Output: StagedFile reference that can be downloaded or sent via channels.
"""

import asyncio
import io
import html as html_mod
import logging
import os
import uuid
from datetime import datetime, timedelta
from typing import Any, Dict, List

from ..base_node import BaseNode
from ..models import NodeConfig, NodeExecutionResult, NodeStatus
from .report_layout import is_report, render_report_html, render_report_pdf
from core.staged_files import staged_path
from events.event_bus import event_bus
from core.error_refs import log_failure

logger = logging.getLogger(__name__)


class DocGenerationNode(BaseNode):
    """Node for generating documents from workflow data.

    Generates PDF (reportlab), Excel (openpyxl), or HTML documents from
    structured data produced by upstream nodes.

    Output includes a staged file reference that can be used for
    download or sent via messaging channels.
    """

    async def execute(self, input_data: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
        """Execute document generation."""
        start_time = datetime.utcnow()

        try:
            output_format = self.config.parameters.get("format", "pdf").lower()
            title = self.config.parameters.get("title", "Generated Document")
            filename = self.config.parameters.get("filename") or f"{title.replace(' ', '_')}.{output_format}"

            # Get data to render — from input or config
            data_from = self.config.parameters.get("data_from")
            if data_from:
                # Render only this part of the run's data (a dotted path), never the whole context
                data = input_data
                for part in str(data_from).split("."):
                    data = data.get(part) if isinstance(data, dict) else None
                if data is None:
                    raise ValueError(f"docGeneration: nothing at data_from {data_from!r}")
            else:
                data = input_data.get("extracted", input_data.get("data", input_data))
            template = self.config.parameters.get("template")

            if output_format == "pdf":
                file_bytes, content_type = self._generate_pdf(title, data, template)
            elif output_format in ("xlsx", "excel"):
                file_bytes, content_type = self._generate_excel(title, data)
                filename = filename.replace(".pdf", ".xlsx") if filename.endswith(".pdf") else filename
            elif output_format == "html":
                file_bytes, content_type = self._generate_html(title, data, template)
                filename = filename.replace(".pdf", ".html") if filename.endswith(".pdf") else filename
            else:
                raise ValueError(f"Unsupported output format: {output_format}")

            # Stage the generated file
            file_id = uuid.uuid4()
            # Read at call time so PHI deployments stage onto the encrypted
            # volume; the startup guard enforces that it is not under /tmp.
            # A run with a tenant stages into that tenant's folder, so a later
            # step can hand the file on by its id (core.staged_files).
            storage_path = staged_path((context or {}).get("tenant_id"), str(file_id))
            staged_dir = os.path.dirname(storage_path)

            def _write_staged():
                os.makedirs(staged_dir, exist_ok=True)
                with open(storage_path, "wb") as f:
                    f.write(file_bytes)

            await asyncio.to_thread(_write_staged)

            duration_ms = (datetime.utcnow() - start_time).total_seconds() * 1000

            await event_bus.publish(
                "node.executed",
                {
                    "node_id": self.config.id,
                    "node_type": "docGeneration",
                    "format": output_format,
                    "file_size": len(file_bytes),
                    "duration_ms": duration_ms,
                },
            )

            return {
                "file_id": str(file_id),
                "filename": filename,
                "content_type": content_type,
                "file_size": len(file_bytes),
                "storage_path": storage_path,
                "format": output_format,
            }

        except Exception as e:
            log_failure(logger, f"DocGenerationNode {self.config.id}", e)
            raise

    def _generate_pdf(self, title: str, data: Any, template: Any = None) -> tuple:
        """Generate PDF using reportlab. A dict with ``layout: "report"`` gets the branded report layout
        (``report_layout``); anything else renders as before."""
        if is_report(data):
            return render_report_pdf(title, data), "application/pdf"
        try:
            from reportlab.lib.pagesizes import A4
            from reportlab.lib.styles import getSampleStyleSheet
            from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
            from reportlab.lib import colors
        except ImportError:
            raise ImportError("reportlab is required for PDF generation. Install with: pip install reportlab")

        buffer = io.BytesIO()
        doc = SimpleDocTemplate(buffer, pagesize=A4, title=title)
        styles = getSampleStyleSheet()
        elements = []

        # Title (escaped: reportlab reads Paragraph text as markup, so a bare "&" or "<" breaks it)
        elements.append(Paragraph(html_mod.escape(str(title)), styles["Title"]))
        elements.append(Spacer(1, 12))

        # Render data
        if isinstance(data, dict):
            if "rows" in data and "headers" in data:
                # Tabular data
                elements.extend(self._pdf_table(data["headers"], data["rows"], styles))
            elif "sheets" in data:
                # Multi-sheet Excel data
                for sheet_name, sheet_data in data["sheets"].items():
                    elements.append(Paragraph(sheet_name, styles["Heading2"]))
                    elements.append(Spacer(1, 6))
                    if "headers" in sheet_data and "rows" in sheet_data:
                        elements.extend(self._pdf_table(sheet_data["headers"], sheet_data["rows"], styles))
                    elements.append(Spacer(1, 12))
            elif "full_text" in data:
                # Plain text: each line escaped; a line in capitals is a section heading
                for line in str(data["full_text"]).split("\n"):
                    if line.strip():
                        heading = line.strip().isupper() and len(line.strip()) < 120
                        elements.append(Paragraph(html_mod.escape(line), styles["Heading3" if heading else "Normal"]))
                        elements.append(Spacer(1, 4))
            else:
                # Generic dict
                for key, value in data.items():
                    elements.append(Paragraph(f"<b>{key}:</b> {value}", styles["Normal"]))
                    elements.append(Spacer(1, 4))
        elif isinstance(data, list):
            for item in data:
                elements.append(Paragraph(str(item), styles["Normal"]))
                elements.append(Spacer(1, 4))
        else:
            elements.append(Paragraph(str(data), styles["Normal"]))

        # Timestamp footer
        elements.append(Spacer(1, 24))
        elements.append(Paragraph(
            f"Generated: {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S UTC')}",
            styles["Normal"],
        ))

        doc.build(elements)
        return buffer.getvalue(), "application/pdf"

    def _pdf_table(self, headers: List[str], rows: List[Any], styles) -> list:
        """Build a reportlab table from headers and rows."""
        from reportlab.platypus import Table, TableStyle, Spacer
        from reportlab.lib import colors

        table_data = [headers]
        for row in rows[:500]:  # Limit rows for PDF
            if isinstance(row, dict):
                table_data.append([str(row.get(h, "")) for h in headers])
            elif isinstance(row, (list, tuple)):
                table_data.append([str(c) for c in row])
            else:
                table_data.append([str(row)])

        # Truncate wide tables
        max_cols = min(len(headers), 10)
        table_data = [r[:max_cols] for r in table_data]

        t = Table(table_data)
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.grey),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.black),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ]))

        return [t, Spacer(1, 12)]

    def _generate_excel(self, title: str, data: Any) -> tuple:
        """Generate Excel using openpyxl."""
        try:
            import openpyxl
        except ImportError:
            raise ImportError("openpyxl is required for Excel generation. Install with: pip install openpyxl")

        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = title[:31]  # Excel sheet name limit

        if isinstance(data, dict):
            if "rows" in data and "headers" in data:
                self._excel_write_table(ws, data["headers"], data["rows"])
            elif "sheets" in data:
                # Multi-sheet
                first = True
                for sheet_name, sheet_data in data["sheets"].items():
                    if first:
                        ws.title = sheet_name[:31]
                        first = False
                    else:
                        ws = wb.create_sheet(title=sheet_name[:31])
                    if "headers" in sheet_data and "rows" in sheet_data:
                        self._excel_write_table(ws, sheet_data["headers"], sheet_data["rows"])
            else:
                # Key-value pairs
                ws.append(["Key", "Value"])
                for key, value in data.items():
                    ws.append([str(key), str(value)])
        elif isinstance(data, list):
            if data and isinstance(data[0], dict):
                headers = list(data[0].keys())
                ws.append(headers)
                for row in data:
                    ws.append([str(row.get(h, "")) for h in headers])
            else:
                for item in data:
                    ws.append([str(item)])

        buffer = io.BytesIO()
        wb.save(buffer)
        return buffer.getvalue(), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"

    def _excel_write_table(self, ws, headers: List[str], rows: List[Any]):
        """Write tabular data to an Excel worksheet."""
        ws.append(headers)
        for row in rows:
            if isinstance(row, dict):
                ws.append([str(row.get(h, "")) for h in headers])
            elif isinstance(row, (list, tuple)):
                ws.append([str(c) for c in row])
            else:
                ws.append([str(row)])

    def _generate_html(self, title: str, data: Any, template: Any = None) -> tuple:
        """Generate HTML document."""
        if is_report(data):
            return render_report_html(title, data).encode("utf-8"), "text/html"
        return render_html_document(title, data, template), "text/html"

    def _data_to_html(self, data: Any) -> str:
        """Convert data structure to HTML."""
        return data_to_html(data)

    def _table_to_html(self, headers: List[str], rows: List[Any]) -> str:
        """Render tabular data as HTML table."""
        return table_to_html(headers, rows)

    def validate_config(self) -> bool:
        """Validate node configuration."""
        fmt = self.config.parameters.get("format", "pdf").lower()
        if fmt not in ("pdf", "xlsx", "excel", "html"):
            raise ValueError(f"Unsupported format: {fmt}. Must be pdf, xlsx, or html")
        return True


# ---------------------------------------------------------------------------
# Module-level HTML generation. The node delegates here; the Business canvas
# export and canvas→email rendering reuse these instead of growing a second
# document generator. Values are HTML-escaped: this output is rendered by the
# browser service and mailed, and canvas data is agent/user content.
# ---------------------------------------------------------------------------

def _esc(value: Any) -> str:
    return html_mod.escape("" if value is None else str(value), quote=False)


def table_to_html(headers: List[str], rows: List[Any]) -> str:
    """Render tabular data as an HTML table (rows capped at 1000)."""
    header_html = "".join(f"<th>{_esc(h)}</th>" for h in headers)
    row_html = ""
    for row in rows[:1000]:
        if isinstance(row, dict):
            cells = "".join(f"<td>{_esc(row.get(h, ''))}</td>" for h in headers)
        elif isinstance(row, (list, tuple)):
            cells = "".join(f"<td>{_esc(c)}</td>" for c in row)
        else:
            cells = f"<td>{_esc(row)}</td>"
        row_html += f"<tr>{cells}</tr>"
    return f"<table><thead><tr>{header_html}</tr></thead><tbody>{row_html}</tbody></table>"


def data_to_html(data: Any) -> str:
    """Convert a data structure to HTML fragments."""
    if isinstance(data, dict):
        if "rows" in data and "headers" in data:
            return table_to_html(data["headers"], data["rows"])
        elif "sheets" in data:
            parts = []
            for name, sheet in data["sheets"].items():
                parts.append(f"<h2>{_esc(name)}</h2>")
                if "headers" in sheet and "rows" in sheet:
                    parts.append(table_to_html(sheet["headers"], sheet["rows"]))
            return "\n".join(parts)
        elif "full_text" in data:
            return f"<pre>{_esc(data['full_text'])}</pre>"
        else:
            rows = "".join(f"<tr><td><b>{_esc(k)}</b></td><td>{_esc(v)}</td></tr>" for k, v in data.items())
            return f"<table>{rows}</table>"
    elif isinstance(data, list):
        return "<ul>" + "".join(f"<li>{_esc(item)}</li>" for item in data) + "</ul>"
    return f"<p>{_esc(data)}</p>"


def render_html_document(title: str, data: Any, template: Any = None) -> bytes:
    """Full HTML document as UTF-8 bytes. A str template is .format()ed with
    title/data/timestamp; otherwise the standard styled document is built."""
    if template and isinstance(template, str):
        try:
            html = template.format(title=title, data=data, timestamp=datetime.utcnow().isoformat())
        except (KeyError, IndexError):
            html = template
    else:
        html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>{_esc(title)}</title>
<style>
body {{ font-family: sans-serif; margin: 2em; }}
table {{ border-collapse: collapse; width: 100%; }}
th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
th {{ background: #4a90d9; color: white; }}
tr:nth-child(even) {{ background: #f2f2f2; }}
.footer {{ margin-top: 2em; color: #888; font-size: 0.9em; }}
</style></head><body>
<h1>{_esc(title)}</h1>
{data_to_html(data)}
<p class="footer">Generated: {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S UTC')}</p>
</body></html>"""
    return html.encode("utf-8")
