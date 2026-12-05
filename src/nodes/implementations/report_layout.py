"""The branded report layout of ``docGeneration``: a structured report rendered as a PDF (reportlab) or
an HTML document, for any workflow that hands the step a dict with ``layout: "report"``.

The report::

    {"layout": "report",
     "brand":   {"name": str, "logo_data_uri": "data:image/png;base64,...", "accent_color": "#RRGGBB"},
     "title": str, "subtitle": str,
     "meta":    [[label, value], ...],                     # e.g. Website, Checked, Prepared for
     "result":  {"label": str, "tone": TONE, "text": str}, # the headline verdict, as a coloured panel
     "summary": [str, ...],                                # paragraphs under the result
     "sections": [{"heading": str, "intro": str,
                   "items": [{"title": str, "tone": TONE, "tag": str,
                              "fields": [[label, text], ...]}],
                   "table": {"headers": [str], "rows": [[str, ...]]},
                   "paragraphs": [str, ...],
                   "links": [[label, "https://..."], ...],      # shown as link text, never the raw URL
                   "callout": {"title": str, "text": str, "link": [label, "https://..."]}}],
     "footer_note": str,                                   # small print at the end (a disclaimer)
     "page_note": str}                                     # on every page's footer

TONE is ``good``, ``review``, ``action``, ``info`` or ``neutral``. An item field may carry a third element,
``"strong"``, to set its text in bold (the step the reader should take, say), or ``"code"``, to set it in a
fixed-width face (a record to copy). Every piece is optional; unknown keys
are ignored. All text is escaped (reportlab reads paragraph text as markup). The logo is only ever an
embedded PNG or JPEG of at most ``MAX_LOGO_BYTES``; nothing is fetched, and a logo that isn't a real
image is dropped rather than failing the document.
"""
import base64
import binascii
import html as html_mod
import io
import re
from typing import Any, Dict, List, Optional, Tuple

MAX_LOGO_BYTES = 256 * 1024
DEFAULT_ACCENT = "#4F46E5"
BOLD = "font-weight:bold"
FIELD_CSS = {"": "", "strong": BOLD,
             "code": "font-family:Menlo,Consolas,monospace;font-size:12px;background:#F3F4F6;padding:6px 8px;"
                     "white-space:pre-wrap"}
TONES = {
    "good": ("#047857", "#ECFDF5"),
    "review": ("#B45309", "#FFFBEB"),
    "action": ("#B91C1C", "#FEF2F2"),
    "info": ("#1D4ED8", "#EFF6FF"),
    "neutral": ("#374151", "#F3F4F6"),
}
_COLOR = re.compile(r"^#[0-9A-Fa-f]{6}$")
_DATA_URI = re.compile(r"^data:image/(png|jpeg|jpg);base64,([A-Za-z0-9+/=\s]+)$")
_MAGIC = {"png": b"\x89PNG\r\n\x1a\n", "jpeg": b"\xff\xd8\xff", "jpg": b"\xff\xd8\xff"}


def is_report(data: Any) -> bool:
    return isinstance(data, dict) and data.get("layout") == "report"


def decode_logo(value: Any) -> Optional[Tuple[str, bytes]]:
    """``(kind, bytes)`` for an embedded PNG or JPEG logo within the size cap, else None."""
    if not isinstance(value, str) or len(value) > MAX_LOGO_BYTES * 2:
        return None
    m = _DATA_URI.match(value.strip())
    if not m:
        return None
    try:
        raw = base64.b64decode(re.sub(r"\s", "", m.group(2)), validate=True)
    except (binascii.Error, ValueError):
        return None
    kind = m.group(1)
    if len(raw) > MAX_LOGO_BYTES or not raw.startswith(_MAGIC[kind]):
        return None
    return ("png" if kind == "png" else "jpeg"), raw


def accent(report: Dict[str, Any]) -> str:
    value = ((report.get("brand") or {}).get("accent_color") or "") if isinstance(report.get("brand"), dict) else ""
    return value if isinstance(value, str) and _COLOR.match(value) else DEFAULT_ACCENT


def _tone(value: Any) -> Tuple[str, str]:
    return TONES.get(value if isinstance(value, str) else "", TONES["neutral"])


def _s(value: Any) -> str:
    return "" if value is None else str(value)


def _pairs(value: Any) -> List[Tuple[str, str]]:
    out = []
    for p in value or []:
        if isinstance(p, (list, tuple)) and len(p) == 2 and _s(p[1]).strip():
            out.append((_s(p[0]), _s(p[1])))
    return out


def _fields(value: Any) -> List[Tuple[str, str, str]]:
    """(label, text, style) with style "strong", "code" or "" (plain)."""
    out = []
    for p in value or []:
        if isinstance(p, (list, tuple)) and len(p) in (2, 3) and _s(p[1]).strip():
            out.append((_s(p[0]), _s(p[1]), p[2] if len(p) == 3 and p[2] in ("strong", "code") else ""))
    return out


def _links(value: Any) -> List[Tuple[str, str]]:
    """Only https links with a label; the label is what the reader sees."""
    return [(k, v) for k, v in _pairs(value) if k.strip() and re.match(r"^https://[^\s<>\"']+$", v)]


def _texts(value: Any) -> List[str]:
    return [_s(v) for v in (value or []) if isinstance(v, (str, int, float)) and _s(v).strip()]


# ---------------------------------------------------------------------------------------------------- PDF


def render_report_pdf(title: str, report: Dict[str, Any]) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import (Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table,
                                    TableStyle)

    esc = lambda v: html_mod.escape(_s(v)).replace("\n", "<br/>")  # noqa: E731
    brand = report.get("brand") if isinstance(report.get("brand"), dict) else {}
    brand_name = _s(brand.get("name")).strip()
    color = colors.HexColor(accent(report))
    ink, muted, rule = colors.HexColor("#111827"), colors.HexColor("#6B7280"), colors.HexColor("#E5E7EB")

    base = dict(fontName="Helvetica", textColor=ink, alignment=TA_LEFT)
    st = {
        "title": ParagraphStyle("t", **{**base, "fontName": "Helvetica-Bold"}, fontSize=22, leading=27),
        "subtitle": ParagraphStyle("st", **{**base, "textColor": muted}, fontSize=11, leading=15),
        "h2": ParagraphStyle("h2", **{**base, "fontName": "Helvetica-Bold", "textColor": color}, fontSize=14,
                             leading=18, spaceBefore=6),
        "body": ParagraphStyle("b", **base, fontSize=9.5, leading=13),
        "small": ParagraphStyle("s", **{**base, "textColor": muted}, fontSize=8, leading=11),
        "label": ParagraphStyle("l", **{**base, "fontName": "Helvetica-Bold", "textColor": muted}, fontSize=8,
                                leading=11),
        "brand": ParagraphStyle("br", **{**base, "fontName": "Helvetica-Bold"}, fontSize=14, leading=17),
        "strong": ParagraphStyle("sg", **{**base, "fontName": "Helvetica-Bold"}, fontSize=9.5, leading=13),
        "code": ParagraphStyle("cd", **{**base, "fontName": "Courier"}, fontSize=8.5, leading=11.5,
                               backColor=colors.HexColor("#F3F4F6"), borderPadding=3),
        "item": ParagraphStyle("i", **{**base, "fontName": "Helvetica-Bold"}, fontSize=11, leading=14),
        "result": ParagraphStyle("r", **{**base, "fontName": "Helvetica-Bold"}, fontSize=18, leading=22),
        "cell": ParagraphStyle("c", **base, fontSize=9, leading=12),
        "head": ParagraphStyle("h", **{**base, "fontName": "Helvetica-Bold", "textColor": colors.white}, fontSize=9,
                               leading=12),
    }
    width = A4[0] - 36 * mm - 12  # the frame's inner width (SimpleDocTemplate pads each side by 6 pt)
    logo = decode_logo(brand.get("logo_data_uri"))
    page_note = _s(report.get("page_note"))

    def chrome(canvas, doc):
        canvas.saveState()
        canvas.setFillColor(color)
        canvas.rect(0, A4[1] - 6, A4[0], 6, stroke=0, fill=1)
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(muted)
        left = " · ".join(x for x in (brand_name, page_note) if x)
        canvas.drawString(18 * mm, 10 * mm, left[:150])
        canvas.drawRightString(A4[0] - 18 * mm, 10 * mm, f"Page {doc.page}")
        canvas.restoreState()

    story: List[Any] = []
    header_cells = []
    if logo:
        try:
            img = Image(io.BytesIO(logo[1]))
            scale = 14 * mm / float(img.imageHeight or 1)
            img.drawHeight, img.drawWidth = 14 * mm, min(float(img.imageWidth) * scale, 60 * mm)
            header_cells.append(img)
        except Exception:  # noqa: BLE001 - an unreadable image is dropped, never fails the document
            header_cells = []
    if brand_name:
        header_cells.append(Paragraph(f"<b>{esc(brand_name)}</b>", st["brand"]))
    if header_cells:
        widths = [18 * mm] * (len(header_cells) - 1) + [width - 18 * mm * (len(header_cells) - 1)]
        if logo and len(header_cells) == 2:
            widths = [header_cells[0].drawWidth + 4 * mm, width - header_cells[0].drawWidth - 4 * mm]
        t = Table([header_cells], colWidths=widths)
        t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
        story += [t, Spacer(1, 8 * mm)]

    story.append(Paragraph(esc(report.get("title") or title), st["title"]))
    if report.get("subtitle"):
        story += [Spacer(1, 2 * mm), Paragraph(esc(report["subtitle"]), st["subtitle"])]
    story.append(Spacer(1, 6 * mm))

    meta = _pairs(report.get("meta"))
    if meta:
        t = Table([[Paragraph(esc(k).upper(), st["label"]), Paragraph(esc(v), st["body"])] for k, v in meta],
                  colWidths=[32 * mm, width - 32 * mm])
        t.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), 0.5, rule), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                               ("LEFTPADDING", (0, 0), (-1, -1), 0), ("TOPPADDING", (0, 0), (-1, -1), 4),
                               ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
        story += [t, Spacer(1, 6 * mm)]

    result = report.get("result") if isinstance(report.get("result"), dict) else None
    if result and (result.get("label") or result.get("text")):
        fg, bg = _tone(result.get("tone"))
        cells = [Paragraph(f'<font color="{fg}">{esc(result.get("label"))}</font>', st["result"])]
        if result.get("text"):
            cells.append(Spacer(1, 2 * mm))
            cells.append(Paragraph(esc(result["text"]), st["body"]))
        t = Table([[cells]], colWidths=[width])
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(bg)),
                               ("LINEBEFORE", (0, 0), (0, -1), 4, colors.HexColor(fg)),
                               ("LEFTPADDING", (0, 0), (-1, -1), 12), ("RIGHTPADDING", (0, 0), (-1, -1), 12),
                               ("TOPPADDING", (0, 0), (-1, -1), 10), ("BOTTOMPADDING", (0, 0), (-1, -1), 10)]))
        story += [t, Spacer(1, 5 * mm)]
    for p in _texts(report.get("summary")):
        story += [Paragraph(esc(p), st["body"]), Spacer(1, 3 * mm)]

    for section in report.get("sections") or []:
        if not isinstance(section, dict):
            continue
        block: List[Any] = [Spacer(1, 4 * mm)]
        if section.get("heading"):
            block.append(Paragraph(esc(section["heading"]), st["h2"]))
            block.append(Table([[""]], colWidths=[width], rowHeights=[1],
                               style=[("LINEABOVE", (0, 0), (-1, -1), 1, color)]))
            block.append(Spacer(1, 3 * mm))
        if section.get("intro"):
            block += [Paragraph(esc(section["intro"]), st["body"]), Spacer(1, 3 * mm)]
        groups: List[List[Any]] = []  # each kept on one page; the heading stays with the first
        for item in section.get("items") or []:
            if not isinstance(item, dict) or not item.get("title"):
                continue
            fg, bg = _tone(item.get("tone"))
            title_line = esc(item["title"])
            if item.get("tag"):
                title_line = f'<font color="{fg}" size="8"><b>{esc(item["tag"]).upper()}</b></font>&nbsp;&nbsp;' + title_line
            inner: List[Any] = [Paragraph(title_line, st["item"])]
            for label, text, style in _fields(item.get("fields")):
                inner += [Spacer(1, 1.4 * mm), Paragraph(esc(label).upper(), st["label"]),
                          Paragraph(esc(text), st[style or "body"])]
            card = Table([[inner]], colWidths=[width])
            card.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.5, rule),
                                      ("LINEBEFORE", (0, 0), (0, -1), 3, colors.HexColor(fg)),
                                      ("LEFTPADDING", (0, 0), (-1, -1), 10), ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                                      ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
            groups.append([card, Spacer(1, 2.5 * mm)])
        table = section.get("table") if isinstance(section.get("table"), dict) else None
        if table and table.get("headers"):
            headers = [_s(h) for h in table["headers"]][:6]
            rows = [[Paragraph(esc(h), st["head"]) for h in headers]]
            for r in (table.get("rows") or [])[:200]:
                if isinstance(r, (list, tuple)):
                    rows.append([Paragraph(esc(c), st["cell"]) for c in list(r)[:len(headers)]]
                                + [""] * max(0, len(headers) - len(r)))
            t = Table(rows, colWidths=[width / len(headers)] * len(headers), repeatRows=1)
            t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), color),
                                   ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F9FAFB")]),
                                   ("LINEBELOW", (0, 0), (-1, -1), 0.5, rule), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                                   ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
            groups.append([t, Spacer(1, 3 * mm)])
        for p in _texts(section.get("paragraphs")):
            groups.append([Paragraph(esc(p), st["body"]), Spacer(1, 3 * mm)])
        for label, url in _links(section.get("links")):
            groups.append([Paragraph(f'<a href="{html_mod.escape(url, quote=True)}" color="{accent(report)}">'
                                     f'<u>{esc(label)}</u></a>', st["body"]), Spacer(1, 3 * mm)])
        callout = section.get("callout") if isinstance(section.get("callout"), dict) else None
        if callout and (callout.get("title") or callout.get("text")):
            inner = []
            if callout.get("title"):
                inner.append(Paragraph(f'<font color="white">{esc(callout["title"])}</font>', st["item"]))
            if callout.get("text"):
                inner += [Spacer(1, 2 * mm), Paragraph(f'<font color="white">{esc(callout["text"])}</font>', st["body"])]
            for label, url in _links([callout.get("link")]):
                inner += [Spacer(1, 3 * mm),
                          Paragraph(f'<a href="{html_mod.escape(url, quote=True)}" color="white"><u><b>{esc(label)}'
                                    f' &#8594;</b></u></a>', st["body"])]
            t = Table([[inner]], colWidths=[width])
            t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), color),
                                   ("LEFTPADDING", (0, 0), (-1, -1), 12), ("RIGHTPADDING", (0, 0), (-1, -1), 12),
                                   ("TOPPADDING", (0, 0), (-1, -1), 10), ("BOTTOMPADDING", (0, 0), (-1, -1), 11)]))
            groups.append([t, Spacer(1, 3 * mm)])

        groups = [block + groups[0]] + groups[1:] if groups else [block]
        story += [KeepTogether(g) for g in groups]

    if report.get("footer_note"):
        story += [Spacer(1, 8 * mm), Paragraph(esc(report["footer_note"]), st["small"])]

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, title=_s(report.get("title") or title),
                            author=brand_name or "", leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=16 * mm, bottomMargin=18 * mm)
    doc.build(story, onFirstPage=chrome, onLaterPages=chrome)
    return buffer.getvalue()


# --------------------------------------------------------------------------------------------------- HTML


def render_report_html(title: str, report: Dict[str, Any]) -> str:
    """The same report as one self-contained HTML document (inline styles; the logo inline as data)."""
    e = lambda v: html_mod.escape(_s(v)).replace("\n", "<br>")  # noqa: E731
    color = accent(report)
    brand = report.get("brand") if isinstance(report.get("brand"), dict) else {}
    logo = decode_logo(brand.get("logo_data_uri"))
    parts = [f'<div style="height:6px;background:{color}"></div>',
             '<div style="max-width:760px;margin:0 auto;padding:28px 24px;font-family:Helvetica,Arial,sans-serif;'
             'color:#111827;line-height:1.5">']
    head = []
    if logo:
        src = f"data:image/{logo[0]};base64,{base64.b64encode(logo[1]).decode()}"
        head.append(f'<img src="{src}" alt="" style="height:48px;vertical-align:middle;margin-right:12px">')
    if brand.get("name"):
        head.append(f'<strong style="vertical-align:middle">{e(brand["name"])}</strong>')
    if head:
        parts.append(f'<div style="margin-bottom:24px">{"".join(head)}</div>')
    parts.append(f'<h1 style="margin:0 0 4px;font-size:28px">{e(report.get("title") or title)}</h1>')
    if report.get("subtitle"):
        parts.append(f'<p style="margin:0 0 20px;color:#6B7280">{e(report["subtitle"])}</p>')
    meta = _pairs(report.get("meta"))
    if meta:
        rows = "".join(f'<tr><td style="padding:4px 12px 4px 0;color:#6B7280;font-size:12px;font-weight:bold">'
                       f'{e(k).upper()}</td><td style="padding:4px 0">{e(v)}</td></tr>' for k, v in meta)
        parts.append(f'<table style="border-collapse:collapse;margin-bottom:20px">{rows}</table>')
    result = report.get("result") if isinstance(report.get("result"), dict) else None
    if result and (result.get("label") or result.get("text")):
        fg, bg = _tone(result.get("tone"))
        parts.append(f'<div style="background:{bg};border-left:4px solid {fg};padding:14px 16px;margin-bottom:16px">'
                     f'<div style="color:{fg};font-size:22px;font-weight:bold">{e(result.get("label"))}</div>'
                     f'<div>{e(result.get("text"))}</div></div>')
    parts += [f"<p>{e(p)}</p>" for p in _texts(report.get("summary"))]
    for section in report.get("sections") or []:
        if not isinstance(section, dict):
            continue
        if section.get("heading"):
            parts.append(f'<h2 style="color:{color};border-bottom:1px solid {color};padding-bottom:4px;'
                         f'margin-top:28px;font-size:18px">{e(section["heading"])}</h2>')
        if section.get("intro"):
            parts.append(f"<p>{e(section['intro'])}</p>")
        for item in section.get("items") or []:
            if not isinstance(item, dict) or not item.get("title"):
                continue
            fg, _ = _tone(item.get("tone"))
            tag = (f'<span style="color:{fg};font-size:11px;font-weight:bold;margin-right:8px">'
                   f'{e(item["tag"]).upper()}</span>') if item.get("tag") else ""
            fields = "".join(f'<div style="margin-top:8px"><div style="color:#6B7280;font-size:11px;font-weight:bold">'
                             f'{e(k).upper()}</div><div style="{FIELD_CSS[style]}">{e(v)}</div></div>'
                             for k, v, style in _fields(item.get("fields")))
            parts.append(f'<div style="border:1px solid #E5E7EB;border-left:3px solid {fg};padding:12px 14px;'
                         f'margin:10px 0"><div style="font-weight:bold">{tag}{e(item["title"])}</div>{fields}</div>')
        table = section.get("table") if isinstance(section.get("table"), dict) else None
        if table and table.get("headers"):
            headers = [_s(h) for h in table["headers"]][:6]
            th = "".join(f'<th style="background:{color};color:#fff;text-align:left;padding:6px 8px">{e(h)}</th>'
                         for h in headers)
            trs = "".join("<tr>" + "".join(f'<td style="border-bottom:1px solid #E5E7EB;padding:6px 8px">{e(c)}</td>'
                                           for c in list(r)[:len(headers)]) + "</tr>"
                          for r in (table.get("rows") or [])[:200] if isinstance(r, (list, tuple)))
            parts.append(f'<table style="border-collapse:collapse;width:100%;margin:10px 0"><tr>{th}</tr>{trs}</table>')
        parts += [f"<p>{e(p)}</p>" for p in _texts(section.get("paragraphs"))]
        parts += [f'<p><a href="{html_mod.escape(u, quote=True)}" style="color:{color}">{e(k)}</a></p>'
                  for k, u in _links(section.get("links"))]
        callout = section.get("callout") if isinstance(section.get("callout"), dict) else None
        if callout and (callout.get("title") or callout.get("text")):
            parts.append(f'<div style="background:{color};color:#fff;padding:14px 16px;margin:12px 0">'
                         f'<div style="font-weight:bold">{e(callout.get("title"))}</div>'
                         f'<div style="margin-top:6px">{e(callout.get("text"))}</div>'
                         + "".join(f'<a href="{html_mod.escape(u, quote=True)}" style="display:inline-block;margin-top:10px;'
                                   f'background:#fff;color:{color};font-weight:bold;text-decoration:none;padding:8px 16px;'
                                   f'border-radius:6px">{e(k)}</a>' for k, u in _links([callout.get("link")]))
                         + '</div>')
    if report.get("footer_note"):
        parts.append(f'<p style="margin-top:32px;color:#6B7280;font-size:12px">{e(report["footer_note"])}</p>')
    parts.append("</div>")
    return (f'<!DOCTYPE html><html><head><meta charset="utf-8"><title>{e(report.get("title") or title)}</title>'
            f'</head><body style="margin:0">{"".join(parts)}</body></html>')
