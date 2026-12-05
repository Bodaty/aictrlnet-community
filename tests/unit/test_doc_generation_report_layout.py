"""doc_generation's branded report layout (``layout: "report"``): rendered to PDF and HTML from a structured
report, all text escaped, the logo only ever an embedded PNG/JPEG within the size cap (nothing fetched),
links only https and shown as their label; data without the layout renders as before."""
import base64
import struct
import zlib

import pytest

from nodes.implementations import report_layout as rl
from nodes.implementations.doc_generation_node import DocGenerationNode
from nodes.models import NodeConfig


def _png(w=4, h=4):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    raw = b"".join(b"\x00" + b"\xff\x00\x00" * w for _ in range(h))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


LOGO = "data:image/png;base64," + base64.b64encode(_png()).decode()
REPORT = {
    "layout": "report",
    "brand": {"name": "Barnes & Noble <b>", "logo_data_uri": LOGO, "accent_color": "#123456"},
    "title": "Check & <script>", "subtitle": "Is your website protected?",
    "meta": [["Website", "example.com"], ["Empty", ""]],
    "result": {"label": "READY", "tone": "good", "text": "A <i>fine</i> result & more"},
    "summary": ["One paragraph."],
    "sections": [
        {"heading": "Found", "items": [{"title": "Item <x>", "tone": "review", "tag": "Review",
                                        "fields": [["What we saw", "A & B"], ["What to do", "Do <this>", "strong"]]}]},
        {"heading": "Table", "table": {"headers": ["Area", "Covered by"], "rows": [["Email & DNS", "Website"]]}},
        {"heading": "Next", "paragraphs": ["Para"],
         "links": [["Read the advisory", "https://example.gov/a"], ["Bad", "javascript:alert(1)"]],
         "callout": {"title": "Choose", "text": "Reply", "link": ["Request", "https://example.com/r"]}},
    ],
    "footer_note": "Small print & more", "page_note": "Confidential",
}


def test_logo_must_be_a_real_embedded_png_or_jpeg_within_the_cap():
    assert rl.decode_logo(LOGO)[0] == "png"
    assert rl.decode_logo("https://example.com/logo.png") is None          # never fetched
    assert rl.decode_logo("data:image/svg+xml;base64,PHN2Zz4=") is None    # not a raster type
    assert rl.decode_logo("data:image/png;base64," + base64.b64encode(b"GIF89a....").decode()) is None  # wrong bytes
    big = "data:image/png;base64," + base64.b64encode(_png() + b"\x00" * (rl.MAX_LOGO_BYTES + 1)).decode()
    assert rl.decode_logo(big) is None


def test_accent_colour_is_a_hex_colour_or_the_default():
    assert rl.accent(REPORT) == "#123456"
    assert rl.accent({"brand": {"accent_color": "red;background:url(x)"}}) == rl.DEFAULT_ACCENT


def test_html_escapes_text_keeps_only_https_links_and_inlines_the_logo():
    html = rl.render_report_html("t", REPORT)
    assert "<script>" not in html and "Check &amp; &lt;script&gt;" in html
    assert "Barnes &amp; Noble &lt;b&gt;" in html and "Do &lt;this&gt;" in html
    assert '<a href="https://example.gov/a"' in html and ">Read the advisory</a>" in html
    assert "javascript:" not in html
    assert 'href="https://example.com/r"' in html
    assert 'src="data:image/png;base64,' in html
    assert "Empty" not in html                       # a meta row with no value is left out


def test_pdf_renders_markup_characters_and_a_bad_logo_without_failing():
    pytest.importorskip("reportlab")
    pdf = rl.render_report_pdf("t", REPORT)
    assert pdf.startswith(b"%PDF-") and len(pdf) > 2000
    bad = {**REPORT, "brand": {**REPORT["brand"], "logo_data_uri": "data:image/png;base64,!!!"}}
    assert rl.render_report_pdf("t", bad).startswith(b"%PDF-")
    assert rl.render_report_pdf("t", {"layout": "report"}).startswith(b"%PDF-")  # every piece optional


@pytest.fixture
def staged(tmp_path, monkeypatch):
    from core import staged_files

    class _S:
        STAGED_FILES_DIR = str(tmp_path)
    monkeypatch.setattr(staged_files, "get_settings", lambda: _S)
    return tmp_path


@pytest.mark.asyncio
async def test_the_node_uses_the_report_layout_only_for_report_data(staged):
    node = DocGenerationNode(NodeConfig(id="h", name="h", type="task",
                                        parameters={"format": "html", "title": "R", "data_from": "pdf"}))
    out = await node.execute({"pdf": REPORT}, {"tenant_id": "t1"})
    with open(out["storage_path"], "rb") as f:
        body = f.read().decode()
    assert "Is your website protected?" in body and "<pre>" not in body
    out = await node.execute({"pdf": {"full_text": "PLAIN"}}, {"tenant_id": "t1"})
    with open(out["storage_path"], "rb") as f:
        assert "<pre>PLAIN</pre>" in f.read().decode()


@pytest.mark.asyncio
async def test_the_node_renders_a_report_pdf(staged):
    pytest.importorskip("reportlab")
    node = DocGenerationNode(NodeConfig(id="p", name="p", type="task",
                                        parameters={"format": "pdf", "title": "R", "filename": "r.pdf",
                                                    "data_from": "pdf"}))
    out = await node.execute({"pdf": REPORT}, {"tenant_id": "t1"})
    assert out["content_type"] == "application/pdf" and out["filename"] == "r.pdf"
    with open(out["storage_path"], "rb") as f:
        assert f.read(5) == b"%PDF-"


def test_a_code_field_keeps_its_lines_in_a_fixed_width_face_and_is_still_escaped():
    report = {"layout": "report", "sections": [{"heading": "Kit", "items": [{"title": "Record", "fields": [
        ["Record", "TXT: v=STSv1; id=1\n<b>mx: a.example</b>", "code"], ["Plain", "x", "bogus-style"]]}]}]}
    assert rl._fields(report["sections"][0]["items"][0]["fields"]) == [
        ("Record", "TXT: v=STSv1; id=1\n<b>mx: a.example</b>", "code"), ("Plain", "x", "")]
    html = rl.render_report_html("t", report)
    assert "monospace" in html and "&lt;b&gt;mx: a.example&lt;/b&gt;" in html and "<b>mx" not in html
    assert "TXT: v=STSv1; id=1<br>" in html
    assert rl.render_report_pdf("t", report).startswith(b"%PDF-")
