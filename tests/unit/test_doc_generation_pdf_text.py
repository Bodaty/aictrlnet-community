"""doc_generation's plain-text PDF: text is escaped before reportlab reads it as markup, so a line with
"&" or "<" (a business name, a report heading) can't break the document."""
import pytest

from nodes.implementations.doc_generation_node import DocGenerationNode
from nodes.models import NodeConfig


@pytest.fixture
def staged(tmp_path, monkeypatch):
    from core import staged_files

    class _S:
        STAGED_FILES_DIR = str(tmp_path)
    monkeypatch.setattr(staged_files, "get_settings", lambda: _S)
    return tmp_path


@pytest.mark.asyncio
async def test_text_with_markup_characters_renders(staged):
    pytest.importorskip("reportlab")
    node = DocGenerationNode(NodeConfig(id="pdf", name="pdf", type="task",
                                        parameters={"format": "pdf", "title": "Full Quantum & AI Readiness Review"}))
    text = "RATINGS\n- Website encryption: Act now\nA <script> tag & a \"quote\"\nBarnes & Noble <b>not bold</b>"
    out = await node.execute({"data": {"full_text": text}}, {"tenant_id": "tenant-a"})
    assert out["content_type"] == "application/pdf" and out["file_size"] > 500
    with open(out["storage_path"], "rb") as f:
        assert f.read(5) == b"%PDF-"


@pytest.mark.asyncio
async def test_data_from_renders_only_that_part_of_the_run(staged):
    node = DocGenerationNode(NodeConfig(id="h", name="h", type="task",
                                        parameters={"format": "html", "title": "R", "data_from": "pdf"}))
    out = await node.execute({"pdf": {"full_text": "ONLY THIS"}, "secret": "never in the file"}, {"tenant_id": "t1"})
    with open(out["storage_path"], "rb") as f:
        body = f.read().decode()
    assert "ONLY THIS" in body and "never in the file" not in body
    with pytest.raises(ValueError):
        await DocGenerationNode(NodeConfig(id="h2", name="h2", type="task",
                                           parameters={"format": "html", "data_from": "missing.part"})).execute({}, {"tenant_id": "t1"})
