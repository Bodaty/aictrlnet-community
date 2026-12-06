"""G123: a generated file is emailed by reference, read only from the calling run's own tenant.

doc_generation stages into STAGED_FILES_DIR/<tenant>/<file_id> and outputs the id; the email adapter
takes attachments[].file_id and reads the bytes itself, so no file travels through a run's output,
and one tenant's run can't attach another tenant's file. Both delivery paths (SMTP and SendGrid)
attach the same way.
"""
import base64
import email
import json
import os
import uuid

import httpx
import pytest

from adapters.implementations.communication import email_adapter as mod
from adapters.implementations.communication.email_adapter import EmailAdapter
from adapters.models import AdapterCategory, AdapterConfig, AdapterRequest
from core import staged_files
from core.staged_files import StagedFileRefused, read_staged_file, staged_path


@pytest.fixture
def staged_dir(tmp_path, monkeypatch):
    d = tmp_path / "staged"
    d.mkdir()

    class _S:
        STAGED_FILES_DIR = str(d)

    monkeypatch.setattr(staged_files, "get_settings", lambda: _S)
    return d


def _stage(tenant, data=b"%PDF-1.4 report"):
    fid = str(uuid.uuid4())
    path = staged_path(tenant, fid)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
    return fid


# -- the store --------------------------------------------------------------------------------------

def test_a_file_is_read_only_from_its_own_tenant(staged_dir):
    fid = _stage("tenant-a")
    assert read_staged_file("tenant-a", fid) == b"%PDF-1.4 report"
    with pytest.raises(StagedFileRefused):
        read_staged_file("tenant-b", fid)


@pytest.mark.parametrize("tenant,fid", [(None, None), ("", None), ("../x", None), ("..", None),
                                        ("tenant-a", "../../etc/passwd"), ("tenant-a", "not-a-uuid"),
                                        ("tenant-a", "/abs/path")])
def test_bad_tenants_and_ids_are_refused(staged_dir, tenant, fid):
    real = _stage("tenant-a")
    with pytest.raises(StagedFileRefused):
        read_staged_file(tenant, fid or real)


def test_a_symlink_out_of_the_tenant_folder_is_refused(staged_dir, tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("no")
    fid = str(uuid.uuid4())
    os.makedirs(staged_dir / "tenant-a", exist_ok=True)
    os.symlink(secret, staged_dir / "tenant-a" / fid)
    with pytest.raises(StagedFileRefused):
        read_staged_file("tenant-a", fid)


def test_an_oversized_file_is_refused(staged_dir):
    fid = _stage("tenant-a", b"x" * 20)
    with pytest.raises(StagedFileRefused):
        read_staged_file("tenant-a", fid, max_bytes=10)


def test_a_run_without_a_tenant_stages_in_the_shared_folder_which_no_reference_reaches(staged_dir):
    fid = str(uuid.uuid4())
    assert os.path.dirname(staged_path(None, fid)) == os.path.realpath(staged_dir)
    with pytest.raises(StagedFileRefused):
        read_staged_file(None, fid)


# -- doc_generation stages per tenant ---------------------------------------------------------------

@pytest.mark.asyncio
async def test_doc_generation_stages_into_the_run_tenant_folder(staged_dir):
    from nodes.implementations.doc_generation_node import DocGenerationNode
    from nodes.models import NodeConfig

    node = DocGenerationNode(NodeConfig(id="doc", name="doc", type="task",
                                        parameters={"format": "html", "title": "Report"}))
    out = await node.execute({"data": {"a": 1}}, {"tenant_id": "tenant-a"})
    assert os.path.dirname(out["storage_path"]) == os.path.join(os.path.realpath(staged_dir), "tenant-a")
    assert read_staged_file("tenant-a", out["file_id"]).startswith(b"<")


# -- the email adapter, both paths ------------------------------------------------------------------

@pytest.fixture
def smtp_host_resolves(monkeypatch):
    """The SMTP host resolves to a public address without DNS (unit tests run with outside DNS blocked,
    tests/smoke_common/unit_dns_guard.py). Only resolution and the dial are stubbed: the user-host check still runs."""
    from core import ssrf

    monkeypatch.setattr(ssrf, "_resolve", lambda host: {"93.184.216.34"})

    # The adapter dials the checked address itself (core.ssrf.open_pinned_socket); hand it one end of
    # a local socket pair instead, so nothing connects. FakeSMTP takes the socket and never uses it.
    import socket
    ends = socket.socketpair()

    async def pinned(address, port, timeout=None):
        assert address == "93.184.216.34"
        return ends[0]

    monkeypatch.setattr(ssrf, "open_pinned_socket", pinned)
    yield
    for end in ends:
        end.close()


def _request(attachments, tenant="tenant-a"):
    return AdapterRequest(capability="send_email",
                          parameters={"to": "person@example.org", "subject": "Your report", "body": "Attached.",
                                      "attachments": attachments},
                          context={"tenant_id": tenant} if tenant else {})


def _sendgrid():
    return EmailAdapter(AdapterConfig(name="email", category=AdapterCategory.COMMUNICATION,
                                      credentials={"provider": "sendgrid", "api_key": "SG.test",
                                                   "from_email": "noreply@example.com"}))


def _capture_sendgrid(monkeypatch):
    seen = {}
    real = httpx.AsyncClient

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(202)

    def factory(*a, **k):
        k["transport"] = httpx.MockTransport(handler)
        return real(*a, **k)

    monkeypatch.setattr(httpx, "AsyncClient", factory)
    return seen


@pytest.mark.asyncio
async def test_sendgrid_attaches_a_staged_file_by_id(staged_dir, monkeypatch):
    fid = _stage("tenant-a")
    seen = _capture_sendgrid(monkeypatch)
    r = await _sendgrid().execute(_request([{"file_id": fid, "filename": "report.pdf",
                                             "content_type": "application/pdf"}]))
    assert r.status == "success", r.error
    (att,) = seen["body"]["attachments"]
    assert att["filename"] == "report.pdf" and att["type"] == "application/pdf"
    assert base64.b64decode(att["content"]) == b"%PDF-1.4 report"


@pytest.mark.asyncio
async def test_sendgrid_refuses_another_tenants_file_and_sends_nothing(staged_dir, monkeypatch):
    fid = _stage("tenant-b")
    seen = _capture_sendgrid(monkeypatch)
    r = await _sendgrid().execute(_request([{"file_id": fid, "filename": "x.pdf"}]))
    assert r.status == "error" and "attachment refused" in r.error
    assert "body" not in seen


@pytest.mark.asyncio
async def test_smtp_builds_a_mixed_message_with_the_staged_file(staged_dir, smtp_host_resolves, monkeypatch):
    fid = _stage("tenant-a")
    sent = {}

    class FakeSMTP:
        def __init__(self, **k):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def login(self, *a):
            pass

        async def send_message(self, msg, recipients=None):
            sent["msg"] = msg

    monkeypatch.setattr(mod.aiosmtplib, "SMTP", FakeSMTP)
    adapter = EmailAdapter(AdapterConfig(name="email", category=AdapterCategory.COMMUNICATION,
                                         credentials={"smtp_host": "smtp.example.com", "smtp_username": "u",
                                                      "smtp_password": "p", "from_email": "noreply@example.com"}))
    r = await adapter.execute(_request([{"file_id": fid, "filename": 'rep"ort\n.pdf',
                                         "content_type": "application/pdf"}]))
    assert r.status == "success", r.error
    msg = email.message_from_bytes(sent["msg"].as_bytes())
    assert msg.get_content_type() == "multipart/mixed"
    parts = [p for p in msg.walk() if p.get_content_disposition() == "attachment"]
    assert len(parts) == 1 and parts[0].get_payload(decode=True) == b"%PDF-1.4 report"
    assert "\n" not in parts[0].get_filename()


@pytest.mark.asyncio
async def test_inline_content_attachments_still_work(staged_dir, monkeypatch):
    seen = _capture_sendgrid(monkeypatch)
    r = await _sendgrid().execute(_request([{"filename": "a.txt", "content": "hello", "content_type": "text/plain"}],
                                           tenant=None))
    assert r.status == "success", r.error
    assert base64.b64decode(seen["body"]["attachments"][0]["content"]) == b"hello"
