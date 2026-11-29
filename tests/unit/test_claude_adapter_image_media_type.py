import pytest

from adapters.implementations.ai.claude_adapter import ClaudeAdapter


def _convert(url):
    adapter = ClaudeAdapter.__new__(ClaudeAdapter)
    return adapter._convert_messages(
        [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}]}]
    )[0]["content"][0]["source"]


def test_png_data_url_labeled_png():
    source = _convert("data:image/png;base64,AAAA")
    assert source == {"type": "base64", "media_type": "image/png", "data": "AAAA"}


def test_webp_data_url_labeled_webp():
    assert _convert("data:image/webp;base64,BBBB")["media_type"] == "image/webp"


def test_jpeg_and_gif_pass_through():
    assert _convert("data:image/jpeg;base64,CC")["media_type"] == "image/jpeg"
    assert _convert("data:image/gif;base64,DD")["media_type"] == "image/gif"


@pytest.mark.parametrize("url", ["data:image/svg+xml;base64,EE", "data:application/pdf;base64,FF", "https://x.test/a.png", "data:image/png,raw"])
def test_unknown_or_malformed_image_is_rejected(url):
    with pytest.raises(ValueError):
        _convert(url)


# -- AdapterRequest.images (base64, no prefix), as aiProcess's by-reference path sends them --

import base64
import json

import httpx

from adapters.models import AdapterCategory, AdapterConfig, AdapterRequest

PNG = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16).decode()
JPEG = base64.b64encode(b"\xff\xd8\xff\xe0" + b"\x00" * 16).decode()


def _posting_adapter(sent):
    def handler(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"id": "m", "model": "claude-haiku-5-5", "stop_reason": "end_turn",
                                         "content": [{"type": "text", "text": "TEXT"}],
                                         "usage": {"input_tokens": 1, "output_tokens": 1}})

    a = ClaudeAdapter(AdapterConfig(name="claude", category=AdapterCategory.AI, api_key="k"))
    a.client = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="https://api.anthropic.com/v1")
    return a


@pytest.mark.asyncio
async def test_request_images_reach_the_last_user_turn_with_their_media_type():
    sent = []
    resp = await _posting_adapter(sent).execute(AdapterRequest(
        capability="analyze_image", images=[PNG, JPEG],
        parameters={"model": "claude-haiku-5-5", "system": "s",
                    "messages": [{"role": "user", "content": "Transcribe."}]}))
    assert resp.status == "success"
    content = sent[0]["messages"][-1]["content"]
    assert [b["type"] for b in content] == ["image", "image", "text"]
    assert content[0]["source"] == {"type": "base64", "media_type": "image/png", "data": PNG}
    assert content[1]["source"]["media_type"] == "image/jpeg"
    assert content[2] == {"type": "text", "text": "Transcribe."}


@pytest.mark.asyncio
async def test_an_unreadable_request_image_is_an_error_not_a_text_only_call():
    sent = []
    resp = await _posting_adapter(sent).execute(AdapterRequest(
        capability="analyze_image", images=[base64.b64encode(b"%PDF-1.7 not an image").decode()],
        parameters={"model": "claude-haiku-5-5", "messages": [{"role": "user", "content": "x"}]}))
    assert resp.status == "error" and not sent
