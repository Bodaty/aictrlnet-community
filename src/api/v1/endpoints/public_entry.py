"""Anonymous routes of a workflow's public entry point (G105).

No authentication: the page posting here (e.g. hitlai.net/ask) is public. The
service enforces the limits; these routes validate, verify the captcha, and
answer in the plain shapes the page shows:

- ``POST /public/{slug}/submit`` -> 202 ``{token, status: "pending"}``, or 200
  ``{token, status: "busy"}`` when a limit, the budget or availability says no
  (never a 429 or a 500); 413/415/400 ``{"error": ...}`` for the input itself;
  403 ``{"error": "captcha_failed"}``; 404 ``{"error": "unknown_entry"}``.
- ``GET /public/result/{token}`` -> ``{status, result?}``; 404
  ``{"error": "expired_or_unknown"}`` for an unknown or purged token.
- ``POST /public/result/{token}/feedback`` -> 204; 404 as above.
- ``GET /public/{slug}/go/{option}`` -> 302 to the URL the entry declares for ``option``, after
  counting the click (G172); 404 ``{"error": "unknown_entry"}`` for an unknown entry or option.

An entry that declares ``inputs`` (G172) takes those fields on submit instead of ``text`` and ``image``;
a bad or missing one is 400 ``{"error": "bad_input", "field": name}``.

The result and feedback routes are limited per client address (an IPv6 address counts
as its /64): 429 ``{"error": "rate_limited"}`` past the limit. A polling page keeps
polling through one, since the body carries no status.
"""

import logging
from typing import Any, Optional

from fastapi import APIRouter, Request, Response
from fastapi.responses import JSONResponse, RedirectResponse
from starlette.datastructures import UploadFile as StarletteUploadFile

from core.captcha import verify_turnstile
from core.rate_limit import check_rate_limit, client_ip
from schemas.public_submission import (
    PublicFeedbackRequest,
    PublicResultResponse,
    PublicSubmitResponse,
)
from services import public_entry
from services.public_entry import (
    EntryUnavailable,
    PublicInputRejected,
    UnknownEntry,
    UnknownToken,
    UploadedImage,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/public", tags=["public-entry"])

_EXPIRED = {"error": "expired_or_unknown"}
_RATE_LIMITED = {"error": "rate_limited"}
# The page polls every 2 s (30 a minute per tab): room for several people behind one address.
RESULT_LIMIT_PER_MINUTE = 240
FEEDBACK_LIMIT_PER_MINUTE = 20
GO_LIMIT_PER_MINUTE = 60


async def _over_limit(bucket: str, request: Request, limit: int) -> bool:
    return not await check_rate_limit(bucket, public_entry.sender_network(client_ip(request)), limit, 60)


def _rate_limited() -> JSONResponse:
    return JSONResponse(status_code=429, content=_RATE_LIMITED, headers={"Retry-After": "60"})
_UNKNOWN_ENTRY = {"error": "unknown_entry"}


def _busy() -> JSONResponse:
    return JSONResponse(status_code=200, content=PublicSubmitResponse(token=None, status="busy").model_dump())


async def _read_image(image: Any, limit: int) -> Optional[UploadedImage]:
    """The upload's bytes, reading at most one byte past ``limit`` (enough to refuse it)."""
    if not isinstance(image, StarletteUploadFile) or not image.filename:
        return None
    data = await image.read(limit + 1)
    if not data:
        return None
    return UploadedImage(filename=image.filename, content_type=image.content_type, data=data)


_MAX_SRC_FIELD_CHARS = 64


def _field(form: Any, name: str) -> str:
    value = form.get(name)
    return value if isinstance(value, str) else ""


@router.post("/{slug}/submit", response_model=PublicSubmitResponse, status_code=202)
async def submit_public(slug: str, request: Request):
    """Multipart fields: ``text``, ``image`` (optional), ``share_opt_in``, ``turnstile_token``,
    ``src`` (optional referral tag). Parsed here, not by FastAPI, so the parser runs with one file and five fields at most."""
    try:
        entry = await public_entry.find_entry(slug)
    except UnknownEntry:
        return JSONResponse(status_code=404, content=_UNKNOWN_ENTRY)
    except EntryUnavailable:
        return _busy()
    except Exception as e:
        logger.error("Public entry %r lookup failed: %s", slug, e)
        return _busy()

    # Multipart only: Starlette enforces the field and file caps on multipart bodies.
    if not request.headers.get("content-type", "").lower().startswith("multipart/form-data"):
        return JSONResponse(status_code=400, content={"error": "bad_form"})
    declared = [f["name"] for f in entry.inputs]
    try:
        form = await request.form(max_files=0 if declared else 1, max_fields=len(declared) + 3 if declared else 5)
    except Exception:
        return JSONResponse(status_code=400, content={"error": "bad_form"})
    fields = None
    uploaded = None
    try:
        text = "" if declared else _field(form, "text")
        share_opt_in = _field(form, "share_opt_in").strip().lower() in ("true", "1", "on", "yes")
        turnstile_token = _field(form, "turnstile_token")
        src = _field(form, "src")[:_MAX_SRC_FIELD_CHARS + 1]
        try:
            if declared:
                fields = public_entry.validate_inputs(entry, {n: _field(form, n) for n in declared})
            else:
                uploaded = await _read_image(form.get("image"), entry.max_image_bytes)
                public_entry.validate_submission(entry, "web", text, uploaded)
        except UnknownEntry:
            return JSONResponse(status_code=404, content=_UNKNOWN_ENTRY)
        except PublicInputRejected as e:
            return JSONResponse(status_code=e.status, content=e.body)
    finally:
        await form.close()

    ip = client_ip(request)
    if not await verify_turnstile(turnstile_token, ip, expected_action=entry.captcha_action):
        return JSONResponse(status_code=403, content={"error": "captcha_failed"})

    try:
        result = await public_entry.submit(
            slug, channel="web", text=text, image=uploaded, sender_key=public_entry.sender_network(ip),
            share_opt_in=share_opt_in, entry=entry, src=src, fields=fields,
        )
    except UnknownEntry:
        return JSONResponse(status_code=404, content=_UNKNOWN_ENTRY)
    except PublicInputRejected as e:
        return JSONResponse(status_code=e.status, content=e.body)
    except Exception as e:
        logger.error("Public entry %r submission failed: %s", slug, e, exc_info=True)
        return _busy()

    body = PublicSubmitResponse(token=result.token, status=result.status).model_dump()
    return JSONResponse(status_code=202 if result.status == "pending" else 200, content=body)


@router.get("/result/{token}", response_model=PublicResultResponse)
async def get_public_result(token: str, request: Request):
    if await _over_limit("public_result", request, RESULT_LIMIT_PER_MINUTE):
        return _rate_limited()
    try:
        result = await public_entry.get_result(token)
    except UnknownToken:
        return JSONResponse(status_code=404, content=_EXPIRED)
    body = {"status": result.status}
    if result.result is not None:
        body["result"] = result.result
    return JSONResponse(status_code=200, content=body)


@router.post("/result/{token}/feedback", status_code=204)
async def post_public_feedback(token: str, feedback: PublicFeedbackRequest, request: Request):
    if await _over_limit("public_feedback", request, FEEDBACK_LIMIT_PER_MINUTE):
        return _rate_limited()
    try:
        await public_entry.record_feedback(token, feedback.was_scam, feedback.note)
    except UnknownToken:
        return JSONResponse(status_code=404, content=_EXPIRED)
    return Response(status_code=204)


@router.get("/{slug}/go/{option}")
async def go_public(slug: str, option: str, request: Request):
    if await _over_limit("public_go", request, GO_LIMIT_PER_MINUTE):
        return _rate_limited()
    try:
        url = await public_entry.count_go(slug, option)
    except Exception as e:
        logger.error("Public entry %r go %r failed: %s", slug, option, e)
        url = None
    if url is None:
        return JSONResponse(status_code=404, content=_UNKNOWN_ENTRY)
    return RedirectResponse(url, status_code=302)
