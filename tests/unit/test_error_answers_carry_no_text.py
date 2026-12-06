"""Error answers carry a fixed message and a reference, never the exception's text (Community).

History (6 Dec 2026): API handlers answered `detail=f"Failed to ...: {str(e)}"`, and the component
token check answered `Invalid token: <the decoder's message>`. Now they answer through
core.error_refs.failure_answer: the caller gets "Failed to <what> (ref <ref>)", and the log gets
what failed, the error's type and the same reference. The repo-wide guard is
tests/integration/regressions/test_api_errors_carry_no_exception_text.py.

Caught by our own review, no Trello card.
"""

import logging
import re

import jwt
import pytest
from fastapi import HTTPException

from core.error_refs import failure_answer

SECRET_TEXT = "password=hunter2 host=db-internal.svc"


def test_failure_answer_gives_a_reference_and_logs_the_type_not_the_text(caplog):
    logger = logging.getLogger("test.error_answers")
    with caplog.at_level(logging.WARNING, logger="test.error_answers"):
        answer = failure_answer(logger, "list things", RuntimeError(SECRET_TEXT), level=logging.WARNING)
    assert isinstance(answer, HTTPException) and answer.status_code == 500
    match = re.fullmatch(r"Failed to list things \(ref ([0-9a-f]{12})\)", answer.detail)
    assert match, answer.detail
    (record,) = caplog.records
    assert record.levelno == logging.WARNING
    assert record.getMessage() == f"list things failed (RuntimeError) [ref {match.group(1)}]"
    assert SECRET_TEXT not in record.getMessage()


def _auth():
    from control_plane.auth import ComponentAuth

    return ComponentAuth()


def test_a_malformed_component_token_gets_a_fixed_answer():
    with pytest.raises(HTTPException) as caught:
        _auth().verify_component_token("not.a.token")
    assert caught.value.status_code == 403
    assert re.fullmatch(r"Invalid token \(ref [0-9a-f]{12}\)", caught.value.detail)


def test_an_expired_component_token_says_so():
    from datetime import datetime, timedelta

    auth = _auth()
    token = jwt.encode({"sub": "c1", "type": "component", "exp": datetime.utcnow() - timedelta(minutes=1)},
                       auth.settings.SECRET_KEY, algorithm=auth.algorithm)
    with pytest.raises(HTTPException) as caught:
        auth.verify_component_token(token)
    assert (caught.value.status_code, caught.value.detail) == (403, "Token expired")


def test_a_refresh_that_fails_gets_a_fixed_answer(monkeypatch):
    import control_plane.auth as module

    auth = _auth()

    def boom(*args, **kwargs):
        raise RuntimeError(SECRET_TEXT)

    monkeypatch.setattr(module.jwt, "decode", boom)
    with pytest.raises(HTTPException) as caught:
        auth.refresh_component_token("anything")
    assert caught.value.status_code == 403
    assert SECRET_TEXT not in caught.value.detail
    assert caught.value.detail.startswith("Failed to refresh the component token (ref ")
