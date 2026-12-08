"""A failed conversation turn tells its caller our sentence and a reference, never the error's text.

The managers' error events reach stream clients as written, and run_turn turns them into TurnFailed,
which the /messages endpoints, MCP send_message and the channel webhook pass on.
"""

import logging
import re

import pytest

from services import conversation_turn
from services.conversation_turn import TURN_FAILED, TurnTrace, _TurnStats
from services.conversation_turn_runner import TurnFailed, run_turn

SECRET = "connection to db-internal.prod:5432 refused for user practice_admin"
ANSWER = re.compile(rf"{re.escape(TURN_FAILED)} \(ref ([0-9a-f]{{12}})\)")


@pytest.fixture(autouse=True)
def fresh_stats(monkeypatch):
    monkeypatch.setattr(conversation_turn, "_STATS", _TurnStats())


class _Service:
    def __init__(self, *events):
        self.events = events

    async def process_message_v2(self, *args, **kwargs):
        for event in self.events:
            yield event


async def _failure(data):
    with pytest.raises(TurnFailed) as raised:
        await run_turn(_Service({"event": "error", "data": data}), "s1", "hi", "u1")
    return raised.value


def test_a_raised_turn_sends_our_sentence_and_logs_only_the_type(caplog):
    trace = TurnTrace("community", "ollama", session_id="s1")
    with caplog.at_level(logging.INFO):
        data = trace.failure_data(logging.getLogger("test.turn"), RuntimeError(SECRET))

    match = ANSWER.fullmatch(data["message"])
    assert match and data["code"] == "turn_failed" and data["ref"] == match.group(1)
    assert SECRET not in repr(data)
    logged = "\n".join(r.getMessage() for r in caplog.records)
    assert match.group(1) in logged and "RuntimeError" in logged and SECRET not in logged


@pytest.mark.asyncio
async def test_a_turn_failed_event_keeps_its_reference():
    error = await _failure({"message": f"{TURN_FAILED} (ref 0123456789ab)", "code": "turn_failed",
                            "ref": "0123456789ab"})
    assert str(error) == f"{TURN_FAILED} (ref 0123456789ab)"
    assert error.http_status == 500


@pytest.mark.asyncio
@pytest.mark.parametrize("data", [
    {"message": SECRET},
    {"message": SECRET, "code": "something_new"},
    {"message": SECRET, "code": "turn_failed", "ref": "not a ref; " + SECRET},
])
async def test_an_event_without_a_known_code_is_never_passed_on(data, caplog):
    with caplog.at_level(logging.INFO):
        error = await _failure(data)
    match = ANSWER.fullmatch(str(error))
    assert match, str(error)
    logged = "\n".join(r.getMessage() for r in caplog.records)
    assert match.group(1) in logged and SECRET not in logged


@pytest.mark.asyncio
@pytest.mark.parametrize("code, answer, status", [
    ("session_not_found", "Session not found", 404),
    ("llm_unavailable", "The language model service isn't available right now", 500),
    ("no_llm_response", "The language model returned no answer", 500),
])
async def test_a_known_code_gets_its_sentence(code, answer, status):
    error = await _failure({"message": SECRET, "code": code})
    assert (str(error), error.http_status) == (answer, status)
