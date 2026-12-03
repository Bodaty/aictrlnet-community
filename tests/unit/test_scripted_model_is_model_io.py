"""A model call answered by scripted mode is real work to io_probe, and reaches no model server.

Tests that need any model answer run under ``any_model_answer`` (scripted mode). The
make-it-real sweeps call a handler PURE when it touched nothing; a handler whose only
work is a model call must not turn PURE because its model is scripted. Each of the
three ways a scripted answer is given (plain generation, the tool stream, the
scripted adapter behind AI steps) counts once, and none opens a socket.
"""
import pytest

from smoke_common.io_probe import probe
from smoke_common.scripted_model import ANY_ANSWER, any_model_answer  # noqa: F401

pytestmark = pytest.mark.usefixtures("any_model_answer")


@pytest.mark.asyncio
async def test_a_scripted_generation_is_model_io():
    from llm.models import LLMRequest
    from llm.scripted import generate_response

    with probe() as io:
        response = await generate_response(LLMRequest(prompt="Which steps need patterns?"))
    assert response.text == ANY_ANSWER
    assert io.touched and not io.sockets, io.summary()  # real work, and no model server reached
    assert io.model_calls == 1, io.summary()


@pytest.mark.asyncio
async def test_a_scripted_tool_round_is_model_io():
    from llm.scripted import tool_stream

    with probe() as io:
        events = [e async for e in tool_stream(
            messages=[{"role": "user", "content": "hello"}], prompt=None, tools=[], task_type="general")]
    assert events[-1]["type"] == "complete"
    assert io.touched and not io.sockets, io.summary()  # real work, and no model server reached
    assert io.model_calls == 1, io.summary()


@pytest.mark.asyncio
async def test_a_scripted_ai_step_is_model_io():
    from adapters.implementations.ai.scripted_adapter import ScriptedAdapter
    from adapters.models import AdapterCategory, AdapterConfig, AdapterRequest

    adapter = ScriptedAdapter(AdapterConfig(name="scripted", category=AdapterCategory.AI))
    with probe() as io:
        response = await adapter.execute(AdapterRequest(capability="generate", parameters={"prompt": "Summarise"}))
    assert response.data["text"] == ANY_ANSWER
    assert io.touched and not io.sockets, io.summary()  # real work, and no model server reached
    assert io.model_calls == 1, io.summary()
