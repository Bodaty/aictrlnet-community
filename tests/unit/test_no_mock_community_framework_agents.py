"""The Community agent framework adapters reach a model, and report a failed one instead of a mock.

Each adapter runs its agent on a model cascade, since 3 Dec 2026 the platform's LLM service
(llm_bridge.py, tested at the end of this file). When the cascade couldn't be built, which until then
was every time, the adapter handed out a mock agent, and running it answered "[AutoGen Mock]
Processing: ...", "[Mock LangChain Response] Processed: ..." and the like, in every environment. Now
creating the agent reports the cascade's failure as an error agent, running it returns that error,
and a cascade that fails mid-run says so.
"""
import importlib
import pathlib
import re
import types

import pytest

ADAPTERS = pathlib.Path(__file__).resolve().parents[2] / "src/adapters/implementations/ai_agents"

# module, adapter class, cascade class, the cascade method a run calls
CASES = [
    ("langchain_adapter", "LangChainAdapter", "CascadingLLM", "agenerate"),
    ("autogen_adapter", "AutoGenAdapter", "CascadingAutoGenLLM", "create_completion"),
    ("crewai_adapter", "CrewAIAdapter", "CascadingCrewAILLM", "run_task"),
    ("semantic_kernel_adapter", "SemanticKernelAdapter", "CascadingSemanticKernelLLM", "invoke_semantic_function"),
    ("autogpt_adapter", "AutoGPTAdapter", "CascadingAutoGPTLLM", "generate"),
]


def _adapter(module_name, class_name):
    module = importlib.import_module(f"adapters.implementations.ai_agents.{module_name}")
    cls = getattr(module, class_name)
    if getattr(cls, "__abstractmethods__", None):
        # The Community Semantic Kernel adapter leaves two methods abstract (tier-A A-27), so it
        # can't be built at all; fill them in to reach the paths under test.
        async def unused(self, *args, **kwargs):
            raise AssertionError("not part of this test")
        cls = type(f"Built{class_name}", (cls,), {name: unused for name in cls.__abstractmethods__})
    adapter = cls()
    for flag in ("_langchain_available", "_autogen_available", "_crewai_available", "_sk_available",
                 "_autogpt_available"):
        if hasattr(adapter, flag):
            setattr(adapter, flag, False)
    return module, adapter


def _no_answer(result):
    assert result.get("error"), result
    assert "output" not in result and not result.get("mock"), result


@pytest.mark.parametrize("module_name, class_name, cascade, method", CASES)
@pytest.mark.asyncio
async def test_an_agent_whose_cascade_cannot_be_built_is_an_error_not_a_mock(
        module_name, class_name, cascade, method, monkeypatch):
    module, adapter = _adapter(module_name, class_name)

    def unbuildable(*args, **kwargs):
        raise TypeError("cascade source config is a dict")

    monkeypatch.setattr(module, cascade, unbuildable)
    agent = await adapter.create_agent({"name": "a"})
    assert agent["type"] == "error" and "model cascade" in agent["error"], agent
    _no_answer(await adapter.execute_agent(agent, {"input": "hello", "task": "hello"}))


@pytest.mark.parametrize("module_name, class_name, cascade, method", CASES)
@pytest.mark.asyncio
async def test_a_cascade_that_fails_mid_run_says_so(module_name, class_name, cascade, method, monkeypatch):
    module, adapter = _adapter(module_name, class_name)

    class _Failing:
        current_adapter = None

        def __init__(self, *args, **kwargs):
            pass

    async def fail(self, *args, **kwargs):
        raise ConnectionError("every model source failed")

    setattr(_Failing, method, fail)
    monkeypatch.setattr(module, cascade, _Failing)
    agent = await adapter.create_agent({"name": "a"})
    assert agent["type"] != "error", agent
    result = await adapter.execute_agent(agent, {"input": "hello", "task": "hello"})
    _no_answer(result)
    assert "every model source failed" in result["error"]


@pytest.mark.parametrize("module_name", [case[0] for case in CASES])
def test_no_mock_agent_or_answer_remains(module_name):
    source = (ADAPTERS / f"{module_name}.py").read_text()
    assert not re.search(r'mock_|[Mm]ock (execution|response)|Mock\]|Mock LangChain|"mock": True', source), module_name


# --- The cascade reaches a model, through the platform's LLM service --------------------------------
# Their cascades failed before any model call: they built each registry adapter from a config they never
# set, called `adapter.execute({...})` with a dict where execute() takes one AdapterRequest, and read
# `result.success`, which AdapterResponse doesn't have. They now call llm.service.llm_service (3 Dec 2026).


@pytest.fixture(autouse=True)
def _no_host_redis(monkeypatch):
    """The LangChain run tracks usage in Redis. Without this, the result depended on whether some
    stack's Redis answered on localhost (3 Dec 2026: the first run of the day failed on it). An
    unconnected RedisCache answers every call as "store down" and touches nothing."""
    import core.usage_tracker as usage_tracker
    from core.cache import RedisCache

    cache = RedisCache()

    async def get_cache():
        return cache

    monkeypatch.setattr(usage_tracker, "get_cache", get_cache)


@pytest.fixture
def recorded(monkeypatch):
    from llm.service import llm_service

    calls = []

    async def generate(prompt, **kwargs):
        calls.append({"prompt": prompt, **kwargs})
        return types.SimpleNamespace(text="the model's answer", model_used="llama3.1:8b")

    monkeypatch.setattr(llm_service, "generate", generate)
    return calls


@pytest.mark.parametrize("module_name, class_name, cascade, method", CASES)
@pytest.mark.asyncio
async def test_an_agent_run_makes_a_recorded_model_call(module_name, class_name, cascade, method, recorded):
    _, adapter = _adapter(module_name, class_name)
    agent = await adapter.create_agent({"name": "a"})
    assert agent["type"] != "error", agent
    result = await adapter.execute_agent(agent, {"input": "summarise the week", "task": "summarise the week"})
    assert not result.get("error"), result
    assert recorded and "summarise the week" in recorded[0]["prompt"]
    assert recorded[0]["agent_name"], recorded[0]
    assert "the model's answer" in str(result)


@pytest.mark.asyncio
async def test_chat_messages_keep_the_system_prompt_apart(recorded):
    from adapters.implementations.ai_agents.autogen_adapter import CascadingAutoGenLLM

    llm = CascadingAutoGenLLM()
    text = await llm.create_completion(
        [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hello"}],
        temperature=0.2, max_tokens=50, model="default")
    assert text == "the model's answer" and llm.last_model == "llama3.1:8b"
    call = recorded[0]
    assert call["system_prompt"] == "be brief" and call["prompt"] == "user: hello"
    assert call["temperature"] == 0.2 and call["max_tokens"] == 50 and call["model_override"] is None
    assert call["agent_name"] == "AutoGen"


@pytest.mark.asyncio
async def test_a_failed_model_call_raises_rather_than_answering_empty(monkeypatch):
    from adapters.implementations.ai_agents.autogpt_adapter import CascadingAutoGPTLLM
    from llm.service import llm_service

    async def fail(prompt, **kwargs):
        raise ConnectionError("no model reachable")

    monkeypatch.setattr(llm_service, "generate", fail)
    with pytest.raises(ConnectionError):
        await CascadingAutoGPTLLM().generate("hello")
