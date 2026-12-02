"""The Community agent framework adapters report a failed model cascade instead of a mock answer.

Each adapter runs its agent on a model cascade. When the cascade couldn't be built, which is every
time today (see the fix-queue row "The Community framework adapters fail before any model call"),
the adapter handed out a mock agent, and running it answered "[AutoGen Mock] Processing: ...",
"[Mock LangChain Response] Processed: ..." and the like, in every environment. Now creating the
agent reports the cascade's failure as an error agent, running it returns that error, and a
cascade that fails mid-run says so.
"""
import importlib
import pathlib
import re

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
