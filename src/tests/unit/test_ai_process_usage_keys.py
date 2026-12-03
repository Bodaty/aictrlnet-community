"""Every AI task reports the model that answered and its token usage.

The audit row and metering read ``usage`` and ``model`` from the step's output
(`AIProcessNode._audit_llm_call`). Summarize returned only ``summary`` and ``method``,
so Beast's audit rows named the adapter ("vllm") as the model and counted no tokens;
the other single-prompt tasks did the same.
"""
import pytest

from adapters.models import AdapterCapability, AdapterResponse
from nodes.implementations.ai_process_node import AIProcessNode
from nodes.models import NodeConfig, NodeType

USAGE = {"prompt_tokens": 40, "completion_tokens": 12, "total_tokens": 52}


class _Adapter:
    def __init__(self, data, tokens_used=None):
        self._data = data
        self._tokens_used = tokens_used

    def get_capabilities(self):
        return [AdapterCapability(name=n, description=n) for n in ("generate", "embeddings")]

    async def execute(self, request):
        return AdapterResponse(request_id=request.id, capability=request.capability, status="success",
                               data=dict(self._data), duration_ms=1.0, tokens_used=self._tokens_used)

    async def handle_request(self, request):
        # As BaseAdapter.handle_request answers the callers under test (one attempt, raise_errors):
        # execute()'s own response or exception.
        return await self.execute(request)


@pytest.fixture
def node(monkeypatch):
    monkeypatch.setenv("DEFAULT_LLM_MODEL", "llama3.2:3b")
    return AIProcessNode(NodeConfig(id="n", name="ai", type=NodeType.TASK, parameters={}))


TASKS = [
    ("_process_summarization", {"text": "a long note"}, {}),
    ("_process_sentiment", {"text": "fine"}, {}),
    ("_process_classification", {"text": "an invoice", "categories": ["invoice", "receipt"]}, {}),
    ("_process_entity_extraction", {"text": "Ann at Acme"}, {}),
    ("_process_translation", {"text": "hola"}, {}),
    ("_process_qa", {"question": "why?"}, {}),
]


@pytest.mark.parametrize("method,input_data,params", TASKS, ids=[t[0] for t in TASKS])
async def test_task_output_names_the_model_and_its_usage(node, method, input_data, params):
    adapter = _Adapter({"text": "invoice", "usage": USAGE, "model": "qwen3-30b"})

    output = await getattr(node, method)(adapter, input_data, {"model": "vllm:qwen3-30b", **params})

    assert output["usage"] == USAGE
    assert output["model"] == "qwen3-30b"


@pytest.mark.parametrize("method,input_data,params", TASKS, ids=[t[0] for t in TASKS])
async def test_without_usage_in_the_body_the_response_token_count_and_requested_model_are_used(
        node, method, input_data, params):
    adapter = _Adapter({"text": "invoice"}, tokens_used=9)

    output = await getattr(node, method)(adapter, input_data, {"model": "vllm:qwen3-30b", **params})

    assert output["usage"] == {"total_tokens": 9}
    assert output["model"] == "vllm:qwen3-30b"
