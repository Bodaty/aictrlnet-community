"""The model call behind the Community agent framework adapters: the platform's LLM service.

Each framework adapter (LangChain, AutoGen, CrewAI, Semantic Kernel, AutoGPT) had its own cascade over
the registry's model adapters. Every one failed before any model call: it built each adapter from a
config it never set, then called `adapter.execute({...})` with a dict where execute() takes one
AdapterRequest, and read `result.success`, which AdapterResponse doesn't have. The LLM service already
does that job once for the platform (model resolution and fallback, PHI mode, metering), so the
frameworks ask it instead. A failed call raises; the adapters report it (cascade_errors), never an
empty or mock answer.
"""
from typing import Any, Dict, List, Optional


class ServiceLLM:
    """One framework's model calls, through llm.service.llm_service."""

    framework = "agent"

    def __init__(self, cascade_order: Optional[List[str]] = None, config: Optional[Dict[str, Any]] = None):
        # cascade_order is accepted for the callers that pass one; choosing and falling back between
        # models is the LLM service's job.
        self.config = config or {}
        self.last_model: Optional[str] = None  # the model the last call used, for run metadata

    async def generate_text(self, prompt: str, system_prompt: Optional[str] = None, **kwargs) -> str:
        from llm.service import llm_service

        model = kwargs.get("model")
        response = await llm_service.generate(
            prompt,
            system_prompt=system_prompt,
            temperature=kwargs.get("temperature"),
            max_tokens=kwargs.get("max_tokens"),
            model_override=model if model not in (None, "", "default") else None,
            agent_name=self.framework,
        )
        self.last_model = response.model_used
        return response.text

    async def chat_text(self, messages: List[Dict[str, str]], **kwargs) -> str:
        system = "\n".join(m.get("content", "") for m in messages if m.get("role") == "system")
        prompt = "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}"
                           for m in messages if m.get("role") != "system")
        return await self.generate_text(prompt, system_prompt=system or None, **kwargs)
