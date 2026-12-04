"""AI Process node implementation for AI/ML processing tasks."""

import copy
import json
import logging
import re
import time
from typing import Any, Dict, List, Optional
from datetime import datetime

from ..base_node import BaseNode
from ..models import NodeConfig
from .. import capacity, content_refs
from ..template_utils import (
    resolve_templates,
    get_adapter_credentials_for_tenant,
    resolve_send_fallback_user,
)
from events.event_bus import event_bus
from adapters.registry import adapter_registry
from adapters.models import AdapterConfig, AdapterCategory, AdapterRequest
from core import ai_budget
from core.failure_counter import FailureCounter
from llm.org_keys import OrgKeyCallFailed
from core.phi_egress import (
    ALLOWLIST_SETTING,
    PHI_REFUSAL_MARKER,
    PHIEgressRefused,
    phi_allowed_providers,
    phi_mode_on,
)
from core.error_refs import log_failure


logger = logging.getLogger(__name__)


AI_USAGE_WRITE_FAILED = FailureCounter(
    "aictrlnet_ai_usage_write_failed_total", "AI step usage or audit rows that could not be written")
# The billing-period call limit fails open: a check that errors lets the call through.
AI_LIMIT_CHECK_FAILED = FailureCounter(
    "aictrlnet_ai_limit_check_failed_total", "AI step call-limit checks that errored and let the call through")


_JSON_LIKE_PREFIX = re.compile(r"^\s*[\{\[]")
_CODE_FENCE = re.compile(r"^```(?:json|JSON)?\s*\n?(.*?)\n?```\s*$", re.DOTALL)


def _once(request):
    """The step's adapter calls go through handle_request (metrics, the per-minute limit), attempted
    once (the step's fallback across adapters is the retry), and a failure raises the adapter's own
    exception, as the direct call did: the fallback and on_error's error_type read it."""
    request.max_attempts = 1
    request.raise_errors = True
    return request


def _strip_code_fence(text: str) -> str:
    m = _CODE_FENCE.match(text.strip())
    return m.group(1) if m else text


def _escape_control_chars_in_strings(text: str) -> str:
    out = []
    in_string = False
    escaped = False
    for ch in text:
        if in_string:
            if escaped:
                out.append(ch)
                escaped = False
                continue
            if ch == "\\":
                out.append(ch)
                escaped = True
                continue
            if ch == '"':
                out.append(ch)
                in_string = False
                continue
            code = ord(ch)
            if code < 0x20:
                if ch == "\n":
                    out.append("\\n")
                elif ch == "\r":
                    out.append("\\r")
                elif ch == "\t":
                    out.append("\\t")
                elif ch == "\b":
                    out.append("\\b")
                elif ch == "\f":
                    out.append("\\f")
                else:
                    out.append("\\u%04x" % code)
                continue
            out.append(ch)
        else:
            if ch == '"':
                in_string = True
            out.append(ch)
    return "".join(out)


def _try_parse_llm_json(text: Any) -> Optional[Any]:
    """Best-effort parse of LLM output into a Python object.

    LLMs frequently emit "almost-JSON" — newlines and tabs inside string
    literals instead of escape sequences, sometimes wrapped in a markdown
    code fence. We strip the fence, try strict json.loads, and on failure
    do a single repair pass that escapes raw control chars inside string
    literals. Returns None if both attempts fail or the input doesn't
    look JSON-shaped.
    """
    if not isinstance(text, str) or not text:
        return None
    candidate = _strip_code_fence(text)
    if not _JSON_LIKE_PREFIX.match(candidate):
        return None
    try:
        return json.loads(candidate)
    except (ValueError, TypeError):
        try:
            return json.loads(_escape_control_chars_in_strings(candidate))
        except (ValueError, TypeError):
            return None


# --- Narrative-style routing -------------------------------------------------
# Small Ollama models (1-3B) drift on dollar amounts inside prose even when the
# numbers are provided verbatim. For nodes whose prompt or name signals
# narrative work, we (a) prepend a verbatim-copy guardrail rendered from a
# shared template and (b) for Ollama-family adapters, upgrade the model to
# the QUALITY tier default (currently llama3.1:8b-instruct-q4_K_M).

# Narrative-task signals: prose-writing intent, not output-shape mentions.
# We deliberately exclude bare "summary"/"report" because templates often
# reference them as JSON output keys (e.g. {"summary": {...}}) without
# intending narrative work. "executive_summary" is specific to the CFO
# pattern; bare "summary" is not. We do NOT negate on "JSON only" because
# narrative-in-JSON is the normal case (executive_summary is a JSON string
# field that happens to contain prose) — drift hits the prose content, not
# the JSON structure.
_NARRATIVE_KEYWORDS = (
    "narrative",
    "commentary",
    "executive_summary",
    "executive summary",
)
_SMALL_OLLAMA_MODELS = frozenset({"llama3.2:1b", "llama3.2:3b"})
_OLLAMA_ADAPTER_IDS = frozenset({"ollama"})

# Module-level singleton — PromptTemplateLoader walks the prompts dir on init,
# so we instantiate once instead of per LLM call.
_prompt_loader = None


def _get_prompt_loader():
    global _prompt_loader
    if _prompt_loader is None:
        from services.prompt_template_loader import PromptTemplateLoader
        _prompt_loader = PromptTemplateLoader()
    return _prompt_loader


def _normalize_response_text(response) -> None:
    """In-place: ensure response.data['text'] holds the LLM content.

    Different providers return content under different keys:
      - Ollama /api/generate → data['response']
      - Ollama /api/chat     → data['message']['content']
      - OpenAI / Claude chat → data['choices'][0]['message']['content']
      - Anthropic blocks     → data['content'] = [{'type': 'text', 'text': ...}]
    Callers read response.data['text'] regardless.
    """
    if not getattr(response, "data", None):
        return
    if response.data.get("text"):
        return
    text_value: Any = ""
    # Ollama generate
    if not text_value:
        text_value = response.data.get("response", "")
    # Ollama chat: nested message.content
    if not text_value:
        msg = response.data.get("message")
        if isinstance(msg, dict):
            text_value = msg.get("content", "")
    # OpenAI / Claude chat: choices[0].message.content
    if not text_value and isinstance(response.data.get("choices"), list):
        choices = response.data["choices"]
        if choices:
            first = choices[0]
            if isinstance(first, dict):
                text_value = (first.get("message") or {}).get("content", "")
    # Anthropic content blocks (list form)
    if not text_value:
        content_field = response.data.get("content")
        if isinstance(content_field, list):
            text_value = "".join(
                b.get("text", "") for b in content_field if isinstance(b, dict)
            )
        elif isinstance(content_field, str):
            text_value = content_field
    response.data["text"] = text_value or ""


class AIProcessNode(BaseNode):
    """Node for AI/ML processing tasks.
    
    Supports various AI operations:
    - Text generation
    - Sentiment analysis
    - Classification
    - Summarization
    - Entity extraction
    - Embeddings generation
    - Translation
    - Q&A
    """
    
    async def execute(self, input_data: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
        """Execute the AI process node. Returns output dict for BaseNode.run() to wrap.

        ``on_error: "continue"`` (exactly that value): an exception in the step is
        its output, ``{"error": True, "error_type": <class name>, <output_key>: None}``,
        and the run goes on (G102). Spend and audit already recorded stay recorded.
        The AI budget cap, a PHI egress refusal and a step configuration error
        (``ContentRefConfigError``) still fail the step.
        """
        if self.config.parameters.get("on_error") != "continue":
            return await self._execute_step(input_data, context)
        try:
            return await self._execute_step(input_data, context)
        except (ai_budget.AIBudgetExceeded, PHIEgressRefused, content_refs.ContentRefConfigError):
            # A spending cap, a PHI refusal and a misconfigured step are never a soft failure.
            raise
        except Exception as e:
            logger.warning(f"AI node {self.config.id} failed ({type(e).__name__}); on_error is continue")
            output: Dict[str, Any] = {"error": True, "error_type": type(e).__name__}
            output_key = self.config.parameters.get("output_key")
            if isinstance(output_key, str) and output_key.strip():
                output[output_key.strip()] = None
            return output

    async def _execute_step(self, input_data: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
        # Get AI processing parameters
        ai_task = self.config.parameters.get("ai_task", "generate")
        # UI saves as "adapter", setup scripts use "adapter_id", industry
        # templates use "adapter_type" — accept all three
        adapter_id = (
            self.config.parameters.get("adapter_id")
            or self.config.parameters.get("adapter")
            or self.config.parameters.get("adapter_type")
        )

        # The run's tenant: set by the workflow runtime on every node's context.
        # The request contextvar is unset in scheduler- and trigger-started runs.
        tenant_id: Optional[str] = context.get("tenant_id")
        if not tenant_id:
            from core.tenant_context import get_current_tenant_id
            tenant_id = get_current_tenant_id()
        self._org_llm_settings_cache = None
        self._resolved_adapter_id = None
        self._ai_credential_id = None
        self._ai_agent_id = None

        # Content by reference: the step's text and images come from a resolver and
        # its output goes to a sink, so neither enters run history. A step of a
        # `phi: true` workflow under PHI mode must use it.
        if self.config.parameters.get("input_ref") is not None:
            if ai_task != "custom":
                raise content_refs.ContentRefConfigError(
                    f"input_ref is supported only for ai_task 'custom'; this step's ai_task is '{ai_task}'"
                )
            if self.config.parameters.get("output_sink") is None:
                raise content_refs.ContentRefConfigError(
                    "A step with input_ref needs an output_sink: its output must not be kept in run history"
                )
            content_refs.check_registered(
                self.config.parameters["input_ref"], self.config.parameters["output_sink"]
            )
            if not tenant_id:
                raise content_refs.ContentRefConfigError("Content by reference needs the run's tenant; none is set")
        elif context.get("workflow_phi") and phi_mode_on():
            raise PHIEgressRefused(
                f"{PHI_REFUSAL_MARKER} Refusing inline content in a step of a PHI workflow: it "
                f"would be kept in run history. Required: pass the content by reference with "
                f"'input_ref' and 'output_sink'."
            )

        # A step that names an agent and no model of its own runs on the agent's model, through
        # that model's provider's adapter, and pays with the agent's own credential when an
        # administrator set one (one that can't pay fails the step). A step's own model wins.
        agent_model, agent_key = await self._agent_route(tenant_id)
        if agent_model:
            from llm.model_selection import get_provider_from_model
            from llm.org_llm_settings import org_key_adapter

            agent_provider = get_provider_from_model(agent_model).value
            adapter_id = org_key_adapter(agent_provider) or agent_provider

        if not adapter_id:
            # Try org-level LLM settings before falling back to system default
            adapter_id = await self._resolve_org_adapter(tenant_id)

        if not adapter_id:
            # No org setting — use system default LLM
            adapter_id = await self._auto_select_adapter(ai_task)

        # Trial restriction: override node-specific adapter to system default. An agent's own
        # credential is the tenant's own key, so it is never overridden.
        if not agent_key:
            chosen_adapter = adapter_id
            adapter_id = await self._enforce_trial_restriction(adapter_id, tenant_id)
            if adapter_id != chosen_adapter:
                agent_model = None  # the system adapter runs its own default, not the agent's model

        # Local test gates: every AI node answers from the script (llm/scripted.py).
        from llm.scripted import scripted_mode
        if scripted_mode():
            from adapters.implementations.ai.scripted_adapter import ScriptedAdapter
            if not adapter_registry.get_adapter_class("scripted"):
                adapter_registry.register_adapter_class("scripted", ScriptedAdapter, AdapterCategory.AI)
            adapter_id = "scripted"

        # Check LLM usage limits before calling (Business+ only)
        await self._check_llm_limits(tenant_id)

        # Get AI adapter class from registry
        adapter_class = adapter_registry.get_adapter_class(adapter_id)
        if not adapter_class:
            raise ValueError(f"AI adapter {adapter_id} not found")

        # Look up UI-configured credentials for this adapter, scoped to the
        # executing org (B2 tiered model): tenant key -> shared/free-tier key
        # -> adapter env fallback. The tenant-aware getter matches a NULL
        # (shared) row explicitly and never returns another tenant's row, so
        # one org's LLM key can't leak to another. context["tenant_id"] is
        # threaded into every node by the workflow runtime.
        if agent_key:
            credentials = {"api_key": agent_key}
        else:
            credentials = await get_adapter_credentials_for_tenant(
                adapter_id, tenant_id, resolve_send_fallback_user(context)
            ) or {}

        # Create adapter instance with proper config + credentials.
        # Propagate the node's "timeout" so long generations (e.g. large
        # parse/synthesis prompts) aren't killed by the adapter's short
        # default. Defaults to 300s — the lenient value adapters already
        # intend for local models — instead of the 60s AdapterConfig default.
        # Clamp to a 1800s ceiling: many auto-generated system templates carry
        # garbage timeout values (e.g. 19800s ≈ 5.5h); without a cap a stalled
        # LLM call would hang the workflow for hours. 1800s is generous for the
        # heaviest legitimate parse on a slow local model while bounding the tail.
        try:
            node_timeout = int(self.config.parameters.get("timeout", 300))
        except (TypeError, ValueError):
            node_timeout = 300
        node_timeout = max(1, min(node_timeout, 1800))
        adapter_config = AdapterConfig(
            name=adapter_id,
            category=AdapterCategory.AI,
            version="1.0.0",
            description=f"AI adapter for {ai_task}",
            api_key=credentials.get("api_key"),
            credentials=credentials,
            timeout_seconds=node_timeout,
        )
        adapter = adapter_class(adapter_config)
        await adapter.start()
        # The tenant's own credential pays for the call; else the platform does (G109).
        from nodes.template_utils import tenant_has_own_adapter_credentials
        own_credentials = bool(credentials) and (
            bool(agent_key) or await tenant_has_own_adapter_credentials(adapter_id, tenant_id))
        self._meter_adapter_calls(adapter, adapter_id, tenant_id=tenant_id,
                                  paid_by="agent" if agent_key else "org" if own_credentials else "platform")

        # Build template context: input_data keys available both at top level
        # and under "input_data" prefix so {{key}} and {{input_data.key}} work.
        tmpl_ctx = {"input_data": input_data, **input_data}

        # Resolve templates in parameters that may contain {{...}} placeholders
        # into a per-execution copy: the node config is never written, so a node
        # reused across executions re-resolves its placeholders each time.
        # {{env.X}} stays unresolved: these parameters become the text sent to the
        # model, and an environment value there (a secret) would leave with it.
        params: Dict[str, Any] = resolve_templates(
            copy.deepcopy(dict(self.config.parameters)), tmpl_ctx, allow_env=False
        )
        # Lets _maybe_upgrade_model_for_narrative decide whether narrative routing
        # (model upgrade) applies. Only Ollama-family adapters get upgraded.
        params["_resolved_adapter_id"] = adapter_id
        self._resolved_adapter_id = adapter_id
        # The run's tenant, for lookups made on the step's behalf (the persona).
        params["_tenant_id"] = tenant_id
        if agent_model:
            params["model"] = agent_model
        # A step of a workflow marked `phi: true` sends a PHI-pipeline request: its
        # temperature is the step's own (no default stands in, so the adapter refuses
        # a step that sets none) and a JSON-schema response_format is passed through.
        # Other steps send exactly what they did before.
        if context.get("workflow_phi"):
            response_format = params.get("response_format")
            params["_adapter_request_flags"] = {
                "phi_pipeline": True,
                "temperature": params.get("temperature"),
                "response_format": response_format if isinstance(response_format, dict) else None,
            }
        # A step's explicit `think` (a reasoning model's thinking pass on or off)
        # reaches the request; a step that sets none leaves the provider default.
        if isinstance(params.get("think"), bool):
            params["_adapter_request_flags"] = {**(params.get("_adapter_request_flags") or {}),
                                                "think": params["think"]}
        await self._load_org_llm_settings(tenant_id)

        # Track wall time across the LLM call so the audit row + metering
        # can record response_time. Started just before the adapter dispatch
        # so we measure the model's latency, not setup overhead.
        _llm_started_at = time.monotonic()
        _llm_status = "success"
        _llm_error: Optional[str] = None

        # Process based on task type
        try:
            if ai_task == "generate":
                output_data = await self._process_generation(adapter, input_data, params)
            elif ai_task == "sentiment":
                output_data = await self._process_sentiment(adapter, input_data, params)
            elif ai_task == "classify":
                output_data = await self._process_classification(adapter, input_data, params)
            elif ai_task == "summarize":
                output_data = await self._process_summarization(adapter, input_data, params)
            elif ai_task == "extract_entities":
                output_data = await self._process_entity_extraction(adapter, input_data, params)
            elif ai_task == "embeddings":
                output_data = await self._process_embeddings(adapter, input_data, params)
            elif ai_task == "translate":
                output_data = await self._process_translation(adapter, input_data, params)
            elif ai_task == "qa":
                output_data = await self._process_qa(adapter, input_data, params)
            elif ai_task == "custom":
                output_data = await self._process_custom(
                    adapter, input_data, params, tenant_id=tenant_id, context=context
                )
            else:
                raise ValueError(f"Unsupported AI task: {ai_task}")
        except Exception as exc:
            # A call that was made still cost money, though the step failed after it, and a
            # failed call is metered and audited like one that answered.
            error = f"{type(exc).__name__}: {exc}"[:1000]
            spend = await self._record_ai_spend(tenant_id) or 0.0
            await self._record_ai_usage(
                adapter_id=adapter_id, ai_task=ai_task, output_data={}, context=context,
                tenant_id=tenant_id, cost_usd=spend, status="error", error=error)
            await self._audit_llm_call(
                adapter_id=adapter_id, ai_task=ai_task, output_data={}, context=context,
                tenant_id=tenant_id, response_time_s=time.monotonic() - _llm_started_at,
                status="error", error_message=error)
            raise

        logger.debug(f"AI node {self.config.id} output keys: {list(output_data.keys())}, task={ai_task}")

        spend = await self._record_ai_spend(tenant_id) or 0.0
        await self._record_ai_usage(
            adapter_id=adapter_id, ai_task=ai_task, output_data=output_data, context=context,
            tenant_id=tenant_id, cost_usd=spend, status=_llm_status, error=_llm_error)

        # Usage counters for plan limits (Business+ only)
        await self._track_llm_call(adapter_id, ai_task, output_data, tenant_id)

        # AI Governance audit log entry — every LLM invocation gets a row in
        # ai_audit_logs so /ai-governance?tab=audit-logs reflects what
        # actually ran. Business-only; no-ops when Business model isn't
        # importable (Community-standalone edition).
        await self._audit_llm_call(
            adapter_id=adapter_id,
            ai_task=ai_task,
            output_data=output_data,
            context=context,
            tenant_id=tenant_id,
            response_time_s=time.monotonic() - _llm_started_at,
            status=_llm_status,
            error_message=_llm_error,
        )

        # Publish completion event
        await event_bus.publish(
            "node.executed",
            {
                "node_id": self.config.id,
                "node_type": "aiProcess",
                "ai_task": ai_task,
                "adapter_id": adapter_id
            }
        )

        # ``output_key``: the step's whole output under one key, as the adapter step's
        # output_key does. The run's data accumulates ({**input, **output}), and a JSON
        # answer's top-level fields are copied onto the output, so without it a model's
        # answer could overwrite anything an earlier step put in the run.
        output_key = params.get("output_key")
        if isinstance(output_key, str) and output_key.strip():
            return {output_key.strip(): output_data}
        return output_data
    
    async def _resolve_org_adapter(self, tenant_id: Optional[str]) -> Optional[str]:
        """Check org-level LLM settings for a preferred adapter.

        Returns adapter registry key if the org has configured a preferred
        provider and it's available, otherwise None.
        """
        try:
            from core.database import get_session_maker, bind_session_tenant
            from llm.org_llm_settings import get_org_llm_settings

            async with get_session_maker()() as db:
                if tenant_id:
                    bind_session_tenant(db, tenant_id)
                settings = await get_org_llm_settings(tenant_id, db)

            if not settings or not settings.preferred_provider:
                return None

            # In trial mode, skip org settings — use system default
            if settings.trial_mode and not settings.has_own_key():
                return None

            # Canonical provider->adapter routing lives in tier_resolver
            from llm.tier_resolver import PROVIDER_TO_ADAPTER, normalize_provider

            available = list(adapter_registry.get_available_adapter_classes().keys())
            preferred = normalize_provider(settings.preferred_provider)
            candidates = PROVIDER_TO_ADAPTER.get(
                preferred,
                [preferred, "llm-service"]
            )
            for c in candidates:
                if c in available:
                    logger.info(f"Using org-level adapter '{c}' (provider: {settings.preferred_provider})")
                    return c

            return None
        except Exception as e:
            log_failure(logger, "Org adapter resolution failed (using system default)", e, logging.DEBUG)
            return None

    async def _load_org_llm_settings(self, tenant_id: Optional[str]):
        """Load org LLM settings once per node execution (same source as _resolve_org_adapter)."""
        if getattr(self, "_org_llm_settings_cache", None) is not None:
            return self._org_llm_settings_cache
        try:
            from core.database import get_session_maker, bind_session_tenant
            from llm.org_llm_settings import get_org_llm_settings

            async with get_session_maker()() as db:
                if tenant_id:
                    bind_session_tenant(db, tenant_id)
                self._org_llm_settings_cache = await get_org_llm_settings(tenant_id, db)
        except Exception as e:
            log_failure(logger, "Org LLM settings unavailable for default-model resolution", e, logging.DEBUG)
            self._org_llm_settings_cache = None
        return self._org_llm_settings_cache

    async def _resolve_default_model(self) -> str:
        """Default model when the node sets none: org preferred (trial-gated) → env default,
        kept only if the step's adapter serves it (else that provider's own default)."""
        from llm.tier_resolver import model_for_adapter, resolve_model

        resolution = resolve_model(org_settings=getattr(self, "_org_llm_settings_cache", None))
        adapter_id = getattr(self, "_resolved_adapter_id", None)
        model = model_for_adapter(adapter_id, resolution.model)
        if model != resolution.model:
            logger.info(
                f"aiProcess default model: {model} (adapter {adapter_id} does not serve "
                f"{resolution.model}, source={resolution.source})"
            )
        else:
            logger.info(f"aiProcess default model: {model} (source={resolution.source})")
        return model

    async def _enforce_trial_restriction(self, adapter_id: str, tenant_id: Optional[str]) -> str:
        """In trial mode, override node-specific adapters to system default.

        Trial tenants use the system default LLM (Bodaty pays). Node-level
        adapter overrides (e.g. adapter_type: "openai") are ignored to prevent
        cost leakage. After BYOK, node-level selection is honored. A local
        provider (Ollama, vLLM, llama.cpp) costs nothing to call, so a node
        that names one keeps it.

        The local match is by provider name, not by where the adapter points:
        an operator who configures a vllm/ollama adapter at a remote host has
        it kept too (the operator's choice; the PHI egress guard still checks
        the URL on its own). On a cloud trial with no local model running, a
        node that names a local provider now fails rather than quietly using
        the cloud default; among the system templates only document-read
        names one, and it is dark unless DOCUMENT_INTAKE_ENABLED.
        """
        from core.phi_egress import LOCAL_PROVIDERS

        if adapter_id in LOCAL_PROVIDERS:
            return adapter_id
        from core.config import get_deployment_type
        if get_deployment_type() == "cloud" and adapter_id != "llm-service":
            # On hosted a cloud adapter runs on the platform's credentials unless the tenant
            # saved its own key for it, and an organisation's trial flag is self-service, so
            # it decides nothing here. Without the tenant's own key the step goes to the
            # system adapter, whose calls run only what the platform pays for
            # (llm.tier_resolver.platform_allowed_model).
            from nodes.template_utils import tenant_has_own_adapter_credentials
            if await tenant_has_own_adapter_credentials(adapter_id, tenant_id):
                return adapter_id
            system_adapter = await self._auto_select_adapter("generate")
            if adapter_id != system_adapter:
                logger.info(
                    f"Hosted: overriding node adapter '{adapter_id}' with system default "
                    f"'{system_adapter}' (no credentials of the tenant's own)"
                )
            return system_adapter
        try:
            from core.database import get_session_maker, bind_session_tenant
            from llm.org_llm_settings import get_org_llm_settings

            async with get_session_maker()() as db:
                if tenant_id:
                    bind_session_tenant(db, tenant_id)
                settings = await get_org_llm_settings(tenant_id, db)

            if not settings or not settings.trial_mode:
                return adapter_id  # Not in trial — honor node selection

            if settings.has_own_key():
                return adapter_id  # Has own key — honor node selection

            # In trial without own key — force system default
            system_adapter = await self._auto_select_adapter("generate")
            if adapter_id != system_adapter:
                logger.info(
                    f"Trial restriction: overriding node adapter '{adapter_id}' "
                    f"with system default '{system_adapter}'"
                )
                return system_adapter
            return adapter_id
        except Exception as e:
            log_failure(logger, "Trial restriction check skipped", e, logging.DEBUG)
            return adapter_id

    async def _check_llm_limits(self, tenant_id: Optional[str]) -> None:
        """Check LLM usage limits before making a call.

        The tenant's daily AI budget (core/ai_budget.py) is checked in every edition
        and fails closed. The billing-period call limit is only enforced when Business
        edition metering is available; Community edition skips it silently.
        """
        if tenant_id:
            await ai_budget.check_budget(tenant_id)
        try:
            from core.database import get_session_maker, bind_session_tenant
            from aictrlnet_business.services.usage_metering import (
                UsageMeteringService, UsageLimitEnforcer
            )

            async with get_session_maker()() as db:
                if tenant_id:
                    bind_session_tenant(db, tenant_id)
                metering = UsageMeteringService(db)
                enforcer = UsageLimitEnforcer(metering)

                allowed = await enforcer.check_and_enforce(tenant_id, "llm_calls")
                if not allowed:
                    raise ValueError(
                        "LLM call limit exceeded for this billing period. "
                        "Configure your own API key in Settings > AI Model Configuration "
                        "to continue using AI features."
                    )

                # Emit 80% warning
                limit_check = await metering.check_usage_limits(tenant_id, "llm_calls")
                pct = limit_check.get("percentage_used", 0)
                if pct >= 80:
                    await event_bus.publish(
                        "llm.usage_warning",
                        {
                            "tenant_id": tenant_id,
                            "percentage_used": pct,
                            "current_usage": limit_check.get("current_usage", 0),
                            "limit": limit_check.get("limit", 0),
                            "message": (
                                f"You've used {pct:.0f}% of your trial AI calls. "
                                "Configure your own API key in settings to keep "
                                "workflows running."
                            ),
                        }
                    )
        except ImportError:
            pass  # Community edition — no metering
        except ValueError:
            raise  # Re-raise limit exceeded
        except Exception as e:
            AI_LIMIT_CHECK_FAILED.inc()
            log_failure(logger, f"AI call limit check for tenant {tenant_id} (call allowed)", e, logging.WARNING)

    async def _track_llm_call(
        self, adapter_id: str, ai_task: str, output_data: Dict[str, Any],
        tenant_id: Optional[str],
    ) -> None:
        """Update the usage counters that plan limits read (Business edition only).

        Counts aggregate llm_calls, per-provider calls (e.g. llm_ollama) and per-provider
        tokens. These live in Redis and are skipped without it; the call's record is its
        ai_cost_tracking row (_record_ai_usage).
        """
        try:
            from core.database import get_session_maker, bind_session_tenant
            from aictrlnet_business.services.usage_metering import UsageMeteringService
        except ImportError:
            return  # Community edition — no plan-limit counters
        try:
            usage = output_data.get("usage", {})
            total_tokens = usage.get("total_tokens", 0)

            async with get_session_maker()() as db:
                if tenant_id:
                    bind_session_tenant(db, tenant_id)
                metering = UsageMeteringService(db)
                await metering.track_usage(tenant_id, "llm_calls", 1)
                await metering.track_usage(tenant_id, f"llm_{adapter_id}", 1)
                if total_tokens:
                    await metering.track_usage(tenant_id, f"llm_tokens_{adapter_id}", total_tokens)
        except Exception as e:
            log_failure(logger, f"AI step usage counters update for tenant {tenant_id}", e, logging.WARNING)

    async def _record_ai_usage(
        self,
        *,
        adapter_id: str,
        ai_task: str,
        output_data: Dict[str, Any],
        context: Dict[str, Any],
        tenant_id: Optional[str],
        cost_usd: float,
        status: str,
        error: Optional[str],
    ) -> None:
        """Write the call's ai_cost_tracking row: tenant, model, tokens, cost, run and step.

        Written on success and on failure; the AI governance cost views read it. Business
        edition only (the model lives there). A write that fails is logged at warning and
        counted, and never fails the step.
        """
        try:
            from core.database import get_session_maker, bind_session_tenant
            from aictrlnet_business.models import ai_governance_complete as governance
        except ImportError:
            return  # Community edition — no cost tracking table
        try:
            usage = output_data.get("usage") or {}
            row = governance.AICostTracking(
                **({"tenant_id": tenant_id} if tenant_id else {}),
                model_id=str(output_data.get("model") or adapter_id),
                user_id=context.get("user_id"),
                workflow_id=context.get("workflow_definition_id") or context.get("workflow_id"),
                tokens_used=int(usage.get("total_tokens") or 0),
                cost=float(cost_usd or 0.0),
                currency="USD",
                resource_metadata={
                    "source": "ai_step",
                    "paid_by": getattr(self, "_ai_paid_by", "platform"),
                    "credential_id": getattr(self, "_ai_credential_id", None),
                    "agent_id": getattr(self, "_ai_agent_id", None) or self.config.parameters.get("agent_id"),
                    "status": status,
                    "error": error,
                    "ai_task": ai_task,
                    "adapter_id": adapter_id,
                    "node_id": self.config.id,
                    "execution_id": context.get("workflow_instance_id"),
                    "prompt_tokens": usage.get("prompt_tokens"),
                    "completion_tokens": usage.get("completion_tokens"),
                },
            )
            async with get_session_maker()() as db:
                if tenant_id:
                    bind_session_tenant(db, tenant_id)
                db.add(row)
                await db.commit()
        except Exception as e:
            AI_USAGE_WRITE_FAILED.inc()
            log_failure(logger, f"AI usage row write for tenant {tenant_id}, step {self.config.id}", e, logging.WARNING)

    def _meter_adapter_calls(self, adapter: Any, adapter_id: str, tenant_id: Optional[str] = None,
                             paid_by: str = "platform") -> None:
        """Add each model call's cost (core/ai_budget.call_cost_usd) to this step's spend, as paid
        by the platform or by the organisation's own key, and put the run's tenant in each request's
        context (the llm-service bridge reads it so the tenant's own key pays).

        ``paid_by`` is who pays when the adapter doesn't say; the bridge reports it per call."""
        self._ai_spend_usd = 0.0     # paid by the platform: counts against the daily AI budget
        self._org_spend_usd = 0.0    # paid by the tenant's own key (org or agent): recorded, not budgeted
        self._paid_by_default = paid_by
        execute = adapter.execute

        async def metered_execute(request):
            context = getattr(request, "context", None)
            if tenant_id and isinstance(context, dict):
                context.setdefault("tenant_id", tenant_id)
            response = await execute(request)
            cost = ai_budget.call_cost_usd(adapter_id, request, response)
            payer = (getattr(response, "metadata", None) or {}).get("paid_by") or paid_by
            if payer in ("org", "agent"):  # the tenant's own key: recorded, not budgeted
                self._org_spend_usd += cost
            else:
                self._ai_spend_usd += cost
            return response

        adapter.execute = metered_execute

    async def _record_ai_spend(self, tenant_id: Optional[str]) -> float:
        """Record this step's platform-paid AI spend against a tenant with a daily budget, once.
        Spend on the organisation's own key isn't budgeted (the budget caps what the platform pays).

        Returns the step's whole spend, for the call's usage row, and sets ``_ai_paid_by``.
        """
        spend, self._ai_spend_usd = getattr(self, "_ai_spend_usd", 0.0), 0.0
        org_spend, self._org_spend_usd = getattr(self, "_org_spend_usd", 0.0), 0.0
        if org_spend > 0:
            own = "agent" if getattr(self, "_paid_by_default", None) == "agent" else "org"
            self._ai_paid_by = "mixed" if spend > 0 else own
        elif spend > 0:
            self._ai_paid_by = "platform"
        else:
            self._ai_paid_by = getattr(self, "_paid_by_default", "platform")
        if not tenant_id or spend <= 0:
            return spend + org_spend
        try:
            budgeted = await ai_budget.daily_budget_usd(tenant_id) is not None
        except ai_budget.CounterUnavailable:
            budgeted = True  # unknown: record it; a failed record blocks only a tenant known to have a budget
        if budgeted:
            await ai_budget.record_spend(tenant_id, spend)
        return spend + org_spend

    async def _audit_llm_call(
        self,
        *,
        adapter_id: str,
        ai_task: str,
        output_data: Dict[str, Any],
        context: Dict[str, Any],
        tenant_id: Optional[str],
        response_time_s: float,
        status: str,
        error_message: Optional[str],
    ) -> None:
        """Write one ai_audit_logs row per LLM invocation.

        Powers the Audit Logs tab on /ai-governance. Business-only —
        AIAuditLog lives in aictrlnet_business; this no-ops when the
        model isn't importable (Community-standalone edition) or when
        the write fails. Never raises into the workflow.
        """
        if not tenant_id:
            AI_USAGE_WRITE_FAILED.inc()
            logger.warning("AI audit row not written for step %s: the run has no tenant", self.config.id)
            return
        try:
            from core.database import get_session_maker, bind_session_tenant
            from aictrlnet_business.models.ai_governance_complete import AIAuditLog

            usage = output_data.get("usage") or {}
            tokens_used = usage.get("total_tokens") or 0
            model_name = output_data.get("model") or adapter_id

            row = AIAuditLog(
                tenant_id=tenant_id,
                action="model_invoked",
                model_id=str(model_name) if model_name else None,
                user_id=context.get("user_id"),
                # A run's step context names the run as workflow_id (base_node); the row
                # records the definition there and the run in details.
                workflow_id=context.get("workflow_definition_id") or context.get("workflow_id"),
                task_id=self.config.id,
                tokens_used=tokens_used or None,
                response_time=response_time_s,
                status=status,
                error_message=error_message,
                details={
                    "ai_task": ai_task,
                    "adapter_id": adapter_id,
                    "execution_id": context.get("workflow_instance_id"),
                    "node_name": self.config.name,
                    "prompt_tokens": usage.get("prompt_tokens"),
                    "completion_tokens": usage.get("completion_tokens"),
                },
            )

            async with get_session_maker()() as db:
                if tenant_id:
                    bind_session_tenant(db, tenant_id)
                db.add(row)
                await db.commit()
        except ImportError:
            pass  # Community edition — no AI audit logging
        except Exception as e:
            AI_USAGE_WRITE_FAILED.inc()
            log_failure(logger, f"AI audit row write for tenant {tenant_id}, step {self.config.id}", e, logging.WARNING)

    async def _auto_select_adapter(self, ai_task: str) -> str:
        """Auto-select adapter using the system default LLM provider.

        Resolution order:
        1. Map DEFAULT_LLM_MODEL to its provider (ollama, vertex_ai, etc.)
        2. Find a matching adapter in the registry
        3. Fall back to llm-service (bridges to the LLM service which has all providers)
        4. Fall back to any available AI adapter
        """
        from llm.tier_resolver import PROVIDER_TO_ADAPTER, get_environment_default_provider

        available = list(adapter_registry.get_available_adapter_classes().keys())
        if not available:
            raise ValueError("No AI adapters available")

        # R-04: under PHI mode a registry class is eligible only if it can
        # serve an allowlisted provider, or declares none (the llm-service
        # bridge, guarded transitively). Filtering by CLASS rather than by
        # registry name matters: the Business factory registers aliases such
        # as 'azure', 'alibaba' and 'gcp-vertex'. Every class is registered at
        # boot regardless of PHI mode, so this filter is load-bearing.
        if phi_mode_on():
            allowed = phi_allowed_providers()
            if not allowed:
                # Nothing can serve. Refuse here rather than let the bridge
                # (which declares no providers) be selected and fail on its
                # health check with a connection error that hides the reason.
                raise PHIEgressRefused(
                    f"{PHI_REFUSAL_MARKER} {ALLOWLIST_SETTING} is empty: this "
                    f"deployment sends protected health information to no model "
                    f"provider. Required: allowlist a provider this deployment "
                    f"serves (e.g. vllm, ollama) before running model nodes."
                )
            available = [
                name for name in available
                if not getattr(adapter_registry.get_adapter_class(name), "PHI_PROVIDERS", frozenset())
                or getattr(adapter_registry.get_adapter_class(name), "PHI_PROVIDERS", frozenset()) & allowed
            ]

        provider = get_environment_default_provider()
        candidates = PROVIDER_TO_ADAPTER.get(provider, [provider, "llm-service"])

        for candidate in candidates:
            if candidate in available:
                logger.info(f"Auto-selected adapter '{candidate}' (system default provider: {provider})")
                return candidate

        # Fallback: cost-preference order
        for fb in ["ollama", "llm-service", "openai", "claude", "deepseek", "huggingface"]:
            if fb in available:
                logger.info(f"Auto-selected fallback adapter '{fb}'")
                return fb

        if phi_mode_on():
            # R-04: "whatever is registered first" is not an answer for PHI.
            raise PHIEgressRefused(
                f"{PHI_REFUSAL_MARKER} No registered model adapter can serve an "
                f"allowlisted provider (system default provider '{provider}'; "
                f"{ALLOWLIST_SETTING} currently: "
                f"{', '.join(sorted(phi_allowed_providers())) or '<empty>'}). "
                f"Required: allowlist a provider this deployment serves, or set "
                f"the node's adapter explicitly to one."
            )

        return available[0]
    
    @staticmethod
    def _usage_and_model(response: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        """The token usage and model a step's output reports, which its audit row and metering
        read: the response's own, else its token count and the model the step asked for."""
        data = response.data or {}
        tokens = getattr(response, "tokens_used", None)
        return {
            "usage": data.get("usage") or ({"total_tokens": tokens} if tokens else {}),
            "model": data.get("model") or params.get("model"),
        }

    @staticmethod
    def _registers(adapter: Any, capability: str) -> bool:
        """Whether the adapter registers this capability; True when it can't say."""
        try:
            return capability in {cap.name for cap in adapter.get_capabilities()}
        except Exception:
            return True

    @staticmethod
    def _request_flags(params: Dict[str, Any]) -> Dict[str, Any]:
        return params.get("_adapter_request_flags") or {}

    async def _call_adapter(
        self, adapter: Any, capability: str, parameters: dict, request_flags: Optional[Dict[str, Any]] = None
    ) -> "AdapterResponse":
        """Call adapter with fallback from generic capabilities to chat."""
        from adapters.models import AdapterRequest

        request_flags = request_flags or {}
        # Ensure a model is always set — adapters like Ollama require it
        if not parameters.get("model"):
            parameters["model"] = await self._resolve_default_model()

        # R-09: an image or PHI-pipeline call that fails must fail; a text-only
        # chat retry would drop the image and come back with model-invented text.
        no_text_retry = bool(request_flags.get("phi_pipeline") or request_flags.get("images"))
        # An adapter that registers no such capability (vLLM has no `generate`) is asked for its
        # chat capability straight away: asking first only fails, warns and retries every call.
        if no_text_retry or self._registers(adapter, capability):
            request = AdapterRequest(capability=capability, parameters=parameters, **request_flags)
            try:
                response = await adapter.handle_request(_once(request))
                if response.status != "error":
                    _normalize_response_text(response)
                    return response
                if no_text_retry:
                    logger.warning(
                        f"Adapter capability '{capability}' returned error status "
                        f"({getattr(response, 'error_code', None)}); not retried"
                    )
                    return response
                logger.warning(
                    f"Adapter capability '{capability}' returned error status "
                    f"({getattr(response, 'error', None)}); retrying as chat"
                )
            except PHIEgressRefused:
                raise  # R-04: the chat retry would be a second egress attempt
            except OrgKeyCallFailed:
                raise  # G109: the organisation's own key failed; a retry would only fail again
            except Exception as primary_error:
                if no_text_retry:
                    logger.warning(
                        f"Adapter capability '{capability}' failed ({type(primary_error).__name__}); not retried"
                    )
                    raise
                logger.warning(
                    f"Adapter capability '{capability}' failed "
                    f"({type(primary_error).__name__}); retrying as chat"
                )

        # Fallback: retry as the chat-style capability this adapter registers
        # (chat_completion for Claude/OpenAI/Azure, chat for Ollama/Gemini/Cohere)
        from llm.generation import resolve_chat_capability

        prompt = parameters.get("prompt") or parameters.get("text", "")
        messages = [{"role": "user", "content": prompt}]
        chat_request = AdapterRequest(
            capability=resolve_chat_capability(adapter),
            parameters={
                "messages": messages,
                "model": parameters.get("model"),
                "max_tokens": parameters.get("max_tokens", 1000),
                "temperature": parameters.get("temperature", 0.7),
                **({"effort": parameters["effort"]} if parameters.get("effort") else {}),
            },
            **request_flags,
        )
        response = await adapter.handle_request(_once(chat_request))
        if response.status != "error":
            _normalize_response_text(response)
        return response

    async def _find_agent(self, tenant_id: Optional[str], agent_id: Any, agent_name: Any):
        """The agent a step names (``agent_id``, else ``agent`` by name) in the run's tenant, on a
        session bound to it, or None. An agent of another tenant (or the request's, for a scheduled
        run) is never this step's. A run with no tenant names no agent."""
        if not tenant_id or not (agent_id or agent_name):
            return None
        # Cross-edition import — Business model. Silently skip if unavailable.
        try:
            import sys
            if '/workspace/editions/business/src' not in sys.path:
                sys.path.insert(0, '/workspace/editions/business/src')
            from aictrlnet_business.models.enhanced_agent import EnhancedAgent
            from sqlalchemy import select as _select
        except Exception:
            return None
        try:
            from core.database import bind_session_tenant, get_session_maker

            async with get_session_maker()() as db:
                bind_session_tenant(db, tenant_id)
                stmt = _select(EnhancedAgent).where(EnhancedAgent.tenant_id == tenant_id)
                if agent_id:
                    stmt = stmt.where(EnhancedAgent.id == agent_id)
                else:
                    stmt = stmt.where(EnhancedAgent.name == agent_name)
                result = await db.execute(stmt.limit(1))
                return result.unique().scalars().first()
        except Exception as e:
            log_failure(logger, f"Agent lookup failed for node {self.config.id}", e, logging.DEBUG)
            return None

    async def _agent_route(self, tenant_id: Optional[str]):
        """(model, key) from the agent this step names, when the step sets no model of its own:
        the agent's ``ai_model`` and the key of its ``ai_credential_id`` (None when it has none).
        Raises AgentCredentialUnavailable when the credential can't pay. (None, None) otherwise.
        A templated agent reference is resolved later, for the persona only."""
        parameters = self.config.parameters
        agent_id, agent_name = parameters.get("agent_id"), parameters.get("agent")
        if parameters.get("model") or any("{{" in str(v) for v in (agent_id, agent_name) if v):
            return None, None
        agent = await self._find_agent(tenant_id, agent_id, agent_name)
        if agent is not None:
            self._ai_agent_id = str(agent.id)
        options = agent.options if agent is not None and isinstance(agent.options, dict) else {}
        model = options.get("ai_model") or None
        if not model:
            return None, None
        credential_id = options.get("ai_credential_id")
        if not credential_id:
            return model, None
        from llm.model_selection import get_provider_from_model
        from llm.org_keys import credential_api_key

        key = await credential_api_key(tenant_id, credential_id, get_provider_from_model(model).value, agent.name)
        self._ai_credential_id = str(credential_id)
        return model, key

    async def _build_agent_persona_block(self, params: Dict[str, Any]) -> Optional[str]:
        """Return a persona-context block when this node references an agent.

        Looks at NodeConfig.parameters for agent_id (UUID) or agent (name string).
        Returns a short structured block built from EnhancedAgent.identity +
        behavioral_rules, or None if no agent is referenced or Business models
        aren't available.
        """
        agent = await self._find_agent(params.get("_tenant_id"), params.get("agent_id"), params.get("agent"))
        if not agent:
            return None

        identity = agent.identity if isinstance(agent.identity, dict) else {}
        rules = agent.behavioral_rules if isinstance(agent.behavioral_rules, dict) else {}
        if not identity and not rules:
            return None

        lines = [f"## Active Agent: {agent.name}"]
        if identity.get("personality"):
            lines.append(f"- Personality: {identity['personality']}")
        if identity.get("voice"):
            lines.append(f"- Voice: {identity['voice']}")
        if identity.get("expertise_domain"):
            lines.append(f"- Expertise: {identity['expertise_domain']}")
        if identity.get("communication_style"):
            lines.append(f"- Communication style: {identity['communication_style']}")
        if rules.get("confirmation_required"):
            actions = ", ".join(str(a) for a in rules["confirmation_required"][:5])
            lines.append(f"- Requires confirmation for: {actions}")
        if rules.get("autonomous_actions"):
            actions = ", ".join(str(a) for a in rules["autonomous_actions"][:5])
            lines.append(f"- Can act autonomously on: {actions}")
        for rule in (rules.get("rules") or [])[:10]:
            lines.append(f"- Rule: {rule}")
        return "\n".join(lines) if len(lines) > 1 else None

    def _is_narrative_node(self, prompt: str) -> bool:
        """Detect narrative-style aiProcess nodes by keyword in prompt or name.

        Narrative nodes are where small-model arithmetic drift hits hardest —
        they receive precomputed numbers and just have to re-state them in
        prose. Triggering on these keywords applies the verbatim-copy
        guardrail and (for Ollama) upgrades the model to QUALITY tier.

        Keywords are specific to prose-writing intent; bare "summary"/
        "report" are excluded because they appear as JSON output keys in
        non-narrative templates.
        """
        haystack = (str(prompt or "") + " " + str(self.config.name or "")).lower()
        return any(k in haystack for k in _NARRATIVE_KEYWORDS)

    def _apply_narrative_guardrail(self, prompt: str, input_data: Dict[str, Any]) -> str:
        """Prepend a verbatim-copy guardrail block to a narrative prompt.

        Reads narrative_with_numbers.md via the shared PromptTemplateLoader
        and injects the upstream input dict as the precomputed_numbers block.
        Caps the JSON blob at 4000 chars to avoid blowing the context window
        on unexpectedly large upstream outputs.
        """
        try:
            import json as _json
            numbers_blob = _json.dumps(input_data, default=str, indent=2)[:4000]
            guardrail = _get_prompt_loader().get_section(
                "narrative_with_numbers",
                {"precomputed_numbers": numbers_blob},
            )
        except Exception as exc:
            log_failure(logger, "Narrative guardrail render", exc, logging.WARNING)
            return prompt
        if not guardrail:
            return prompt
        return f"{guardrail}\n\n{prompt}"

    def _maybe_upgrade_model_for_narrative(
        self, prompt: str, parameters: Dict[str, Any], params: Dict[str, Any]
    ) -> None:
        """In-place: route narrative nodes to QUALITY tier when no model is set.

        Triggers ONLY when:
          - The resolved adapter is Ollama-family (avoids injecting an Ollama
            model tag into an OpenAI/Claude request, which would 400-error).
          - The node prompt looks narrative.
          - The user has NOT explicitly chosen a model. Per the "by default"
            spec, an explicit `model` in node config wins; we don't second-
            guess production deployments that pin a small model for cost or
            speed reasons.
        """
        adapter_id = params.get("_resolved_adapter_id")
        if adapter_id not in _OLLAMA_ADAPTER_IDS:
            return
        if not self._is_narrative_node(prompt):
            return
        if parameters.get("model"):
            # Explicit pin — leave as-is.
            return
        try:
            from llm.tier_resolver import ModelTier, get_system_default_for_tier
            upgraded = get_system_default_for_tier(ModelTier.QUALITY)
        except Exception as exc:
            log_failure(logger, "Tier-resolver lookup (using default)", exc, logging.WARNING)
            return
        if not upgraded:
            return
        logger.info(
            "Narrative node %s — defaulting Ollama model to QUALITY tier (%s)",
            self.config.id,
            upgraded,
        )
        parameters["model"] = upgraded

    async def _process_generation(self, adapter: Any, input_data: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
        """Process text generation task."""
        prompt = (
            input_data.get("prompt")
            or params.get("prompt")
            or params.get("description")
        )
        if not prompt:
            # Synthesize a prompt from the node name and any analysis/agent fields
            # in the config. Workflow templates store rich descriptions in these.
            parts = []
            if self.config.name and self.config.name != self.config.id:
                parts.append(f"Perform the following task: {self.config.name}.")
            agent = params.get("agent")
            if agent:
                parts.append(f"You are the {agent}.")
            analysis = params.get("analysis")
            if analysis and isinstance(analysis, list):
                parts.append(f"Analyze: {', '.join(analysis)}.")
            fields = params.get("required_fields")
            if fields and isinstance(fields, list):
                parts.append(f"Return results for: {', '.join(fields)}.")
            if input_data:
                parts.append(f"Input data: {str(input_data)[:500]}")
            prompt = " ".join(parts) if parts else f"Process node: {self.config.name or self.config.id}"

        # If this node references a named agent, prepend its persona block so the
        # LLM call carries the agent's identity. Best-effort: silently skips when
        # Business edition is not present or no matching agent is registered.
        persona_block = await self._build_agent_persona_block(params)
        if persona_block:
            prompt = f"{persona_block}\n\n{prompt}"

        # Narrative-style nodes (executive_summary, by-fund commentary, board
        # narrative, etc.) get a verbatim-copy guardrail block prepended so
        # the LLM is told NOT to recompute or invent numbers. The numbers
        # come from upstream deterministic compute.
        if self._is_narrative_node(prompt):
            prompt = self._apply_narrative_guardrail(prompt, input_data)

        call_params = {
            "prompt": prompt,
            "max_tokens": params.get("max_tokens", 1000),
            "temperature": params.get("temperature", 0.7),
            "top_p": params.get("top_p", 1.0),
            "model": params.get("model"),
        }
        # Reasoning effort: the step's own, else the org's setting; sent only when set.
        effort = params.get("effort") or getattr(getattr(self, "_org_llm_settings_cache", None),
                                                 "preferred_effort", None)
        if isinstance(effort, str) and effort:
            call_params["effort"] = effort
        # For Ollama-family adapters, narrative prompts run on QUALITY tier
        # (llama3.1:8b-instruct-q4_K_M) instead of the small balanced
        # defaults that drift on dollar amounts.
        self._maybe_upgrade_model_for_narrative(prompt, call_params, params)

        response = await self._call_adapter(adapter, "generate", call_params, self._request_flags(params))

        if response.status == "error":
            raise Exception(f"Generation failed: {response.error}")

        gen_text = response.data.get("text", "")
        result = {
            "generated_text": gen_text,
            "usage": response.data.get("usage", {}),
            "model": response.data.get("model"),
        }
        # When the LLM emits JSON (most agent prompts do), also expose a
        # parsed structured form so downstream consumers (approvals UI,
        # workflow nodes) don't have to repair LLM-quirky JSON each time.
        # parsed_output is None when the text isn't JSON-shaped.
        parsed = _try_parse_llm_json(gen_text)
        if parsed is not None:
            result["parsed_output"] = parsed
            # Surface the parsed top-level keys directly on the result so that, with the
            # engine's {**input_data, **output_data} accumulation, downstream templates can
            # address them as {{proposal.subject}} / {{ap_entry.memo}} / {{classification.intent}}
            # rather than {{parsed_output.proposal.subject}}. This is what the starter
            # adapter `params`, `parameter_mapping`, and approval `description_template`
            # all assume. Never clobber the reserved result keys.
            if isinstance(parsed, dict):
                for key, value in parsed.items():
                    if key not in result:
                        result[key] = value
        self._apply_escalation_rules(result, parsed if isinstance(parsed, dict) else None, params)
        return result

    def _apply_escalation_rules(self, result: Dict[str, Any], parsed: Optional[Dict[str, Any]], params: Dict[str, Any]) -> None:
        """Deterministically enforce ``needs_human_attention`` from declarative rules.

        Starter prompts instruct the model to set needs_human_attention for
        complaints / negative sentiment / low confidence, but the flag is
        LLM-emitted and occasionally comes back false anyway. A node can declare
        ``escalation_rules`` in its parameters so the gate is computed in code —
        the model narrates, this decides. Rules only ever force the flag TO true
        (never to false), and a rule whose field is missing or malformed fires
        (fail-closed: when the contract broke, a human looks at it).

        Rule shapes:
          {"field": "classification.sentiment", "in": ["negative"], "reason": "..."}
          {"field": "classification.confidence", "lt": 0.7, "reason": "..."}
        Operators: ``in`` (case-insensitive membership), ``lt`` / ``gt`` (numeric;
        bounds may arrive as strings via {{params.*}} substitution).
        """
        rules = params.get("escalation_rules")
        if not rules or not isinstance(rules, list):
            return

        def _lookup(path: str) -> Any:
            current: Any = parsed
            for part in str(path).split("."):
                if isinstance(current, dict) and part in current:
                    current = current[part]
                else:
                    return None
            return current

        reasons: List[str] = []
        if parsed is None:
            reasons.append("AI output was not valid JSON — routing to a human")
        else:
            for rule in rules:
                if not isinstance(rule, dict) or "field" not in rule:
                    continue
                value = _lookup(rule["field"])
                reason = rule.get("reason") or f"'{rule['field']}' triggered escalation"
                if "in" in rule:
                    allowed = rule["in"] if isinstance(rule["in"], list) else [rule["in"]]
                    if value is None:
                        reasons.append(f"{reason} ('{rule['field']}' missing)")
                    elif str(value).strip().lower() in {str(a).strip().lower() for a in allowed}:
                        reasons.append(reason)
                elif "lt" in rule or "gt" in rule:
                    op = "lt" if "lt" in rule else "gt"
                    try:
                        actual, bound = float(value), float(rule[op])
                    except (TypeError, ValueError):
                        reasons.append(f"{reason} ('{rule['field']}' missing or not numeric)")
                        continue
                    if (op == "lt" and actual < bound) or (op == "gt" and actual > bound):
                        reasons.append(reason)

        if not reasons or result.get("needs_human_attention"):
            return
        forced = "; ".join(reasons)
        result["needs_human_attention"] = True
        result["escalation_reason"] = forced
        result["_escalation_forced"] = True
        if isinstance(result.get("parsed_output"), dict):
            result["parsed_output"]["needs_human_attention"] = True
            result["parsed_output"]["escalation_reason"] = forced
        logger.info(f"Escalation rules forced needs_human_attention=true: {forced}")

    async def _process_sentiment(self, adapter: Any, input_data: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
        """Process sentiment analysis task."""
        text = input_data.get("text") or params.get("text")
        if not text:
            raise ValueError("Text is required for sentiment analysis")

        response = await self._call_adapter(adapter, "generate", {
            "prompt": f"Analyze the sentiment of the following text and respond with only 'positive', 'negative', or 'neutral':\n\n{text}",
            "max_tokens": 10,
            "temperature": 0,
            "model": params.get("model"),
        }, self._request_flags(params))

        if response.status == "error":
            raise Exception(f"Sentiment analysis failed: {response.error}")

        sentiment = response.data.get("text", "").strip().lower()
        return {
            "sentiment": sentiment,
            "confidence": 0.8,
            **self._usage_and_model(response, params),
        }

        # Extract classification result (unreachable but kept for native support)
        classifications = response.data.get("classifications", [])
        if classifications:
            top_class = max(classifications, key=lambda x: x.get("confidence", 0))
            return {
                "sentiment": top_class.get("label"),
                "confidence": top_class.get("confidence"),
                "scores": {c["label"]: c["confidence"] for c in classifications}
            }
        
        return {"sentiment": "neutral", "confidence": 0.5}
    
    async def _process_classification(self, adapter: Any, input_data: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
        """Process text classification task."""
        # Get text and categories
        text = input_data.get("text") or params.get("text")
        categories = input_data.get("categories") or params.get("categories")

        if not text:
            # Fall back to the resolved prompt as the text to classify
            prompt = params.get("prompt")
            if prompt:
                text = prompt
                logger.info("Classification: using resolved prompt as text input")
            else:
                raise ValueError("Text is required for classification")
        if not categories:
            raise ValueError("Categories are required for classification")
        
        # Build request
        request = AdapterRequest(
            capability="classify",
            parameters={
                "text": text,
                "categories": categories,
                "multi_label": params.get("multi_label", False),
                "model": params.get("model")
            }
        )
        
        # Most adapters don't support native "classify" — go straight to
        # generation-based classification via _call_adapter (which falls back
        # to chat_completion automatically).
        categories_str = ", ".join(categories)
        response = await self._call_adapter(adapter, "generate", {
            "prompt": f"Classify the following text into one of these categories [{categories_str}]. Respond with only the category name:\n\n{text}",
            "max_tokens": 50,
            "temperature": 0,
            "model": params.get("model"),
        }, self._request_flags(params))

        if response.status == "error":
            raise Exception(f"Classification failed: {response.error}")

        category = response.data.get("text", "").strip()
        if category:
            return {
                "category": category,
                "confidence": 0.8,
                "multi_label": False,
                **self._usage_and_model(response, params),
            }
        
        # Extract classification results
        classifications = response.data.get("classifications", [])
        if params.get("multi_label", False):
            # Return all classifications above threshold
            threshold = params.get("threshold", 0.5)
            selected = [c for c in classifications if c.get("confidence", 0) >= threshold]
            return {
                "categories": [c["label"] for c in selected],
                "scores": {c["label"]: c["confidence"] for c in classifications},
                "multi_label": True
            }
        else:
            # Return top classification
            if classifications:
                top_class = max(classifications, key=lambda x: x.get("confidence", 0))
                return {
                    "category": top_class.get("label"),
                    "confidence": top_class.get("confidence"),
                    "scores": {c["label"]: c["confidence"] for c in classifications},
                    "multi_label": False
                }
        
        return {"category": None, "confidence": 0, "multi_label": False}
    
    async def _process_summarization(self, adapter: Any, input_data: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
        """Process text summarization task."""
        # Get text to summarize
        text = input_data.get("text") or params.get("text")
        if not text:
            raise ValueError("Text is required for summarization")
        
        # Get summarization parameters
        max_length = params.get("max_length", 200)
        style = params.get("style", "concise")  # concise, detailed, bullet_points
        
        # Build prompt based on style
        if style == "bullet_points":
            prompt = f"Summarize the following text in bullet points:\n\n{text}"
        elif style == "detailed":
            prompt = f"Provide a detailed summary of the following text:\n\n{text}"
        else:
            prompt = f"Provide a concise summary of the following text in no more than {max_length} words:\n\n{text}"
        
        # Build request
        request = AdapterRequest(
            capability="summarize",
            parameters={
                "text": text,
                "max_length": max_length,
                "model": params.get("model")
            }
        )
        
        response = await self._call_adapter(adapter, "generate", {
            "prompt": prompt,
            "max_tokens": max_length * 2,
            "temperature": 0.3,
            "model": params.get("model"),
        }, self._request_flags(params))

        if response.status == "error":
            raise Exception(f"Summarization failed: {response.error}")

        return {
            "summary": response.data.get("text", ""),
            "method": "generation",
            **self._usage_and_model(response, params),
        }
    
    async def _process_entity_extraction(self, adapter: Any, input_data: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
        """Process entity extraction task."""
        # Get text to analyze
        text = input_data.get("text") or params.get("text")
        if not text:
            raise ValueError("Text is required for entity extraction")
        
        # Get entity types to extract
        entity_types = params.get("entity_types", 
            ["person", "organization", "location", "date", "email", "phone", "url"])
        
        # Build prompt for extraction
        prompt = f"""Extract the following types of entities from the text: {', '.join(entity_types)}.
        
Format the response as JSON with entity type as keys and lists of found entities as values.
        
Text: {text}"""
        
        # Build request
        request = AdapterRequest(
            capability="generate",
            parameters={
                "prompt": prompt,
                "max_tokens": 500,
                "temperature": 0,
                "model": params.get("model")
            },
            **self._request_flags(params),
        )
        
        # Execute request
        response = await adapter.handle_request(_once(request))
        
        if response.status == "error":
            raise Exception(f"Entity extraction failed: {response.error}")
        
        # Try to parse JSON response
        import json
        result_text = response.data.get("text", "")
        try:
            # Extract JSON from response
            start = result_text.find("{")
            end = result_text.rfind("}") + 1
            if start != -1 and end > start:
                entities = json.loads(result_text[start:end])
            else:
                entities = {}
        except:
            # Fallback to empty entities
            entities = {entity_type: [] for entity_type in entity_types}
        
        return {
            "entities": entities,
            "entity_count": sum(len(v) for v in entities.values()),
            **self._usage_and_model(response, params),
        }
    
    async def _process_embeddings(self, adapter: Any, input_data: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
        """Process embeddings generation task."""
        # Get text(s) to embed
        text = input_data.get("text") or params.get("text")
        texts = input_data.get("texts") or params.get("texts")
        
        if not text and not texts:
            raise ValueError("Text or texts are required for embeddings generation")
        
        # Prepare input list
        if texts:
            input_texts = texts if isinstance(texts, list) else [texts]
        else:
            input_texts = [text]
        
        # Build request
        request = AdapterRequest(
            capability="embeddings",
            parameters={
                "texts": input_texts,
                "model": params.get("model")
            }
        )
        
        # Execute request
        response = await adapter.handle_request(_once(request))
        
        if response.status == "error":
            raise Exception(f"Embeddings generation failed: {response.error}")
        
        embeddings = response.data.get("embeddings", [])
        
        return {
            "embeddings": embeddings,
            "dimensions": len(embeddings[0]) if embeddings else 0,
            "count": len(embeddings),
            **self._usage_and_model(response, params),
        }
    
    async def _process_translation(self, adapter: Any, input_data: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
        """Process text translation task."""
        # Get text to translate
        text = input_data.get("text") or params.get("text")
        if not text:
            raise ValueError("Text is required for translation")
        
        # Get languages
        source_lang = params.get("source_language", "auto")
        target_lang = params.get("target_language", "en")
        
        # Build prompt for translation
        if source_lang == "auto":
            prompt = f"Translate the following text to {target_lang}:\n\n{text}"
        else:
            prompt = f"Translate the following text from {source_lang} to {target_lang}:\n\n{text}"
        
        # Build request
        request = AdapterRequest(
            capability="generate",
            parameters={
                "prompt": prompt,
                "max_tokens": len(text) * 2,  # Rough estimate
                "temperature": 0.3,
                "model": params.get("model")
            },
            **self._request_flags(params),
        )
        
        # Execute request
        response = await adapter.handle_request(_once(request))
        
        if response.status == "error":
            raise Exception(f"Translation failed: {response.error}")
        
        return {
            "translated_text": response.data.get("text", ""),
            "source_language": source_lang,
            "target_language": target_lang,
            **self._usage_and_model(response, params),
        }
    
    async def _process_qa(self, adapter: Any, input_data: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
        """Process question answering task."""
        # Get question and context
        question = input_data.get("question") or params.get("question")
        context = input_data.get("context") or params.get("context")
        
        if not question:
            raise ValueError("Question is required for Q&A task")
        
        # Build prompt
        if context:
            prompt = f"""Based on the following context, answer the question.
            
Context: {context}
            
Question: {question}
            
Answer:"""
        else:
            prompt = question
        
        # Build request
        request = AdapterRequest(
            capability="generate",
            parameters={
                "prompt": prompt,
                "max_tokens": params.get("max_answer_length", 500),
                "temperature": 0.3,
                "model": params.get("model")
            },
            **self._request_flags(params),
        )
        
        # Execute request
        response = await adapter.handle_request(_once(request))
        
        if response.status == "error":
            raise Exception(f"Q&A failed: {response.error}")
        
        return {
            "answer": response.data.get("text", ""),
            "question": question,
            "has_context": context is not None,
            **self._usage_and_model(response, params),
        }
    
    async def _process_custom(
        self,
        adapter: Any,
        input_data: Dict[str, Any],
        params: Dict[str, Any],
        *,
        tenant_id: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Process custom AI task."""
        # Get custom capability and parameters
        capability = params.get("capability", "generate")
        if params.get("input_ref") is not None:
            return await self._process_custom_by_reference(
                adapter, capability, params, tenant_id, context or {}
            )
        request_params = copy.deepcopy(params.get("request_parameters", {}))
        
        # Merge with input data
        for key, value in input_data.items():
            if key not in request_params:
                request_params[key] = value
        
        # Build request
        request = AdapterRequest(
            capability=capability,
            parameters=request_params,
            **self._request_flags(params),
        )
        
        # Execute request
        response = await adapter.handle_request(_once(request))
        
        if response.status == "error":
            raise Exception(f"Custom AI task failed: {response.error}")
        
        return response.data

    async def _process_custom_by_reference(
        self,
        adapter: Any,
        capability: str,
        params: Dict[str, Any],
        tenant_id: Optional[str],
        context: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Run a custom task on content named by `input_ref`, write the model's
        output through `output_sink`, and return ids, counts, model, usage and
        duration only. Step input is not merged into the request, no default
        model is filled in (llama-server serves its loaded model), and a failed
        call is not retried."""
        ref_kind, ref_id = content_refs.parse_ref(params.get("input_ref"), "input_ref")
        # A reader registered with a capacity gate for this content kind is
        # used by a capped number of steps at once; the wait is not step time.
        # The content is loaded only once the slot is held, so nothing is kept
        # in memory across the wait.
        async with capacity.slot(ref_kind, params.get("_resolved_adapter_id"), tenant_id, context):
            resolved = await content_refs.resolve_input(params.get("input_ref"), tenant_id, context)

            request_params = copy.deepcopy(params.get("request_parameters") or {})
            # A step that names an agent speaks as it here too: its persona
            # (identity and rules, never content) leads the request.
            persona_block = await self._build_agent_persona_block(params)
            if persona_block:
                if isinstance(request_params.get("messages"), list):
                    request_params["messages"] = [{"role": "system", "content": persona_block},
                                                  *request_params["messages"]]
                else:
                    prompt = request_params.get("prompt")
                    request_params["prompt"] = f"{persona_block}\n\n{prompt}" if prompt else persona_block
            text = resolved.get("text")
            if text:
                if isinstance(request_params.get("messages"), list):
                    request_params["messages"] = [*request_params["messages"], {"role": "user", "content": text}]
                else:
                    prompt = request_params.get("prompt")
                    request_params["prompt"] = f"{prompt}\n\n{text}" if prompt else text
            request_flags = dict(self._request_flags(params))
            if resolved.get("images"):
                request_flags["images"] = list(resolved["images"])
            del resolved, text

            request = AdapterRequest(capability=capability, parameters=request_params, **request_flags)
            started = time.monotonic()
            try:
                # handle_request records only the error's type, never its text, and lets a PHI
                # refusal through as itself; an error comes back as a response, checked below.
                response = await adapter.handle_request(_once(request))
            except PHIEgressRefused:
                raise
            except Exception as exc:
                # The message may echo the resolved content; keep the type only.
                logger.warning(f"By-reference AI call '{capability}' failed ({type(exc).__name__}); not retried")
                raise RuntimeError(f"Custom AI task failed: {type(exc).__name__}") from None
            duration_ms = round((time.monotonic() - started) * 1000, 1)
            del request, request_flags
        if response.status == "error":
            raise RuntimeError(f"Custom AI task failed ({response.error_code or 'error'})")

        data = response.data if isinstance(response.data, dict) else {"text": response.data}
        sink_result = await content_refs.write_output(params.get("output_sink"), tenant_id, context, data)
        usage = data.get("usage") or ({"total_tokens": response.tokens_used} if response.tokens_used else {})
        return {
            "ref": {"kind": ref_kind, "id": ref_id},
            "sink": sink_result,
            "model": data.get("model") or request_params.get("model"),
            "usage": usage,
            "duration_ms": duration_ms,
        }
    
    def validate_config(self) -> bool:
        """Validate node configuration."""
        ai_task = self.config.parameters.get("ai_task", "generate")
        
        # Validate task-specific requirements
        if ai_task in ["generate", "sentiment", "classify", "summarize", "extract_entities", "translate", "qa"]:
            # These tasks need either input text or configured text
            pass  # Will be validated at runtime
        elif ai_task == "embeddings":
            # Needs text or texts
            pass  # Will be validated at runtime
        elif ai_task == "custom":
            if not self.config.parameters.get("capability"):
                raise ValueError("capability parameter is required for custom AI task")
        
        return True