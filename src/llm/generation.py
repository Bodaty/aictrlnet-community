"""LLM generation engine that uses existing adapters."""

import logging
import os
import httpx

from llm.ollama_options import with_request_options
from llm import model_prices
from typing import List, Dict, Any, Optional, Tuple, Union
from datetime import datetime

from .models import (
    ModelProvider, ModelTier, ModelInfo, UserLLMSettings,
    LLMRequest, LLMResponse, WorkflowStep, CostEstimate
)
from .model_selection import (
    select_model_for_task,
    estimate_complexity_hybrid,
    classify_model_tier,
    get_provider_from_model,
    get_enhanced_selector,
    EnhancedModelSelector
)
from core.config import get_settings
from core.exceptions import UpstreamResponseError
from core.phi_egress import (
    PHIEgressRefused,
    assert_phi_provider_allowed,
    phi_allowed_providers,
    phi_mode_on,
)
from .tier_resolver import (
    get_environment_default_model,
    is_ollama_model
)

logger = logging.getLogger(__name__)


def normalize_model_name(ui_model_name: str) -> str:
    """
    Normalize UI model names to actual Ollama model names.

    UI presents user-friendly names, but Ollama expects exact model names.
    """
    MODEL_NAME_MAP = {
        # UI name -> Ollama name
        "llama3.1-local": "llama3.1:8b-instruct-q4_K_M",
        "llama3.2-1b": "llama3.2:1b",
        "llama3.2-3b": "llama3.2:3b",
        "llama3.1:8b": "llama3.1:8b-instruct-q4_K_M",  # Also accept colon format
    }

    return MODEL_NAME_MAP.get(ui_model_name, ui_model_name)


def resolve_chat_capability(adapter) -> str:
    """Pick the chat-style capability name this adapter actually registers.

    Adapters disagree on the name ('chat_completion' for Claude/OpenAI/Azure,
    'chat' for Gemini/Cohere/Ollama); sending an unregistered name fails
    BaseAdapter.validate_request with "Unknown capability".
    """
    try:
        registered = {cap.name for cap in adapter.get_capabilities()}
    except Exception:
        return "chat"
    for name in ("chat_completion", "chat"):
        if name in registered:
            return name
    return "chat"


class LLMGenerationEngine:
    """
    Core generation engine that interfaces with existing adapters.
    
    This engine directly uses the adapters already present in the
    Community/Business/Enterprise editions, avoiding duplication.
    """
    
    def __init__(self):
        """Initialize the generation engine."""
        self.ollama_url = get_settings().OLLAMA_URL
        self._available_models_cache = None
        self._models_cache_time = 0
        self.vllm_url = os.environ.get("VLLM_URL", "http://host.docker.internal:8000")
        self.vllm_api_key = os.environ.get("VLLM_API_KEY")
        self._vllm_models_cache = None
        self._vllm_models_cache_time = 0
        self._adapters = {}
        # Use enhanced selector for sophisticated routing
        self.enhanced_selector = get_enhanced_selector()
        
        # Model pricing (per 1K tokens)
        self.pricing = {
            # Ollama models (free - local)
            "llama3.2:1b": 0.0,
            "llama3.2:3b": 0.0,
            "llama3.1:8b-instruct-q4_K_M": 0.0,
            "llama3.1:70b": 0.0,
            "phi3:mini": 0.0,
            "mistral:7b": 0.0,
            "mixtral:8x7b": 0.0,
            
            # Claude models
            "claude-3-haiku": 0.00025,
            "claude-3-sonnet": 0.003,
            "claude-3-opus": 0.015,
            
            # OpenAI models  
            "gpt-3.5-turbo": 0.0015,
            "gpt-4": 0.03,
            "gpt-4-turbo": 0.01,
            
            # Gemini models (Direct API pricing - same as Vertex). Models in llm/model_prices
            # are priced from there (see _rate_per_1k).
            "gemini-2.0-flash": 0.000035,   # $0.035 per 1M tokens
            "gemini-1.5-pro": 0.00125,       # $1.25 per 1M tokens (input)
            "gemini-pro": 0.00025,
            "gemini-ultra": 0.007,

            # Gemini via Vertex AI (same pricing)
            "gemini-2.0-flash-vertex": 0.000035,
            "gemini-1.5-pro-vertex": 0.00125,
            
            # Cohere models
            "command": 0.001,
            "command-light": 0.0004,

            # DeepSeek models
            "deepseek-chat": 0.00014,       # $0.14/1M input tokens
            "deepseek-reasoner": 0.00055,   # $0.55/1M input tokens

            # DashScope/Qwen models
            "qwen-turbo": 0.0001,
            "qwen-plus": 0.0004,
            "qwen-max": 0.002,
            "qwen-long": 0.0002,
        }
    
    async def generate(self, request: LLMRequest) -> LLMResponse:
        """
        Generate text using the appropriate adapter.
        
        Args:
            request: LLM generation request
            
        Returns:
            LLM response with generated text
        """
        start_time = datetime.utcnow()

        # Local test gates answer from a script, before any model selection or
        # fallback ladder can reach a real model (spec §8.1 Tier 1).
        from llm.scripted import generate_response, scripted_mode
        if scripted_mode():
            return await generate_response(request)
        
        # Select the best model, and the organisation's own key when it pays (G109)
        model, tier, org_key = await self.select_route(request)
        provider = get_provider_from_model(model)

        # R-04: decide before the provider is touched. The adapter layer would
        # refuse anyway, but here the message names the selected model and no
        # provider construction, cache lookup or HTTP call precedes it.
        assert_phi_provider_allowed(provider.value, self._phi_endpoint_for(provider))

        logger.info(f"Generating with {model} ({tier.value}) via {provider.value} for task: {request.task_type}")

        # Route to appropriate adapter
        fallback_used = False
        try:
            # FIX: Check for workflow generation BEFORE provider routing
            # This ensures ALL providers (not just Ollama) get workflow-specific prompts
            if request.task_type == "workflow_generation":
                logger.info(f"Using workflow-specific generation for {provider.value}")
                response = await self._generate_workflow_with_any_provider(request, model, provider, api_key=org_key)
            elif provider == ModelProvider.OLLAMA:
                response = await self._generate_with_ollama(request, model)
            else:
                response = await self._generate_with_adapter(request, model, provider, api_key=org_key)
        except PHIEgressRefused:
            # R-04: a refusal is an answer, not a provider failure. Never
            # enter the fallback branch on it.
            raise
        except Exception as e:
            # WARNING, not ERROR: this is one provider failing before we try to
            # recover. Every terminal path below logs ERROR and re-raises, so
            # nothing is lost — and a fallback that then succeeds must not leave
            # an ERROR record behind a 200 response. On an organisation's key the
            # error is OrgKeyCallFailed, which carries no provider text.
            logger.warning(f"Generation failed with {provider.value}: {e}")
            from llm.org_keys import OrgKeyCallFailed
            org_key_failed = isinstance(e, OrgKeyCallFailed)
            # On Cloud Run, Ollama is NOT available (no localhost:11434)
            # Only fallback to Ollama if we're NOT on GCP and NOT already using Ollama/vLLM
            if provider not in (ModelProvider.OLLAMA, ModelProvider.VLLM) and not self._is_cloud_environment():
                fallback_model = await self._pick_fallback_local_model(exclude=model)
                if fallback_model:
                    fallback_provider = get_provider_from_model(fallback_model)
                    logger.info(f"Falling back to local model {fallback_model} via {fallback_provider.value}")
                    try:
                        if fallback_provider == ModelProvider.VLLM:
                            response = await self._generate_with_adapter(request, fallback_model, fallback_provider)
                        else:
                            response = await self._generate_with_ollama(request, fallback_model)
                    except Exception as fallback_error:
                        logger.error(f"Local fallback ({fallback_model}) also failed: {fallback_error}")
                        raise e  # Re-raise the original error
                    fallback_used = True
                    response.metadata.update({
                        "requested_model": model,
                        "fallback_model": fallback_model,
                        "fallback_used": True,
                        "fallback_reason": ("org_key_failed" if org_key_failed
                                            else f"{type(e).__name__}: {str(e)[:200]}"),
                    })
                    if org_key_failed:
                        # Self-hosted only (hosted has no local model): the organisation's own key
                        # failed and a local model answered. No platform cloud key is ever tried.
                        logger.warning("The organisation's own %s key failed; local model %s answered "
                                       "instead (marked as a fallback)", e.provider, fallback_model)
                else:
                    logger.error(f"No local models available — cannot fall back from {provider.value} failure")
                    raise e
            else:
                # On Cloud Run, don't try Ollama - just propagate the error
                logger.error(f"No fallback available in cloud environment. Original error: {e}")
                raise

        # After a fallback the inner response already carries the honest
        # model_used/provider/tier — never overwrite them with the requested model.
        if not fallback_used:
            response.model_used = model
            response.provider = provider
            response.tier = tier
        # A fallback is always a local model (Ollama or vLLM), never a platform cloud key.
        response.metadata["paid_by"] = ("local" if fallback_used else "agent" if request.credential_id
                                        else "org" if org_key else "platform")
        response.response_time = (datetime.utcnow() - start_time).total_seconds()
        response.cost = self._calculate_cost(response.model_used, response.tokens_used)

        if request.resolution_source:
            response.metadata.setdefault("model_source", request.resolution_source)

        return response
    
    async def select_route(self, request: LLMRequest) -> Tuple[str, ModelTier, Optional[str]]:
        """The model for the request (see _choose_model) and the organisation's own key for its
        provider (llm.org_keys.org_api_key), or None when the platform pays. An agent's own
        credential (``request.credential_id``) pays first and keeps the model; one that can't pay
        raises AgentCredentialUnavailable, and nothing else pays instead.

        A call the platform pays for is limited on hosted to what the platform's credentials may
        run (llm.tier_resolver.platform_allowed_model); a call on the organisation's own key keeps
        its model. The key is returned to the caller that builds the client, never stored on the
        request.
        """
        from llm.org_keys import credential_api_key, org_api_key
        from llm.tier_resolver import platform_allowed_model

        model, tier = await self._choose_model(request)
        if request.credential_id:
            key = await credential_api_key(request.tenant_id, request.credential_id,
                                           get_provider_from_model(model).value, request.agent_name)
            return model, tier, key
        org_key = await org_api_key(get_provider_from_model(model).value, request.tenant_id)
        if org_key:
            return model, tier, org_key
        allowed = platform_allowed_model(model)
        if allowed != model:
            request.resolution_source = "system_default"
            model, tier = allowed, classify_model_tier(allowed)
            # The default's provider may be one the organisation has its own key for.
            org_key = await org_api_key(get_provider_from_model(model).value, request.tenant_id)
        return model, tier, org_key

    async def _select_model(self, request: LLMRequest) -> Tuple[str, ModelTier]:
        """The model for the request (see select_route)."""
        model, tier, _ = await self.select_route(request)
        return model, tier

    async def _choose_model(self, request: LLMRequest) -> Tuple[str, ModelTier]:
        """
        Select the best model for the request, delegating precedence to the
        canonical llm.tier_resolver.resolve_model().

        1. model_override short-circuits here (explicit, highest priority).
        2. Otherwise, tier is determined from task_type and resolve_model() is
           called with user_settings/org_settings/tier/availability — it
           returns the model plus a source (explicit is unreachable here since
           it's handled above; practically: user_tier_preference →
           user_selected_model → org_preferred → system_default).
        3. When resolve_model() lands on system_default, this method refines
           it further before returning: a non-Ollama env default is used
           as-is; an Ollama env default defers to per-tier dynamic discovery
           against locally available models, then falls back through
           QUALITY/BALANCED/FAST.
        4. If that refinement raises, control falls through to the
           legacy tail below (enhanced selector scoring, then the original
           selection logic). context['preferred_model'] is consulted ONLY in
           that legacy fallback tail — it plays no role in the resolve_model()
           chain above and is not part of the canonical precedence.
        """
        from llm.tier_resolver import (
            get_environment_default_model,
            get_dynamic_system_default_for_tier,
            is_ollama_model,
            resolve_model,
        )

        from llm.scripted import SCRIPTED_MODEL, scripted_mode
        if scripted_mode():
            request.resolution_source = "scripted"
            return SCRIPTED_MODEL, ModelTier.QUALITY

        if request.model_override:
            request.resolution_source = "explicit"
            return request.model_override, classify_model_tier(request.model_override)

        tier = self._determine_tier_for_task(request)
        try:
            available_models = await self._get_ollama_models()
        except Exception:
            available_models = []

        # A stored preference may name a vLLM model the server stopped serving
        # (Beast moved Qwen → Gemma); that call 404s into an empty answer. Check
        # the served list only when a preference names a vLLM model.
        vllm_served: List[str] = []
        if self._prefers_vllm_model(request.user_settings, request.org_settings):
            try:
                vllm_served = await self._get_vllm_models()
            except Exception:
                vllm_served = []

        def _available(m: str) -> bool:
            if m.lower().startswith("vllm:"):
                return not vllm_served or m.split(":", 1)[1] in vllm_served
            return m in available_models or self._is_api_model(m)

        resolution = resolve_model(
            user_settings=request.user_settings,
            org_settings=request.org_settings,
            tier=tier,
            is_available=_available,
        )
        request.resolution_source = resolution.source
        logger.info(
            f"Model resolved: {resolution.model} (source={resolution.source}, "
            f"tier={resolution.tier.value}, task_type={request.task_type})"
        )
        if resolution.source != "system_default":
            return resolution.model, resolution.tier

        # system_default: keep the engine's refinement — a non-Ollama env default is
        # used as-is; an Ollama env default defers to dynamic per-tier discovery so
        # local dev still gets right-sized tier models.
        env_default = resolution.model
        if env_default and not is_ollama_model(env_default):
            return env_default, tier
        try:
            system_model = get_dynamic_system_default_for_tier(tier, available_models)
            if system_model:
                logger.info(f"Using system tier default: {tier.value} -> {system_model}")
                return system_model, tier
            for fallback_tier in [ModelTier.QUALITY, ModelTier.BALANCED, ModelTier.FAST]:
                fallback_model = get_dynamic_system_default_for_tier(fallback_tier, available_models)
                if fallback_model:
                    return fallback_model, fallback_tier
        except Exception:
            pass  # Fall through to enhanced selector

        # Use enhanced selector for sophisticated routing
        requirements = {
            "capabilities": request.context.get("required_capabilities", []) if request.context else [],
            "max_cost_per_1k_tokens": getattr(request.user_settings, 'max_cost', float("inf")) if request.user_settings else float("inf"),
            "prefer_local": getattr(request.user_settings, 'prefer_local', False) if request.user_settings else False,
            "quality_threshold": 0.7
        }
        
        try:
            model_id, routing_metadata = await self.enhanced_selector.select_model(
                task_type=request.task_type,
                prompt=request.prompt,
                requirements=requirements
            )
            
            # Log routing decision
            logger.info(f"Enhanced selector chose {model_id} with score {routing_metadata.get('score', 0)}")
            
            # Extract model name from model_id (format: adapter-modelname)
            if "-" in model_id:
                model = model_id.split("-", 1)[1]
            else:
                model = model_id

            # Check if selected model is available - if it's an Ollama model but Ollama isn't running,
            # fall back to DEFAULT_LLM_MODEL (e.g., for Cloud Run deployments)
            if is_ollama_model(model):
                # Model is an Ollama model - check if Ollama is available
                try:
                    available_models = await self._get_ollama_models()
                    if model not in available_models:
                        default_model = get_environment_default_model()
                        logger.info(f"Enhanced selector chose {model} but it's not available (Ollama not running?). Using DEFAULT_LLM_MODEL: {default_model}")
                        return default_model, classify_model_tier(default_model)
                except Exception as ollama_check_error:
                    # Ollama check failed - likely not available (Cloud Run), use default
                    default_model = get_environment_default_model()
                    logger.info(f"Ollama availability check failed ({ollama_check_error}). Using DEFAULT_LLM_MODEL: {default_model}")
                    return default_model, classify_model_tier(default_model)

            return model, classify_model_tier(model)
            
        except Exception as e:
            logger.warning(f"Enhanced selector failed: {e}, falling back to original logic")
            # Fallback to original selection logic
            available_models = await self._get_ollama_models()
        
        # Fallback logic (reached only when enhanced selector fails)
        # Note: model_override is already handled by the enhanced selector above,
        # so we skip straight to user settings.

        # 1. User's UI selection
        if request.user_settings and request.user_settings.selected_model:
            model = normalize_model_name(request.user_settings.selected_model)
            # Check if model is available or is an API model
            if model in available_models or self._is_api_model(model):
                return model, classify_model_tier(model)
            elif request.user_settings.fallback_model:
                logger.warning(f"User's model {model} unavailable, using fallback")
                fallback = normalize_model_name(request.user_settings.fallback_model)
                return fallback, classify_model_tier(fallback)
        
        # 3. Context preference (e.g., from MCP)
        if request.context and request.context.get('preferred_model'):
            model = request.context['preferred_model']
            if model in available_models or self._is_api_model(model):
                return model, classify_model_tier(model)
        
        # 4. Auto-selection based on task and complexity
        complexity = request.complexity
        if complexity is None:
            # Estimate complexity
            try:
                complexity = estimate_complexity_hybrid(request.prompt)
            except Exception:
                complexity = len(request.prompt.split()) / 100  # Simple fallback

        model, tier = select_model_for_task(
            request.task_type,
            complexity,
            available_models
        )

        # 5. Final fallback: If selected model is not available (e.g., Ollama model on Cloud Run),
        # use DEFAULT_LLM_MODEL from environment. This ensures cloud deployments work with Vertex AI
        # while local dev can use Ollama.
        if model not in available_models and not self._is_api_model(model):
            default_model = get_environment_default_model()
            if default_model:
                logger.info(f"Model {model} not available, using DEFAULT_LLM_MODEL: {default_model}")
                return default_model, classify_model_tier(default_model)

        return model, tier

    async def get_system_tier_defaults(self) -> Dict[str, Optional[str]]:
        """Return resolved system default model for each tier (what the system actually uses)."""
        from llm.tier_resolver import effective_tier_map
        tier_map = effective_tier_map(await self._get_ollama_models())
        return {tier: entry["model"] for tier, entry in tier_map["tiers"].items()}

    def _determine_tier_for_task(self, request: LLMRequest) -> ModelTier:
        """
        Determine the appropriate model tier for a given task.

        Maps task types to tiers based on complexity and performance requirements:
        - FAST tier (~1-2s): Quick classification and intent detection tasks
        - BALANCED tier (~3-5s): Semantic matching, analysis, and validation
        - QUALITY tier (~20-25s): Complex generation and workflow creation

        Args:
            request: The LLM request containing task_type and context

        Returns:
            ModelTier enum (FAST, BALANCED, or QUALITY)
        """
        task_type = request.task_type.lower() if request.task_type else ""

        # FAST tier tasks: Simple classification and quick decisions (~1-2 seconds)
        fast_tasks = {
            "intent_classification",
            "domain_classification",
            "intent",
            "classification",
            "quick_analysis",
            "validation",
        }

        # BALANCED tier tasks: Semantic analysis and matching (~3-5 seconds)
        balanced_tasks = {
            "mcp_request",          # execute_agent via MCP — no task metadata to grade complexity
            "semantic_matching",
            "semantic_analysis",
            "analysis",
            "response_formatting",
            "spec_generation",
            "template_matching",
            "domain_matching",
            "structured_generation",
            "planning",
            "basic_agent",
            "general",
            "conversation",
            "extraction",
            "data_extraction",
            "ai_task",
        }

        # QUALITY tier tasks: Complex generation and creation (~20-25 seconds)
        quality_tasks = {
            "workflow_generation",
            "generation",
            "complex_generation",
            "workflow_creation",
            "detailed_analysis",
            "tool_use",
            # Reading an AI call's transcript into its outcome and the patient's own words
            # (services/call_outcome_reader.py). The 3B BALANCED model dropped preferred times
            # the caller gave; the 8B reads them (Bobby, 23 Nov 2026).
            "voice_outcome_read",
        }

        # Check for exact matches first
        if task_type in fast_tasks:
            return ModelTier.FAST
        elif task_type in balanced_tasks:
            return ModelTier.BALANCED
        elif task_type in quality_tasks:
            return ModelTier.QUALITY

        # Fallback: Check for partial matches (contains keyword)
        if any(keyword in task_type for keyword in ["classify", "intent", "quick"]):
            return ModelTier.FAST
        elif any(keyword in task_type for keyword in ["semantic", "match", "analysis", "format"]):
            return ModelTier.BALANCED
        elif any(keyword in task_type for keyword in ["generate", "workflow", "create", "complex"]):
            return ModelTier.QUALITY

        # Default to BALANCED for unknown tasks (middle ground)
        logger.warning(f"Unknown task type '{task_type}' — defaulting to BALANCED tier; add an explicit mapping in _determine_tier_for_task")
        return ModelTier.BALANCED

    async def _generate_with_ollama(self, request: LLMRequest, model: str) -> LLMResponse:
        """Generate using Ollama directly."""
        # R-04: raw HTTP to Ollama bypasses the adapter layer's guard.
        assert_phi_provider_allowed("ollama", self.ollama_url)
        try:
            # For workflow generation, use the model adapter
            if request.task_type == "workflow_generation":
                from services.model_adapters import get_model_adapter
                
                adapter = get_model_adapter(model, self.ollama_url)
                steps = await adapter.generate_workflow_steps(
                    prompt=request.prompt,
                    model_name=model,
                    temperature=request.temperature or 0.7,
                    timeout=60.0
                )
                if not steps:
                    # The adapter logged why (timeout, HTTP error, unparseable
                    # output). Answering with "Failed to generate" text as if it
                    # were a model response reported success and delivered
                    # nothing; the callers parsed that sentence into steps.
                    raise UpstreamResponseError(f"{model} returned no usable workflow steps")

                # Convert steps to text
                text = self._steps_to_text(steps)
                
                return LLMResponse(
                    text=text,
                    model_used=model,
                    provider=ModelProvider.OLLAMA,
                    tier=classify_model_tier(model),
                    tokens_used=int(len(text.split()) * 1.3),  # Rough estimate
                    metadata={"steps": [s.to_dict() for s in steps] if steps else []}
                )
            else:
                # General text generation
                payload = {
                    "model": model,
                    "prompt": request.prompt,
                    "system": request.system_prompt,
                    "stream": False,
                    # Ollama reads sampling settings only from options; a top-level
                    # temperature was ignored.
                    "options": {
                        "num_predict": request.max_tokens or 1000,
                        "temperature": 0.7 if request.temperature is None else request.temperature,
                    },
                }
                if request.output_schema:
                    payload["format"] = request.output_schema
                elif request.response_format == "json":
                    payload["format"] = "json"
                if request.think is not None:
                    payload["think"] = request.think
                async with httpx.AsyncClient(timeout=300.0) as client:
                    response = await client.post(
                        f"{self.ollama_url}/api/generate",
                        json=await with_request_options(self.ollama_url, payload),
                    )
                    
                    if response.status_code == 200:
                        result = response.json()
                        return LLMResponse(
                            text=result.get("response", ""),
                            model_used=model,
                            provider=ModelProvider.OLLAMA,
                            tier=classify_model_tier(model),
                            tokens_used=result.get("eval_count", 0) + result.get("prompt_eval_count", 0)
                        )
                    else:
                        error_body = response.text[:200] if response.text else "no details"
                        raise Exception(f"Ollama error {response.status_code}: {error_body}")
                        
        except Exception as e:
            logger.error(f"Ollama generation failed: {e}")
            raise

    async def _generate_workflow_with_any_provider(
        self, request: LLMRequest, model: str, provider: ModelProvider,
        api_key: Optional[str] = None,
    ) -> LLMResponse:
        """
        Generate workflow steps using ANY provider with workflow-specific prompts.

        This method ensures ALL LLM providers (Gemini, Claude, OpenAI, Cohere, etc.)
        receive the same sophisticated workflow-specific prompting that Ollama gets,
        producing comprehensive workflows with 10-35 nodes instead of minimal 3-5 nodes.

        This fixes the LLM routing bug documented in WORKFLOW_CREATION_IMPLEMENTATION_SPEC.md
        """
        import json
        import re

        # Enhanced workflow generation prompt - same quality as Ollama adapter
        workflow_system_prompt = """You are an enterprise workflow architect. Generate comprehensive workflow steps.

Return a JSON array where each step has:
- action: short identifier (e.g., "validate_input", "process_data")
- node_type: one of [process, aiProcess, decision, approval, adapter, dataSource, transformer, humanAgent, start, end]
- capability: what it does (e.g., "data_validation", "ai_processing", "notification")
- label: human-readable name
- description: detailed description of what this step does

IMPORTANT:
- Generate 10-30 comprehensive steps for enterprise-grade workflows
- Include proper start and end nodes
- Add decision nodes for branching logic
- Include error handling and validation steps
- Add AI processing nodes where intelligent analysis is needed
- Include human approval nodes for critical decisions
- Add notification steps for status updates

Example output format:
[
  {"action": "start", "node_type": "start", "capability": "workflow_entry", "label": "Start Workflow", "description": "Initialize the workflow"},
  {"action": "validate_input", "node_type": "process", "capability": "data_validation", "label": "Validate Input Data", "description": "Ensure all required fields are present and valid"},
  {"action": "ai_analyze", "node_type": "aiProcess", "capability": "ai_processing", "label": "AI Analysis", "description": "Use AI to analyze and extract insights"},
  {"action": "decision_check", "node_type": "decision", "capability": "routing", "label": "Check Results", "description": "Route based on analysis outcome"},
  {"action": "human_review", "node_type": "humanAgent", "capability": "manual_review", "label": "Human Review", "description": "Manual review for edge cases"},
  {"action": "notify_complete", "node_type": "adapter", "capability": "notification", "label": "Send Notification", "description": "Notify stakeholders of completion"},
  {"action": "end", "node_type": "end", "capability": "workflow_exit", "label": "End Workflow", "description": "Complete the workflow"}
]

Return ONLY the JSON array, no other text or explanation."""

        # Build the full prompt with workflow context
        full_prompt = f"{workflow_system_prompt}\n\nUser Request: {request.prompt}\n\nGenerate a comprehensive workflow:"

        try:
            if provider == ModelProvider.OLLAMA:
                # Use Ollama directly for workflow generation
                from services.model_adapters import get_model_adapter

                adapter = get_model_adapter(model, self.ollama_url)
                steps = await adapter.generate_workflow_steps(
                    prompt=request.prompt,
                    model_name=model,
                    temperature=request.temperature or 0.7,
                    timeout=60.0
                )
                if not steps:
                    raise UpstreamResponseError(f"{model} returned no usable workflow steps")

                text = self._steps_to_text(steps)

                return LLMResponse(
                    text=text,
                    model_used=model,
                    provider=provider,
                    tier=classify_model_tier(model),
                    tokens_used=int(len(text.split()) * 1.3),
                    metadata={"steps": [s.to_dict() for s in steps] if steps else []}
                )
            else:
                # Use adapter with workflow-specific prompt for non-Ollama providers.
                # Each branch builds an AdapterConfig from the appropriate environment
                # variables, mirroring the pattern in llm/service.py::_AdapterProvider.
                # If a required key/credential is missing, return None and let the
                # caller fall back to text-based generation.
                import os
                from adapters.models import AdapterConfig, AdapterCategory

                adapter = None
                org_key = api_key   # the organisation's own key, when it pays (G109)
                try:
                    if provider == ModelProvider.ANTHROPIC:
                        api_key = org_key or os.environ.get("ANTHROPIC_API_KEY", "")
                        if not api_key:
                            raise RuntimeError("ANTHROPIC_API_KEY not configured")
                        from adapters.implementations.ai.claude_adapter import ClaudeAdapter
                        adapter = ClaudeAdapter(AdapterConfig(
                            name="claude-workflow",
                            version="1.0.0",
                            category=AdapterCategory.AI,
                            api_key=api_key,
                            credentials={"api_key": api_key},
                            timeout_seconds=120.0,
                        ))
                    elif provider == ModelProvider.OPENAI:
                        api_key = org_key or os.environ.get("OPENAI_API_KEY", "")
                        if not api_key:
                            raise RuntimeError("OPENAI_API_KEY not configured")
                        from adapters.implementations.ai.openai_adapter import OpenAIAdapter
                        adapter = OpenAIAdapter(AdapterConfig(
                            name="openai-workflow",
                            version="1.0.0",
                            category=AdapterCategory.AI,
                            api_key=api_key,
                            credentials={"api_key": api_key},
                            timeout_seconds=120.0,
                        ))
                    elif provider in (ModelProvider.GEMINI, ModelProvider.VERTEX_AI):
                        try:
                            from business_adapters.implementations.ai.gemini_adapter import GeminiAdapter
                        except ImportError as exc:
                            raise RuntimeError("Gemini/Vertex requires Business edition") from exc
                        if provider == ModelProvider.VERTEX_AI:
                            adapter = GeminiAdapter(system_mode=True)
                        else:
                            api_key = org_key or os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY", "")
                            if not api_key:
                                raise RuntimeError("GOOGLE_API_KEY/GEMINI_API_KEY not configured")
                            adapter = GeminiAdapter(AdapterConfig(
                                name="gemini-workflow",
                                version="1.0.0",
                                category=AdapterCategory.AI,
                                api_key=api_key,
                                credentials={"api_key": api_key},
                                timeout_seconds=120.0,
                            ))
                    elif provider == ModelProvider.COHERE:
                        api_key = os.environ.get("COHERE_API_KEY", "")
                        if not api_key:
                            raise RuntimeError("COHERE_API_KEY not configured")
                        try:
                            from business_adapters.implementations.ai.cohere_adapter import CohereAdapter
                        except ImportError as exc:
                            raise RuntimeError("Cohere requires Business edition") from exc
                        adapter = CohereAdapter(AdapterConfig(
                            name="cohere-workflow",
                            version="1.0.0",
                            category=AdapterCategory.AI,
                            api_key=api_key,
                            credentials={"api_key": api_key},
                            timeout_seconds=120.0,
                        ))
                    elif provider == ModelProvider.HUGGINGFACE:
                        api_key = os.environ.get("HUGGINGFACE_API_KEY") or os.environ.get("HF_TOKEN", "")
                        from adapters.implementations.ai.huggingface_adapter import HuggingFaceAdapter
                        adapter = HuggingFaceAdapter(AdapterConfig(
                            name="huggingface-workflow",
                            version="1.0.0",
                            category=AdapterCategory.AI,
                            api_key=api_key or None,
                            credentials={"api_key": api_key} if api_key else {},
                            timeout_seconds=120.0,
                        ))
                    elif provider == ModelProvider.BEDROCK:
                        try:
                            from business_adapters.implementations.ai.aws_bedrock_adapter import AWSBedrockAdapter
                        except ImportError as exc:
                            raise RuntimeError("Bedrock requires Business edition") from exc
                        adapter = AWSBedrockAdapter(AdapterConfig(
                            name="bedrock-workflow",
                            version="1.0.0",
                            category=AdapterCategory.AI,
                            credentials={},
                            timeout_seconds=120.0,
                        ))
                    elif provider == ModelProvider.AZURE_OPENAI:
                        api_key = os.environ.get("AZURE_OPENAI_API_KEY", "")
                        endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT", "")
                        if not api_key or not endpoint:
                            raise RuntimeError("AZURE_OPENAI_API_KEY/AZURE_OPENAI_ENDPOINT not configured")
                        try:
                            from business_adapters.implementations.ai.azure_openai_adapter import AzureOpenAIAdapter
                        except ImportError as exc:
                            raise RuntimeError("Azure OpenAI requires Business edition") from exc
                        adapter = AzureOpenAIAdapter(AdapterConfig(
                            name="azure-openai-workflow",
                            version="1.0.0",
                            category=AdapterCategory.AI,
                            api_key=api_key,
                            base_url=endpoint,
                            credentials={"api_key": api_key, "endpoint": endpoint},
                            timeout_seconds=120.0,
                        ))
                    elif provider == ModelProvider.VLLM:
                        from adapters.implementations.ai.vllm_adapter import VLLMAdapter
                        adapter = VLLMAdapter(AdapterConfig(
                            name="vllm-workflow",
                            version="1.0.0",
                            category=AdapterCategory.AI,
                            base_url=os.environ.get("VLLM_BASE_URL") or os.environ.get(
                                "VLLM_URL", "http://host.docker.internal:8000"
                            ),
                            api_key=os.environ.get("VLLM_API_KEY"),
                            credentials={},
                            timeout_seconds=120.0,
                        ))
                    elif provider in (ModelProvider.DEEPSEEK, ModelProvider.DASHSCOPE):
                        adapter = self._keyed_adapter(provider, org_key, "workflow")
                        if adapter is None:
                            raise RuntimeError(f"{provider.value} adapter not available")
                    else:
                        raise ValueError(f"Unknown provider: {provider}")

                    # Start the adapter (initialize, then ready for handle_request)
                    logger.info(f"Initializing {provider.value} adapter for workflow generation...")
                    await adapter.start()

                    # Build adapter request with workflow-specific prompt
                    from adapters.models import AdapterRequest

                    messages = [
                        {"role": "system", "content": workflow_system_prompt},
                        {"role": "user", "content": f"Generate a comprehensive workflow for: {request.prompt}"}
                    ]

                    adapter_request = AdapterRequest(
                        capability=resolve_chat_capability(adapter),
                        parameters={
                            "model": model,
                            "messages": messages,
                            "max_tokens": request.max_tokens or 4096,  # Higher for workflows
                            "temperature": request.temperature or 0.7,
                            "stream": False
                        }
                    )

                    # Through handle_request (metrics, the per-minute limit), attempted once (the
                    # provider fallback here is the retry), raising the adapter's own exception as
                    # the direct call did: the caller turns it into OrgKeyCallFailed on an org key.
                    adapter_request.max_attempts = 1
                    adapter_request.raise_errors = True
                    response = await adapter.handle_request(adapter_request)

                    # Extract text from response - handle different adapter formats
                    text = ""
                    if response.data:
                        if "choices" in response.data:
                            # OpenAI format
                            text = response.data["choices"][0]["message"]["content"]
                        elif "response" in response.data:
                            # Vertex AI/Gemini format - returns data["response"]
                            text = response.data["response"]
                        elif "text" in response.data:
                            # Generic format
                            text = response.data["text"]
                        elif "content" in response.data:
                            # Anthropic/Claude format
                            text = response.data["content"]

                    # Log the response for debugging
                    logger.info(f"Workflow generation response from {provider.value}: {len(text)} chars")
                    if not text:
                        logger.warning(f"Empty response from {provider.value}. Response data keys: {list(response.data.keys()) if response.data else 'None'}")

                    # Try to parse and structure the workflow steps
                    steps = self._parse_workflow_response(text)

                    if steps:
                        logger.info(f"Successfully generated {len(steps)} workflow steps via {provider.value}")
                        structured_text = self._steps_to_text(steps)
                        return LLMResponse(
                            text=structured_text,
                            model_used=model,
                            provider=provider,
                            tier=classify_model_tier(model),
                            tokens_used=response.tokens_used or 0,
                            cost=response.cost or 0.0,
                            metadata={
                                "steps": steps,
                                "raw_response": text,
                                "workflow_generation": True
                            }
                        )
                    else:
                        # Return raw response if parsing failed
                        logger.warning(f"Could not parse workflow steps from {provider.value} response, returning raw")
                        return LLMResponse(
                            text=text,
                            model_used=model,
                            provider=provider,
                            tier=classify_model_tier(model),
                            tokens_used=response.tokens_used or 0,
                            cost=response.cost or 0.0,
                            metadata={"raw_response": True}
                        )

                except ImportError as e:
                    logger.error(f"Could not import adapter for {provider.value}: {e}")
                    raise ValueError(f"Adapter for {provider.value} not available: {e}")
                finally:
                    if adapter is not None:
                        await adapter.stop()  # shutdown and deregister; never raises

        except Exception as e:
            if api_key:
                from llm.org_keys import OrgKeyCallFailed
                logger.error("Workflow generation on an organisation's %s key failed (%s)",
                             provider.value, type(e).__name__)
                raise OrgKeyCallFailed(provider.value) from None
            logger.error(f"Workflow generation failed with {provider.value}: {e}")
            raise

    def _parse_workflow_response(self, text: str) -> Optional[List[Dict[str, Any]]]:
        """Parse workflow steps from LLM response text with robust JSON and text parsing."""
        import json
        import re

        logger.info(f"Parsing workflow response, first 800 chars: {text[:800] if len(text) > 0 else 'EMPTY'}")

        # Try direct JSON parsing first
        try:
            result = json.loads(text.strip())
            if isinstance(result, list) and len(result) > 0:
                logger.info(f"Direct JSON parsing succeeded: {len(result)} steps")
                return result
        except Exception as e:
            logger.debug(f"Direct JSON parsing failed: {e}")

        # Try json_repair library early (comprehensive LLM JSON repair)
        try:
            from json_repair import repair_json
            repaired = repair_json(text.strip(), return_objects=True)
            if isinstance(repaired, list) and len(repaired) > 0:
                logger.info(f"json_repair library succeeded: {len(repaired)} steps")
                return repaired
            elif isinstance(repaired, dict):
                # Maybe it's a dict with a 'steps' or 'nodes' key
                for key in ['steps', 'nodes', 'workflow_steps', 'items']:
                    if key in repaired and isinstance(repaired[key], list):
                        logger.info(f"json_repair found {len(repaired[key])} steps in '{key}' key")
                        return repaired[key]
        except ImportError:
            logger.debug("json_repair library not available")
        except Exception as e:
            logger.debug(f"json_repair direct parsing failed: {e}")

        # Try to extract from markdown code blocks (including incomplete ones without closing ```)
        code_block_patterns = [
            r'```json\s*([\s\S]*?)\s*```',   # Complete code block with json tag
            r'```\s*([\s\S]*?)\s*```',       # Complete code block without json tag
            r'```json\s*([\s\S]+)',           # Incomplete code block (no closing ```) with json tag
            r'```\s*([\s\S]+)',               # Incomplete code block (no closing ```) without json tag
        ]

        for pattern in code_block_patterns:
            matches = re.findall(pattern, text, re.MULTILINE | re.DOTALL)
            logger.info(f"Code block pattern found {len(matches)} matches")
            for match in matches:
                try:
                    json_str = match if isinstance(match, str) else match
                    # Try direct parsing first
                    try:
                        result = json.loads(json_str.strip())
                        if isinstance(result, list) and len(result) > 0:
                            logger.info(f"Code block JSON parsing succeeded: {len(result)} steps")
                            return result
                    except json.JSONDecodeError:
                        # Try with cleanup
                        cleaned = self._cleanup_llm_json(json_str.strip())
                        result = json.loads(cleaned)
                        if isinstance(result, list) and len(result) > 0:
                            logger.info(f"Code block JSON parsing succeeded after cleanup: {len(result)} steps")
                            return result
                except Exception as e:
                    logger.info(f"Code block parsing failed: {e}")
                    continue

        # Try to find the LONGEST JSON array in the text using bracket matching
        result = self._find_json_array_bracket_matching(text)
        if result:
            logger.info(f"Bracket matching parsing succeeded: {len(result)} steps")
            return result

        # Fallback: Parse numbered/bulleted text format
        result = self._parse_text_format_steps(text)
        if result:
            logger.info(f"Text format parsing succeeded: {len(result)} steps")
            return result

        logger.warning(f"All parsing methods failed for text of length {len(text)}")
        return None

    def _cleanup_llm_json(self, json_str: str) -> str:
        """Clean up common LLM JSON mistakes before parsing using json_repair library.

        This handles:
        - Unterminated strings (unescaped newlines/quotes in strings)
        - Trailing commas
        - Missing quotes around keys
        - Single quotes instead of double quotes
        - Control characters
        - And many other LLM JSON mistakes
        """
        import re

        # Try json_repair library first (most comprehensive solution)
        try:
            from json_repair import repair_json
            repaired = repair_json(json_str, return_objects=False)
            logger.debug("json_repair successfully repaired JSON")
            return repaired
        except ImportError:
            logger.warning("json_repair library not available, using manual cleanup")
        except Exception as e:
            logger.debug(f"json_repair failed: {e}, falling back to manual cleanup")

        # Fallback: Manual cleanup for common issues

        # Remove trailing commas before ] or }
        json_str = re.sub(r',\s*([}\]])', r'\1', json_str)

        # Replace single quotes with double quotes (but not in strings)
        # This is a simplistic approach - json_repair does this better
        json_str = re.sub(r"(?<![\\])'", '"', json_str)

        # Handle unescaped newlines in strings by replacing with \n
        # Match strings and escape newlines inside them
        def escape_newlines_in_string(match):
            content = match.group(1)
            # Replace literal newlines with escaped versions
            content = content.replace('\n', '\\n').replace('\r', '\\r').replace('\t', '\\t')
            return f'"{content}"'

        # This regex matches JSON strings and escapes newlines within them
        # Note: This is imperfect but handles common cases
        json_str = re.sub(r'"((?:[^"\\]|\\.)*)(?:\n|\r\n?)([^"]*)"',
                         lambda m: f'"{m.group(1)}\\n{m.group(2)}"',
                         json_str, flags=re.MULTILINE)

        # Remove control characters that break JSON
        json_str = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f]', '', json_str)

        # Fix unquoted keys: word: -> "word":
        json_str = re.sub(r'(?<=[{,\s])(\w+)\s*:', r'"\1":', json_str)

        return json_str

    def _find_json_array_bracket_matching(self, text: str) -> Optional[List[Dict[str, Any]]]:
        """Find the longest valid JSON array using bracket matching."""
        import json

        # Find all positions of '[' in the text
        candidates = []
        last_error = None

        for i, char in enumerate(text):
            if char == '[':
                # Try to find matching bracket
                depth = 0
                end_pos = -1
                for j in range(i, len(text)):
                    if text[j] == '[':
                        depth += 1
                    elif text[j] == ']':
                        depth -= 1
                        if depth == 0:
                            end_pos = j
                            break

                if end_pos > i:
                    potential_json = text[i:end_pos + 1]

                    # Try direct parsing first
                    try:
                        result = json.loads(potential_json)
                        if isinstance(result, list) and len(result) > 0:
                            # Check if items look like workflow steps
                            if isinstance(result[0], dict):
                                candidates.append(result)
                                continue
                    except json.JSONDecodeError as e:
                        last_error = str(e)

                    # Try with cleanup for common LLM mistakes
                    try:
                        cleaned_json = self._cleanup_llm_json(potential_json)
                        result = json.loads(cleaned_json)
                        if isinstance(result, list) and len(result) > 0:
                            if isinstance(result[0], dict):
                                logger.info("Bracket matching succeeded after JSON cleanup")
                                candidates.append(result)
                    except json.JSONDecodeError as e:
                        last_error = str(e)
                        continue

        # Return the longest valid array
        if candidates:
            return max(candidates, key=len)

        # Log the last error for debugging
        if last_error:
            logger.warning(f"Bracket matching failed with last error: {last_error}")
        return None

    def _parse_text_format_steps(self, text: str) -> Optional[List[Dict[str, Any]]]:
        """Parse workflow steps from numbered or bulleted text format."""
        import re

        steps = []
        lines = text.strip().split('\n')

        # Pattern for numbered steps: "1. Step Name: Description" or "Step 1: Name - Description"
        step_patterns = [
            r'^\s*(\d+)[\.\)]\s*(.+?)(?::\s*(.+))?$',  # "1. Name: Description" or "1) Name: Description"
            r'^\s*Step\s*(\d+)[:\s]+(.+?)(?:\s*[-:]\s*(.+))?$',  # "Step 1: Name - Description"
            r'^\s*[-*•]\s*(.+?)(?::\s*(.+))?$',  # "- Name: Description" or "* Name: Description"
        ]

        for line in lines:
            line = line.strip()
            if not line or line.startswith('#'):
                continue

            for pattern in step_patterns:
                match = re.match(pattern, line, re.IGNORECASE)
                if match:
                    groups = match.groups()
                    if len(groups) >= 2:
                        # Handle different patterns
                        if groups[0] and groups[0].isdigit():
                            # Numbered pattern
                            label = groups[1].strip() if groups[1] else f"Step {groups[0]}"
                            description = groups[2].strip() if len(groups) > 2 and groups[2] else ""
                        else:
                            # Bulleted pattern
                            label = groups[0].strip() if groups[0] else "Step"
                            description = groups[1].strip() if len(groups) > 1 and groups[1] else ""

                        if label:
                            steps.append({
                                "label": label,
                                "description": description,
                                "type": "task"
                            })
                    break

        # Only return if we found meaningful steps (at least 3)
        if len(steps) >= 3:
            return steps
        return None

    async def _generate_with_adapter(self, request: LLMRequest, model: str, provider: ModelProvider,
                                     api_key: Optional[str] = None) -> LLMResponse:
        """
        Generate using existing adapters from Community/Business/Enterprise editions.

        Uses _AdapterProvider from service.py for cached adapter instances,
        avoiding the create/initialize/shutdown cycle on every call.
        Falls back to direct adapter instantiation for providers not in _AdapterProvider.
        """
        try:
            # Try the cached adapter pool first
            from llm.service import _AdapterProvider
            # An organisation's own key is passed only when it pays; a platform call is unchanged.
            adapter = await (_AdapterProvider.get(provider, api_key=api_key) if api_key
                             else _AdapterProvider.get(provider))

            if adapter is None:
                # For HuggingFace or other providers without ToolCallingMixin,
                # fall back to direct instantiation
                adapter = await (self._create_direct_adapter(provider, api_key=api_key) if api_key
                                 else self._create_direct_adapter(provider))
                if adapter is None:
                    raise ValueError(f"No adapter available for {provider.value}")

                # Direct adapters need explicit start and cleanup
                await adapter.start()
                try:
                    return await self._execute_adapter_chat(adapter, request, model, provider)
                finally:
                    await adapter.stop()
            else:
                # Cached adapter — no init/shutdown needed
                return await self._execute_adapter_chat(adapter, request, model, provider)

        except PHIEgressRefused:
            raise
        except Exception as e:
            if api_key:
                # A call on the organisation's own key fails as such, with no provider text (it
                # may echo the key), and is never retried on the platform's key.
                from llm.org_keys import OrgKeyCallFailed
                logger.warning("%s generation on an organisation key failed (%s)",
                               provider.value, type(e).__name__)
                if isinstance(e, OrgKeyCallFailed):
                    raise
                raise OrgKeyCallFailed(provider.value) from None
            if isinstance(e, ImportError):
                logger.error(f"Could not import adapter for {provider.value}: {e}")
                raise ValueError(f"Adapter for {provider.value} not available: {e}")
            # WARNING, not ERROR: this re-raises immediately, and the caller
            # logs the failure at the point where it decides whether the
            # request is actually lost. Logging ERROR here double-reported
            # every recovered fallback.
            logger.warning(f"{provider.value} generation failed: {e}")
            raise

    def _keyed_adapter(self, provider: ModelProvider, api_key: Optional[str], purpose: str):
        """A DeepSeek or DashScope adapter on ``api_key`` (an organisation's own key), else on the
        platform's environment key, which the adapter reads itself."""
        from adapters.models import AdapterConfig, AdapterCategory

        config = dict(name=f"{provider.value}-{purpose}", version="1.0.0", category=AdapterCategory.AI,
                      timeout_seconds=120.0)
        if api_key:
            config.update(api_key=api_key, credentials={"api_key": api_key})
        try:
            if provider == ModelProvider.DEEPSEEK:
                from adapters.implementations.ai.deepseek_adapter import DeepSeekAdapter
                return DeepSeekAdapter(AdapterConfig(**config))
            if provider == ModelProvider.DASHSCOPE:
                from business_adapters.implementations.ai.dashscope_adapter import DashScopeAdapter
                return DashScopeAdapter(AdapterConfig(**config))
        except ImportError:
            return None
        return None

    async def _create_direct_adapter(self, provider: ModelProvider, api_key: Optional[str] = None):
        """Create a one-off adapter for providers not in _AdapterProvider."""
        if provider in (ModelProvider.DEEPSEEK, ModelProvider.DASHSCOPE):
            return self._keyed_adapter(provider, api_key, "gen")
        try:
            if provider == ModelProvider.HUGGINGFACE:
                from adapters.implementations.ai.huggingface_adapter import HuggingFaceAdapter
                from adapters.models import AdapterConfig, AdapterCategory
                return HuggingFaceAdapter(AdapterConfig(
                    name="huggingface-gen",
                    version="1.0.0",
                    category=AdapterCategory.AI,
                    credentials={},
                ))
        except ImportError:
            pass
        return None

    async def _execute_adapter_chat(self, adapter, request: LLMRequest, model: str, provider: ModelProvider) -> LLMResponse:
        """Execute a chat request through an adapter and return LLMResponse."""
        from adapters.models import AdapterRequest

        messages = []
        if request.system_prompt:
            messages.append({"role": "system", "content": request.system_prompt})
        messages.append({"role": "user", "content": request.prompt})

        adapter_request = AdapterRequest(
            capability=resolve_chat_capability(adapter),
            parameters={
                "model": model,
                "messages": messages,
                "max_tokens": request.max_tokens or 1024,
                "temperature": request.temperature or 0.7,
                "stream": request.stream or False
            }
        )

        # Through handle_request (metrics, the per-minute limit), attempted once (the caller's
        # fallback chain is the retry), raising the adapter's own exception as the direct call did.
        adapter_request.max_attempts = 1
        adapter_request.raise_errors = True
        response = await adapter.handle_request(adapter_request)
        if getattr(response, "status", "success") == "error":
            # An error must reach the caller (fallback chain, turn ladder), not
            # become an empty "successful" answer (spec §7.3 R9).
            raise RuntimeError(f"{provider.value} adapter error: {response.error or 'no detail'}")

        # Extract text from response - handle different adapter formats
        text = ""
        if response.data:
            if "choices" in response.data:
                text = response.data["choices"][0]["message"]["content"]
            elif "response" in response.data:
                text = response.data["response"]
            elif "text" in response.data:
                text = response.data["text"]
            elif "content" in response.data:
                text = response.data["content"]

        logger.info(f"Extracted {len(text)} chars from {provider.value} response")

        return LLMResponse(
            text=text,
            model_used=model,
            provider=provider,
            tier=classify_model_tier(model),
            tokens_used=response.tokens_used or 0,
            cost=response.cost or 0.0,
            metadata=response.metadata or {}
        )
    
    async def get_available_models(self) -> List[ModelInfo]:
        """Get all available models across all providers."""
        from llm.model_selection import _estimate_model_size_billions

        models = []

        # Get Ollama models
        # R-04: under PHI mode the dropdown must not advertise a provider
        # that every call would refuse.
        ollama_models = await self._get_ollama_models() if self._phi_allows("ollama") else []
        for model_name in ollama_models:
            size = _estimate_model_size_billions(model_name)
            models.append(ModelInfo(
                name=model_name,
                provider=ModelProvider.OLLAMA,
                tier=classify_model_tier(model_name),
                cost_per_1k_tokens=0.0,
                supports_streaming=True,
                description=f"Local Ollama model: {model_name}",
                local=True,
                parameter_size=f"{size}B" if size else None,
            ))

        # Get vLLM models (auto-discover from running vLLM server at VLLM_URL)
        # Names are emitted with the vllm: prefix so selection routes through VLLMAdapter.
        vllm_models = await self._get_vllm_models() if self._phi_allows("vllm") else []
        for model_name in vllm_models:
            size = _estimate_model_size_billions(model_name)
            models.append(ModelInfo(
                name=f"vllm:{model_name}",
                provider=ModelProvider.VLLM,
                tier=classify_model_tier(model_name),
                cost_per_1k_tokens=0.0,
                supports_streaming=True,
                supports_json_mode=True,
                description=f"Local vLLM model: {model_name}",
                local=True,
                parameter_size=f"{size}B" if size else None,
            ))

        # Add known API models (shown in dropdown for all editions)
        # Users will be prompted for API keys when they select these models
        api_models = [
            # Anthropic Claude models
            ("claude-3-haiku", ModelProvider.ANTHROPIC),
            ("claude-3-sonnet", ModelProvider.ANTHROPIC),
            ("claude-3-opus", ModelProvider.ANTHROPIC),

            # OpenAI models
            ("gpt-3.5-turbo", ModelProvider.OPENAI),
            ("gpt-4", ModelProvider.OPENAI),
            ("gpt-4-turbo", ModelProvider.OPENAI),

            # Google Gemini models (Direct API via Google AI Studio)
            ("gemini-2.0-flash", ModelProvider.GEMINI),
            ("gemini-1.5-pro", ModelProvider.GEMINI),
            ("gemini-pro", ModelProvider.GEMINI),

            # Google Gemini models (via GCP Vertex AI)
            ("gemini-2.0-flash-vertex", ModelProvider.VERTEX_AI),
            ("gemini-1.5-pro-vertex", ModelProvider.VERTEX_AI),

            # Cohere models
            ("command", ModelProvider.COHERE),
            ("command-light", ModelProvider.COHERE),

            # DeepSeek models
            ("deepseek-chat", ModelProvider.DEEPSEEK),
            ("deepseek-reasoner", ModelProvider.DEEPSEEK),

            # DashScope (Qwen) models
            ("qwen-turbo", ModelProvider.DASHSCOPE),
            ("qwen-plus", ModelProvider.DASHSCOPE),
            ("qwen-max", ModelProvider.DASHSCOPE),
            ("qwen-long", ModelProvider.DASHSCOPE),
        ]
        # The Gemini models with a cited price, direct and on Vertex
        for gemini in model_prices.GEMINI_MODELS:
            api_models += [(gemini, ModelProvider.GEMINI), (f"{gemini}-vertex", ModelProvider.VERTEX_AI)]

        for model_name, provider in api_models:
            if not self._phi_allows(provider.value):
                continue  # R-04
            if self._is_provider_configured(provider):
                models.append(ModelInfo(
                    name=model_name,
                    provider=provider,
                    tier=classify_model_tier(model_name),
                    cost_per_1k_tokens=self._rate_per_1k(model_name),
                    supports_streaming=True,
                    supports_json_mode=provider in [ModelProvider.OPENAI, ModelProvider.ANTHROPIC, ModelProvider.DEEPSEEK, ModelProvider.DASHSCOPE, ModelProvider.VLLM],
                    description=f"{provider.value} model: {model_name}",
                    local=False,
                ))

        return models
    
    async def estimate_cost(self, prompt: str, model: str) -> CostEstimate:
        """Estimate cost before generation."""
        # Rough token estimation (1 token H 4 chars)
        estimated_tokens = len(prompt) // 4 + 500  # Input + expected output
        
        provider = get_provider_from_model(model)
        cost_per_1k = self._rate_per_1k(model)
        estimated_cost = (estimated_tokens / 1000) * cost_per_1k
        
        return CostEstimate(
            estimated_tokens=estimated_tokens,
            estimated_cost=estimated_cost,
            model=model,
            provider=provider,
            confidence=0.7
        )
    
    async def _get_ollama_models(self) -> List[str]:
        """Get available Ollama models (5-minute TTL cache)."""
        import time
        now = time.time()
        if self._available_models_cache is not None and (now - self._models_cache_time) < 300:
            return self._available_models_cache

        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                response = await client.get(f"{self.ollama_url}/api/tags")
                if response.status_code == 200:
                    data = response.json()
                    models = data.get("models", [])
                    self._available_models_cache = [model["name"] for model in models]
                    self._models_cache_time = now
                    logger.info(f"Available Ollama models: {self._available_models_cache}")
                    return self._available_models_cache
        except Exception as e:
            logger.warning(f"Failed to get Ollama models: {e}")

        self._available_models_cache = []
        # Use short TTL (30s) for failures so recovery is fast
        self._models_cache_time = now - 270
        return self._available_models_cache

    async def _get_vllm_models(self) -> List[str]:
        """Get available vLLM models (5-minute TTL cache)."""
        import time
        now = time.time()
        if self._vllm_models_cache is not None and (now - self._vllm_models_cache_time) < 300:
            return self._vllm_models_cache

        try:
            base = self.vllm_url.rstrip("/")
            if not base.endswith("/v1"):
                base = f"{base}/v1"
            headers = {"Authorization": f"Bearer {self.vllm_api_key}"} if self.vllm_api_key else {}
            async with httpx.AsyncClient(timeout=10.0) as client:
                response = await client.get(f"{base}/models", headers=headers)
                if response.status_code == 200:
                    data = response.json()
                    self._vllm_models_cache = [m["id"] for m in data.get("data", []) if m.get("id")]
                    self._vllm_models_cache_time = now
                    logger.info(f"Available vLLM models: {self._vllm_models_cache}")
                    return self._vllm_models_cache
        except Exception as e:
            logger.warning(f"Failed to get vLLM models: {e}")

        self._vllm_models_cache = []
        self._vllm_models_cache_time = now - 270
        return self._vllm_models_cache

    def _phi_endpoint_for(self, provider: ModelProvider) -> Optional[str]:
        if provider == ModelProvider.OLLAMA:
            return self.ollama_url
        if provider == ModelProvider.VLLM:
            return self.vllm_url
        return None

    @staticmethod
    def _phi_allows(provider: str) -> bool:
        """R-04: True unless PHI mode is on and `provider` is not allowlisted."""
        return not phi_mode_on() or provider in phi_allowed_providers()

    async def _pick_fallback_local_model(self, exclude: Optional[str] = None) -> Optional[str]:
        """Pick a locally-served fallback model (vLLM preferred, then Ollama).

        Preference order per LLM_FALLBACK_AND_ORG_SETTINGS_SPEC:
        1. Configured DEFAULT_LLM_MODEL when locally servable — a 'vllm:'-prefixed
           model served by vLLM, or a pulled Ollama model.
        2. First available vLLM model (returned 'vllm:'-prefixed so it routes
           through the adapter path unchanged; VLLMAdapter strips the prefix).
        3. First pulled Ollama model.
        Never returns `exclude` (the model whose generation just failed).
        Returns None when nothing local is available.
        """
        # get_environment_default_model + is_ollama_model are already imported at
        # module scope (top of file); the local re-import shadowed them (ruff F811).
        # R-04: a fallback never crosses from an allowlisted provider to one
        # that is not. Under PHI mode each local pool exists only if allowed.
        vllm_available = await self._get_vllm_models() if self._phi_allows("vllm") else []
        ollama_available = await self._get_ollama_models() if self._phi_allows("ollama") else []

        configured = get_environment_default_model()
        if configured and configured != exclude:
            if configured.lower().startswith("vllm:"):
                if configured.split(":", 1)[1] in vllm_available:
                    return configured
            elif is_ollama_model(configured) and configured in ollama_available:
                return configured

        for vllm_model in vllm_available:
            candidate = f"vllm:{vllm_model}"
            if candidate != exclude:
                return candidate
        for ollama_model in ollama_available:
            if ollama_model != exclude:
                return ollama_model
        return None

    @staticmethod
    def _prefers_vllm_model(*settings_objects: Any) -> bool:
        """True when any user/org model preference names a `vllm:` model."""
        for settings in settings_objects:
            if settings is None:
                continue
            values = settings.values() if isinstance(settings, dict) else vars(settings).values()
            if any(isinstance(v, str) and v.lower().startswith("vllm:") for v in values):
                return True
        return False

    def _is_api_model(self, model: str) -> bool:
        """Check if model requires API access (cloud or self-hosted)."""
        model_lower = model.lower()
        if model_lower.startswith("vllm:"):
            return True
        return any(x in model_lower for x in [
            "claude", "gpt", "gemini", "command",
            "deepseek-chat", "deepseek-reasoner",
            "qwen-turbo", "qwen-plus", "qwen-max", "qwen-long",
        ])

    def _is_cloud_environment(self) -> bool:
        """Check if running in a cloud environment (GCP Cloud Run, GCE, etc.)

        On Cloud Run, Ollama is NOT available because there's no localhost:11434.
        This helps us avoid pointless fallback attempts.
        """
        import os
        # Cloud Run environment variables
        if os.environ.get('K_SERVICE'):
            return True
        if os.environ.get('CLOUD_RUN_JOB'):
            return True
        # GCE metadata indicator
        if os.environ.get('GCE_METADATA_HOST'):
            return True
        # Generic cloud indicator (can be set in deployment)
        if os.environ.get('CLOUD_ENVIRONMENT'):
            return True
        # AWS indicators
        if os.environ.get('AWS_LAMBDA_FUNCTION_NAME'):
            return True
        if os.environ.get('AWS_EXECUTION_ENV'):
            return True
        return False
    
    def _is_provider_configured(self, provider: ModelProvider) -> bool:
        """
        Check if a provider is configured with API keys.

        Returns True to show all models in the dropdown.
        Users will be prompted for API keys when they try to use them.
        """
        # Show all models in dropdown regardless of configuration status
        # This allows users to see what's available and configure as needed
        return True
    
    def _steps_to_text(self, steps: Union[List[WorkflowStep], List[Dict[str, Any]]]) -> str:
        """Convert workflow steps to text.

        Handles both WorkflowStep objects and dictionaries (from JSON parsing).
        """
        if not steps:
            return ""

        lines = ["Generated workflow steps:"]
        for i, step in enumerate(steps, 1):
            # Handle both dictionary and object formats
            if isinstance(step, dict):
                label = step.get("label", step.get("name", f"Step {i}"))
                description = step.get("description", step.get("action", ""))
            else:
                label = getattr(step, "label", getattr(step, "name", f"Step {i}"))
                description = getattr(step, "description", None) or getattr(step, "action", "")
            lines.append(f"{i}. {label}: {description}")

        return "\n".join(lines)
    
    def _calculate_cost(self, model: str, tokens: int) -> float:
        """Calculate cost for token usage."""
        return (tokens / 1000) * self._rate_per_1k(model)

    def _rate_per_1k(self, model: str) -> float:
        """USD per 1K tokens. A model in llm/model_prices is priced at its output rate, since
        the response carries only a total; any other from this engine's own table."""
        cited = model_prices.price_per_million(model)
        if cited is not None:
            return cited[1] / 1000
        return self.pricing.get(model, 0.0)