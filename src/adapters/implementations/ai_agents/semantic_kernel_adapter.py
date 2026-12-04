"""Semantic Kernel agent adapter with cascading model source integration."""

import asyncio
import logging
from typing import Dict, Any, List, Optional
from datetime import datetime

from adapters.agentic_ai_adapter import AgenticAIAdapter
from adapters.implementations.ai_agents.cascade_errors import cascade_failed_agent, cascade_failed_run
from adapters.implementations.ai_agents.llm_bridge import ServiceLLM
from adapters.models import AdapterConfig, AdapterCategory, Edition
from adapters.registry import adapter_registry
from core.error_refs import log_failure

logger = logging.getLogger(__name__)


class CascadingSemanticKernelLLM(ServiceLLM):
    """Semantic Kernel model calls, through the platform's LLM service (llm_bridge)."""

    framework = "Semantic Kernel"

    async def invoke_semantic_function(self, function_name: str, context: Dict[str, Any], **kwargs) -> str:
        """Invoke a semantic function."""
        return await self.generate_text(self._build_semantic_prompt(function_name, context), **kwargs)

    def _build_semantic_prompt(self, function_name: str, context: Dict[str, Any]) -> str:
        """Build prompt for semantic function."""
        # Semantic Kernel style prompt building
        prompt_parts = [f"Function: {function_name}"]

        if "input" in context:
            prompt_parts.append(f"Input: {context['input']}")

        if "variables" in context:
            for key, value in context["variables"].items():
                prompt_parts.append(f"{key}: {value}")

        prompt_parts.append("Output:")
        return "\n".join(prompt_parts)


class SemanticKernelAdapter(AgenticAIAdapter):
    """Semantic Kernel agent adapter implementation."""
    
    def __init__(self, config: Optional[AdapterConfig] = None):
        """Initialize Semantic Kernel adapter."""
        if not config:
            config = AdapterConfig(
                name="semantic-kernel",
                type="semantic_kernel",
                category=AdapterCategory.AI_AGENT,
                edition=Edition.COMMUNITY
            )
        super().__init__(config)
        self._sk_available = self._check_sk_available()
        
    def _check_sk_available(self) -> bool:
        """Check if Semantic Kernel is available."""
        try:
            # Check for Semantic Kernel installation
            import semantic_kernel
            return True
        except ImportError:
            return False
    
    async def shutdown(self):
        """Clean shutdown of Semantic Kernel adapter."""
        logger.info("Shutting down Semantic Kernel adapter")
    
    async def create_agent(self, config: Dict[str, Any]) -> Any:
        """Create a Semantic Kernel agent instance with cascading model access."""
        if not self._sk_available:
            # Try to use cascading LLM even without full Semantic Kernel
            try:
                cascading_llm = CascadingSemanticKernelLLM()
                return {
                    "type": "cascading_sk_agent",
                    "llm": cascading_llm,
                    "config": config,
                    "created_at": datetime.utcnow().isoformat()
                }
            except Exception as e:
                return cascade_failed_agent("Semantic Kernel", e)
        
        try:
            # Use cascading LLM for Semantic Kernel
            llm = CascadingSemanticKernelLLM()
            
            # Create SK-style agent with cascading LLM
            return {
                "type": "sk_agent",
                "llm": llm,
                "skills": config.get("skills", []),
                "plugins": config.get("plugins", []),
                "memory": config.get("memory", {}),
                "planner": config.get("planner", None),
                "created_at": datetime.utcnow().isoformat()
            }
            
        except Exception as e:
            log_failure(logger, "create Semantic Kernel agent", e)
            return {
                "type": "error",
                "error": str(e)
            }
    
    async def execute_agent(self, agent: Any, request: Dict[str, Any]) -> Dict[str, Any]:
        """Execute a Semantic Kernel agent task."""
        start_time = datetime.utcnow()
        
        if isinstance(agent, dict) and agent.get("type") == "error":
            return {
                "error": agent.get("error", "Agent creation failed"),
                "status": "failed"
            }
        
        # Handle execution request
        operation = request.get("operation", "execute")
        
        if operation not in ["execute", "invoke", "run"]:
            return {
                "error": f"Unsupported operation: {operation}",
                "status": "failed"
            }
        
        if isinstance(agent, dict) and agent.get("type") == "cascading_sk_agent":
            # Use cascading LLM directly
            cascading_llm = agent.get("llm")
            if cascading_llm:
                try:
                    # Semantic Kernel style execution
                    function_name = request.get("function", "default")
                    context = {
                        "input": request.get("input", ""),
                        "variables": request.get("variables", {})
                    }
                    
                    output = await cascading_llm.invoke_semantic_function(function_name, context)
                    
                    duration_ms = (datetime.utcnow() - start_time).total_seconds() * 1000
                    
                    return {
                        "output": output,
                        "duration_ms": duration_ms,
                        "model_source": getattr(cascading_llm, 'last_model', None) or 'unknown',
                        "agent_type": "semantic_kernel"
                    }
                except Exception as e:
                    log_failure(logger, "Cascading Semantic Kernel execution", e)
                    return cascade_failed_run("Semantic Kernel", e, start_time)
        
        
        # Real Semantic Kernel execution would go here
        return {
            "error": "Semantic Kernel execution not implemented",
            "status": "failed"
        }
    
    async def health_check(self) -> Dict[str, Any]:
        """Check Semantic Kernel adapter health."""
        return {
            "status": "healthy",
            "sk_available": self._sk_available,
            "adapter": "semantic_kernel"
        }
    
    def get_capabilities(self) -> List[Any]:
        """Return Semantic Kernel adapter capabilities for discovery."""
        from adapters.models import AdapterCapability
        
        # Return capabilities that work in discovery mode
        capabilities = [
            AdapterCapability(
                name="create_kernel",
                description="Create a Semantic Kernel instance with plugins and memory",
                required_parameters=["kernel_config"],
                optional_parameters=["plugins", "memory_store", "planner_type"]
            ),
            AdapterCapability(
                name="execute_semantic_function",
                description="Execute a semantic function with prompt engineering",
                required_parameters=["function_name", "input"],
                optional_parameters=["context", "settings", "skill_name"]
            ),
            AdapterCapability(
                name="orchestrate_plan",
                description="Create and execute multi-step plans using SK planner",
                required_parameters=["goal"],
                optional_parameters=["max_steps", "planner_type", "available_functions"]
            ),
            AdapterCapability(
                name="manage_plugins",
                description="Load and manage Semantic Kernel plugins/skills",
                required_parameters=["plugin_name"],
                optional_parameters=["plugin_path", "plugin_config"]
            ),
            AdapterCapability(
                name="memory_operations",
                description="Store and retrieve information from semantic memory",
                required_parameters=["operation", "data"],
                optional_parameters=["collection", "relevance_threshold"]
            )
        ]
        
        # In discovery mode, indicate these are available without configuration
        if hasattr(self.config, 'custom_config') and self.config.custom_config.get('discovery_only'):
            for cap in capabilities:
                cap.available_without_config = True
                cap.description += " (Available via cascading to configured LLMs)"
        
        return capabilities