"""AutoGen agent adapter with cascading model source integration."""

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


class CascadingAutoGenLLM(ServiceLLM):
    """AutoGen model calls, through the platform's LLM service (llm_bridge)."""

    framework = "AutoGen"

    async def create_completion(self, messages: List[Dict[str, str]], **kwargs) -> str:
        """Create chat completion for AutoGen agents."""
        return await self.chat_text(messages, **kwargs)

    def get_config(self) -> Dict[str, Any]:
        """Get config for AutoGen compatibility."""
        return {
            "api_type": "custom",
            "model": "cascading-model",
            "api_base": "internal",
            "api_version": "2024-01-01"
        }


class AutoGenAdapter(AgenticAIAdapter):
    """AutoGen agent adapter implementation."""
    
    def __init__(self, config: Optional[AdapterConfig] = None):
        """Initialize AutoGen adapter."""
        if not config:
            config = AdapterConfig(
                name="autogen",
                type="autogen",
                category=AdapterCategory.AI_AGENT,
                edition=Edition.COMMUNITY
            )
        super().__init__(config)
        self._autogen_available = self._check_autogen_available()
        
    def _check_autogen_available(self) -> bool:
        """Check if AutoGen is available."""
        try:
            # Check for AutoGen installation
            import autogen
            return True
        except ImportError:
            return False
    
    async def initialize(self) -> None:
        """Initialize the AutoGen adapter."""
        self.status = "ready"
        logger.info("AutoGen adapter initialized")
    
    async def shutdown(self):
        """Clean shutdown of AutoGen adapter."""
        logger.info("Shutting down AutoGen adapter")
    
    async def get_agent_state(self, agent: Any) -> Dict[str, Any]:
        """Get current state of the AutoGen agent."""
        if isinstance(agent, dict):
            return {
                "type": agent.get("type", "unknown"),
                "status": "active",
                "agents": agent.get("agents", []),
                "config": agent.get("config", {})
            }
        return {"status": "unknown"}
    
    def get_capabilities(self) -> List[Any]:
        """Return AutoGen adapter capabilities."""
        from adapters.models import AdapterCapability
        return [
            AdapterCapability(
                name="create_agent",
                description="Create an AutoGen agent",
                required_parameters=["config"],
                optional_parameters=["agent_type", "llm_config"]
            ),
            AdapterCapability(
                name="execute_agent",
                description="Execute AutoGen agent",
                required_parameters=["agent", "input"],
                optional_parameters=["rounds"]
            )
        ]
    
    async def execute(self, request: Any) -> Any:
        """Execute a request using AutoGen adapter."""
        from adapters.models import AdapterRequest, AdapterResponse
        
        # Handle different request types
        if hasattr(request, 'operation'):
            operation = request.operation
        elif isinstance(request, dict):
            operation = request.get('operation', 'execute')
        else:
            operation = 'execute'
        
        if operation == 'create_agent':
            agent = await self.create_agent(request.parameters if hasattr(request, 'parameters') else request)
            return AdapterResponse(
                success=True,
                data=agent,
                adapter_id=self.id
            )
        elif operation == 'execute_agent':
            params = request.parameters if hasattr(request, 'parameters') else request
            result = await self.execute_agent(params.get('agent'), params)
            return AdapterResponse(
                success=not result.get('error'),
                data=result,
                adapter_id=self.id,
                error=result.get('error')
            )
        else:
            return AdapterResponse(
                success=False,
                error=f"Unknown operation: {operation}",
                adapter_id=self.id
            )
    
    async def create_agent(self, config: Dict[str, Any]) -> Any:
        """Create an AutoGen agent instance with cascading model access."""
        if not self._autogen_available:
            # Try to use cascading LLM even without full AutoGen
            try:
                cascading_llm = CascadingAutoGenLLM()
                return {
                    "type": "cascading_autogen_agent",
                    "llm": cascading_llm,
                    "config": config,
                    "created_at": datetime.utcnow().isoformat()
                }
            except Exception as e:
                return cascade_failed_agent("AutoGen", e)
        
        try:
            # Use cascading LLM for AutoGen
            llm = CascadingAutoGenLLM()
            
            # Create AutoGen-style agent with cascading LLM
            return {
                "type": "autogen_agent",
                "llm": llm,
                "llm_config": llm.get_config(),
                "name": config.get("name", "AutoGen Agent"),
                "system_message": config.get("system_message", "You are a helpful assistant"),
                "max_consecutive_auto_reply": config.get("max_consecutive_auto_reply", 10),
                "human_input_mode": config.get("human_input_mode", "NEVER"),
                "created_at": datetime.utcnow().isoformat()
            }
            
        except Exception as e:
            log_failure(logger, "create AutoGen agent", e)
            return {
                "type": "error",
                "error": str(e)
            }
    
    async def execute_agent(self, agent: Any, request: Dict[str, Any]) -> Dict[str, Any]:
        """Execute an AutoGen agent task."""
        start_time = datetime.utcnow()
        
        if isinstance(agent, dict) and agent.get("type") == "error":
            return {
                "error": agent.get("error", "Agent creation failed"),
                "status": "failed"
            }
        
        # Handle execution request
        operation = request.get("operation", "execute")
        
        if operation not in ["execute", "chat", "complete"]:
            return {
                "error": f"Unsupported operation: {operation}",
                "status": "failed"
            }
        
        if isinstance(agent, dict) and agent.get("type") == "cascading_autogen_agent":
            # Use cascading LLM directly
            cascading_llm = agent.get("llm")
            if cascading_llm:
                try:
                    # AutoGen-style conversation
                    messages = request.get("messages", [])
                    if not messages and request.get("input"):
                        messages = [{"role": "user", "content": request.get("input")}]
                    
                    output = await cascading_llm.create_completion(messages)
                    
                    duration_ms = (datetime.utcnow() - start_time).total_seconds() * 1000
                    
                    return {
                        "output": output,
                        "duration_ms": duration_ms,
                        "model_source": getattr(cascading_llm, 'last_model', None) or 'unknown',
                        "agent_type": "autogen"
                    }
                except Exception as e:
                    log_failure(logger, "Cascading AutoGen execution", e)
                    return cascade_failed_run("AutoGen", e, start_time)
        
        
        # Real AutoGen execution would go here
        return {
            "error": "AutoGen execution not implemented",
            "status": "failed"
        }
    
    async def health_check(self) -> Dict[str, Any]:
        """Check AutoGen adapter health."""
        return {
            "status": "healthy",
            "autogen_available": self._autogen_available,
            "adapter": "autogen"
        }