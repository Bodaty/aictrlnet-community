"""CrewAI agent adapter with cascading model source integration."""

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


class CascadingCrewAILLM(ServiceLLM):
    """CrewAI model calls, through the platform's LLM service (llm_bridge)."""

    framework = "CrewAI"

    async def complete(self, prompt: str, **kwargs) -> str:
        """Complete a prompt for CrewAI."""
        return await self.generate_text(prompt, **kwargs)

    async def run_task(self, task: str, context: Dict[str, Any] = None) -> str:
        """Run a task for CrewAI agents."""
        # Format task with context
        if context:
            prompt = f"Task: {task}\nContext: {context}\nResponse:"
        else:
            prompt = f"Task: {task}\nResponse:"

        return await self.complete(prompt)


class CrewAIAdapter(AgenticAIAdapter):
    """CrewAI agent adapter implementation."""
    
    def __init__(self, config: Optional[AdapterConfig] = None):
        """Initialize CrewAI adapter."""
        if not config:
            config = AdapterConfig(
                name="crewai",
                type="crewai",
                category=AdapterCategory.AI_AGENT,
                edition=Edition.COMMUNITY
            )
        super().__init__(config)
        self._crewai_available = self._check_crewai_available()
        
    def _check_crewai_available(self) -> bool:
        """Check if CrewAI is available."""
        try:
            # Check for CrewAI installation
            import crewai
            return True
        except ImportError:
            return False
    
    async def initialize(self) -> None:
        """Initialize the CrewAI adapter."""
        self.status = "ready"
        logger.info("CrewAI adapter initialized")
    
    async def shutdown(self):
        """Clean shutdown of CrewAI adapter."""
        logger.info("Shutting down CrewAI adapter")
    
    async def get_agent_state(self, agent: Any) -> Dict[str, Any]:
        """Get current state of the CrewAI agent."""
        if isinstance(agent, dict):
            return {
                "type": agent.get("type", "unknown"),
                "status": "active",
                "crew": agent.get("crew", {}),
                "agents": agent.get("agents", []),
                "config": agent.get("config", {})
            }
        return {"status": "unknown"}
    
    def get_capabilities(self) -> List[Any]:
        """Return CrewAI adapter capabilities."""
        from adapters.models import AdapterCapability
        return [
            AdapterCapability(
                name="create_agent",
                description="Create a CrewAI agent",
                required_parameters=["config"],
                optional_parameters=["role", "goal", "backstory"]
            ),
            AdapterCapability(
                name="execute_agent",
                description="Execute CrewAI agent",
                required_parameters=["agent", "input"],
                optional_parameters=["tasks"]
            )
        ]
    
    async def execute(self, request: Any) -> Any:
        """Execute a request using CrewAI adapter."""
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
        """Create a CrewAI agent instance with cascading model access."""
        if not self._crewai_available:
            # Try to use cascading LLM even without full CrewAI
            try:
                cascading_llm = CascadingCrewAILLM()
                return {
                    "type": "cascading_crewai_agent",
                    "llm": cascading_llm,
                    "config": config,
                    "created_at": datetime.utcnow().isoformat()
                }
            except Exception as e:
                return cascade_failed_agent("CrewAI", e)
        
        try:
            # Use cascading LLM for CrewAI
            llm = CascadingCrewAILLM()
            
            # Create CrewAI-style agent with cascading LLM
            return {
                "type": "crewai_agent",
                "llm": llm,
                "role": config.get("role", "Assistant"),
                "goal": config.get("goal", "Help users"),
                "backstory": config.get("backstory", "I am a helpful assistant"),
                "tools": config.get("tools", []),
                "created_at": datetime.utcnow().isoformat()
            }
            
        except Exception as e:
            log_failure(logger, "create CrewAI agent", e)
            return {
                "type": "error",
                "error": str(e)
            }
    
    async def execute_agent(self, agent: Any, request: Dict[str, Any]) -> Dict[str, Any]:
        """Execute a CrewAI agent task."""
        start_time = datetime.utcnow()
        
        if isinstance(agent, dict) and agent.get("type") == "error":
            return {
                "error": agent.get("error", "Agent creation failed"),
                "status": "failed"
            }
        
        # Handle execution request
        operation = request.get("operation", "execute")
        
        if operation not in ["execute", "task", "complete"]:
            return {
                "error": f"Unsupported operation: {operation}",
                "status": "failed"
            }
        
        if isinstance(agent, dict) and agent.get("type") == "cascading_crewai_agent":
            # Use cascading LLM directly
            cascading_llm = agent.get("llm")
            if cascading_llm:
                try:
                    # CrewAI-style task execution
                    task = request.get("task", request.get("input", ""))
                    context = request.get("context", {})
                    output = await cascading_llm.run_task(task, context)
                    
                    duration_ms = (datetime.utcnow() - start_time).total_seconds() * 1000
                    
                    return {
                        "output": output,
                        "duration_ms": duration_ms,
                        "model_source": getattr(cascading_llm, 'last_model', None) or 'unknown',
                        "agent_type": "crewai"
                    }
                except Exception as e:
                    log_failure(logger, "Cascading CrewAI execution", e)
                    return cascade_failed_run("CrewAI", e, start_time)
        
        
        # Real CrewAI execution would go here
        return {
            "error": "CrewAI execution not implemented",
            "status": "failed"
        }
    
    async def health_check(self) -> Dict[str, Any]:
        """Check CrewAI adapter health."""
        return {
            "status": "healthy",
            "crewai_available": self._crewai_available,
            "adapter": "crewai"
        }