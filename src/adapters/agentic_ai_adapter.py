"""Base adapter class for all AI agent framework adapters."""

import asyncio
import logging
from abc import abstractmethod
from typing import Any, Dict, List, Optional, Union
from datetime import datetime
import json

from .base_adapter import BaseAdapter
from .models import (
    AdapterConfig, AdapterCapability, AdapterRequest,
    AdapterResponse, AdapterStatus
)
from core.error_refs import log_failure
# These would be imported in a full implementation
# For now, we'll handle licensing at the adapter level
# from core.database import get_db
# from sqlalchemy.ext.asyncio import AsyncSession
# from services.usage_tracker import usage_tracker
# from services.license_enforcer import license_enforcer, LimitType


logger = logging.getLogger(__name__)


class AgenticAIAdapter(BaseAdapter):
    """Base class for AI agent framework adapters (LangChain, AutoGPT, etc)."""
    
    def __init__(self, config: AdapterConfig):
        super().__init__(config)
        self.agent_type = "base"  # Override in subclasses
        self.supports_memory = True  # Most agent frameworks support memory
        self.supports_tools = True   # Most can use external tools
        self.max_iterations = 10     # Default max reasoning iterations
        
    @abstractmethod
    async def create_agent(self, config: Dict[str, Any]) -> Any:
        """Create an agent instance with given configuration."""
        pass
    
    @abstractmethod
    async def execute_agent(self, agent: Any, request: Dict[str, Any]) -> Dict[str, Any]:
        """Execute the agent with given request."""
        pass
    
    @abstractmethod
    async def get_agent_state(self, agent: Any) -> Dict[str, Any]:
        """Get current state of the agent including memory."""
        pass
    
    async def execute(self, request: AdapterRequest) -> AdapterResponse:
        """Execute a request using this AI agent adapter."""
        start_time = datetime.utcnow()
        
        try:
            # Validate request
            self.validate_request(request)
            
            # AdapterRequest has no `metadata`: reading it failed every call here before dispatch.
            # The run's tenant reaches a framework client from request.context (_handle_execute_agent).

            # Handle different capabilities
            if request.capability == "create_agent":
                result = await self._handle_create_agent(request)
            elif request.capability == "execute_agent":
                result = await self._handle_execute_agent(request)
            elif request.capability == "get_agent_state":
                result = await self._handle_get_agent_state(request)
            elif request.capability == "configure_memory":
                result = await self._handle_configure_memory(request)
            elif request.capability == "add_tools":
                result = await self._handle_add_tools(request)
            else:
                raise ValueError(f"Unknown capability: {request.capability}")
            
            duration_ms = (datetime.utcnow() - start_time).total_seconds() * 1000
            
            return AdapterResponse(
                request_id=request.id,
                capability=request.capability,
                status="success",
                data=result,
                duration_ms=duration_ms,
                cost=self._calculate_cost(request, result)
            )
            
        except Exception as e:
            log_failure(logger, f"{self.config.name} adapter", e)
            duration_ms = (datetime.utcnow() - start_time).total_seconds() * 1000
            
            return AdapterResponse(
                request_id=request.id,
                capability=request.capability,
                status="error",
                error=str(e),
                duration_ms=duration_ms
            )
    
    # An adapter keeps no agents between calls: each execute_agent builds its agent from the
    # request's agent_config. create_agent, get_agent_state, configure_memory and add_tools used
    # to answer success with an agent id, state, memory or tools that nothing kept, so they refuse.
    def _no_agent_registry(self, what: str) -> ValueError:
        return ValueError(f"{self.config.name} keeps no agents between calls, so it can't {what}; "
                          "send the agent's settings as agent_config (and its tools as tools) with execute_agent")

    async def _handle_create_agent(self, request: AdapterRequest) -> Dict[str, Any]:
        """Refuse: there is no registry to create an agent in."""
        raise self._no_agent_registry("create an agent to call later")
    
    async def _handle_execute_agent(self, request: AdapterRequest) -> Dict[str, Any]:
        """Handle agent execution request."""
        agent_id = request.parameters.get("agent_id")
        if not agent_id:
            raise ValueError("agent_id is required")
        
        # Get agent (in real implementation, from registry)
        agent_config = request.parameters.get("agent_config", {})
        agent = await self.create_agent(agent_config)
        
        # Prepare execution request
        exec_request = {
            "input": request.parameters.get("input"),
            "context": request.parameters.get("context", {}),
            "tools": request.parameters.get("tools", []),
            "max_iterations": request.parameters.get("max_iterations", self.max_iterations),
            # The run's tenant (set by the run on the request context, never by the parameters):
            # whose own model key a framework client may use.
            "_tenant_id": (request.context or {}).get("tenant_id"),
        }
        
        # Execute the agent
        result = await self.execute_agent(agent, exec_request)
        
        return {
            "agent_id": agent_id,
            "result": result,
            "execution_metadata": {
                "duration_ms": result.get("duration_ms", 0),
                "iterations": result.get("iterations", 0),
                "tools_used": result.get("tools_used", [])
            }
        }
    
    async def _handle_get_agent_state(self, request: AdapterRequest) -> Dict[str, Any]:
        """Refuse: there is no kept agent whose state to read."""
        raise self._no_agent_registry("report a kept agent's state")

    async def _handle_configure_memory(self, request: AdapterRequest) -> Dict[str, Any]:
        """Refuse: there is no kept agent to give memory to."""
        raise self._no_agent_registry("configure a kept agent's memory")

    async def _handle_add_tools(self, request: AdapterRequest) -> Dict[str, Any]:
        """Refuse: there is no kept agent to add tools to."""
        raise self._no_agent_registry("add tools to a kept agent")

    def _calculate_cost(self, request: AdapterRequest, result: Dict[str, Any]) -> float:
        """Calculate cost for the agent operation."""
        # Base cost calculation - override in subclasses for specific pricing
        base_cost = 0.01  # $0.01 per agent operation
        
        # Add cost based on iterations
        iterations = result.get("execution_metadata", {}).get("iterations", 1)
        iteration_cost = iterations * 0.005  # $0.005 per iteration
        
        # Add cost based on tools used
        tools_used = result.get("execution_metadata", {}).get("tools_used", [])
        tools_cost = len(tools_used) * 0.002  # $0.002 per tool use
        
        return base_cost + iteration_cost + tools_cost
    
    def get_capabilities(self) -> List[AdapterCapability]:
        """Return list of capabilities this AI agent adapter provides."""
        capabilities = [
            AdapterCapability(
                name="create_agent",
                description=f"Create a new {self.agent_type} agent instance",
                required_parameters=["config"],
                optional_parameters=["agent_type", "max_iterations", "temperature"]
            ),
            AdapterCapability(
                name="execute_agent",
                description=f"Execute {self.agent_type} agent with given input",
                required_parameters=["agent_id", "input"],
                optional_parameters=["context", "tools", "max_iterations", "agent_config"]
            ),
            AdapterCapability(
                name="get_agent_state", idempotent=True,
                description="Get current state of the agent including memory",
                required_parameters=["agent_id"],
                optional_parameters=["agent_config"]
            )
        ]
        
        if self.supports_memory:
            capabilities.append(
                AdapterCapability(
                    name="configure_memory",
                    description="Configure agent memory settings",
                    required_parameters=["memory_config"],
                    optional_parameters=[]
                )
            )
        
        if self.supports_tools:
            capabilities.append(
                AdapterCapability(
                    name="add_tools",
                    description="Add external tools/adapters for agent to use",
                    required_parameters=["tools"],
                    optional_parameters=[]
                )
            )
        
        return capabilities
    
    async def _perform_health_check(self) -> Dict[str, Any]:
        """Perform adapter-specific health check."""
        try:
            # Try to create a simple agent to verify framework is accessible
            test_config = {
                "agent_type": self.agent_type,
                "max_iterations": 1,
                "temperature": 0.0
            }
            agent = await self.create_agent(test_config)
            
            return {
                "status": "healthy",
                "framework": self.agent_type,
                "supports_memory": self.supports_memory,
                "supports_tools": self.supports_tools
            }
        except Exception as e:
            return {
                "status": "unhealthy",
                "error": str(e)
            }