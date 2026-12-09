"""Pydantic schemas for Basic Agent (Community Edition)."""

from typing import Optional, List
from datetime import datetime
from pydantic import BaseModel, ConfigDict, Field, field_validator, validator
from uuid import UUID


class BasicAgentBase(BaseModel):
    """Base schema for basic agents."""
    name: str = Field(..., min_length=1, max_length=255, description="Agent name")
    description: Optional[str] = Field(None, description="Agent description")
    agent_type: str = Field("assistant", description="Agent type: assistant, support, or task")
    model: str = Field("llama3.2:1b", description="Model to use (fast tier only)")
    temperature: float = Field(0.7, ge=0.0, le=1.0, description="Temperature for responses")
    system_prompt: Optional[str] = Field(None, description="System prompt for the agent")
    capabilities: List[str] = Field(default_factory=list, description="Agent capabilities")

    @validator('agent_type')
    def validate_agent_type(cls, v):
        allowed = ["assistant", "support", "task"]
        if v not in allowed:
            raise ValueError(f"Agent type must be one of: {', '.join(allowed)}")
        return v

    @validator('model')
    def validate_model(cls, v):
        allowed = ["llama3.2:1b", "llama3.2:3b"]
        if v not in allowed:
            raise ValueError(f"Model must be one of: {', '.join(allowed)} (fast tier only)")
        return v


class BasicAgentCreate(BasicAgentBase):
    """Schema for creating a basic agent."""
    pass


class BasicAgentUpdate(BaseModel):
    """Schema for updating a basic agent."""
    name: Optional[str] = Field(None, min_length=1, max_length=255)
    description: Optional[str] = None
    agent_type: Optional[str] = None
    model: Optional[str] = None
    temperature: Optional[float] = Field(None, ge=0.0, le=1.0)
    system_prompt: Optional[str] = None
    capabilities: Optional[List[str]] = None
    is_active: Optional[bool] = None

    @validator('agent_type')
    def validate_agent_type(cls, v):
        if v is not None:
            allowed = ["assistant", "support", "task"]
            if v not in allowed:
                raise ValueError(f"Agent type must be one of: {', '.join(allowed)}")
        return v

    @validator('model')
    def validate_model(cls, v):
        if v is not None:
            allowed = ["llama3.2:1b", "llama3.2:3b"]
            if v not in allowed:
                raise ValueError(f"Model must be one of: {', '.join(allowed)} (fast tier only)")
        return v


class BasicAgentResponse(BaseModel):
    """A basic agent as its row holds it.

    Built from a ``basic_agents`` row, so it accepts every value the table allows: the
    create-time checks (model list, agent types, temperature range) apply to input only, and
    the table's nullable columns are optional here. ``temperature`` is on the request's 0.0-1.0
    scale; the row keeps tenths as an integer, which ``BasicAgentService`` converts on the way out.
    """
    model_config = ConfigDict(from_attributes=True, protected_namespaces=())

    id: UUID
    user_id: str
    name: str
    description: Optional[str] = None
    agent_type: str
    model: Optional[str] = None
    temperature: Optional[float] = None
    system_prompt: Optional[str] = None
    capabilities: List[str] = Field(default_factory=list)
    is_active: Optional[bool] = None
    execution_count: int = 0
    last_executed: Optional[datetime] = None
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None

    @field_validator("capabilities", mode="before")
    @classmethod
    def _no_capabilities(cls, v):
        return [] if v is None else v

    @field_validator("execution_count", mode="before")
    @classmethod
    def _never_executed(cls, v):
        return 0 if v is None else v


class BasicAgentExecuteRequest(BaseModel):
    """Request schema for executing a basic agent."""
    prompt: str = Field(..., min_length=1, description="Prompt to execute")
    context: Optional[dict] = Field(None, description="Additional context for execution")


class BasicAgentExecuteResponse(BaseModel):
    """Response schema for agent execution."""
    model_config = ConfigDict(protected_namespaces=())

    agent_id: UUID
    execution_id: str
    response: str
    model_used: str
    execution_time: float
    tokens_used: Optional[int] = None
    timestamp: datetime


class BasicAgentLimitResponse(BaseModel):
    """Response for agent limit check."""
    current_count: int
    max_allowed: int
    can_create: bool
    upgrade_message: Optional[str] = None