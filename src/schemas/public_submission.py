"""Request and response bodies of the public entry routes (G105)."""

from typing import Dict, List, Optional, Union

from pydantic import BaseModel, Field


class PublicVote(BaseModel):
    option: Optional[str] = None
    confidence: Optional[float] = None


class PublicVerdict(BaseModel):
    verdict: str
    consensus: Optional[float] = None
    reasons: List[str] = Field(default_factory=list)
    what_to_do: str = ""
    votes: Dict[str, PublicVote] = Field(default_factory=dict)


class PublicValues(BaseModel):
    """A deterministic check's result (G172): its declared result fields, each one of its declared values."""
    values: Dict[str, Union[bool, str]]


class PublicSubmitResponse(BaseModel):
    token: Optional[str] = None
    status: str


class PublicResultResponse(BaseModel):
    status: str
    result: Optional[Union[PublicVerdict, PublicValues]] = None


class PublicFeedbackRequest(BaseModel):
    was_scam: Optional[bool] = None
    note: str = Field(default="", max_length=1000)
