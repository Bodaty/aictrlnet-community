"""What a Community agent framework adapter returns when its model cascade fails.

No mock agent and no mock answer: an agent whose cascade can't be built is an error agent, and a
run whose cascade fails returns the error.
"""
from datetime import datetime
from typing import Any, Dict


def cascade_failed_agent(framework: str, error: BaseException) -> Dict[str, Any]:
    return {
        "type": "error",
        "status": "failed",
        "error": f"The {framework} agent can't run: its model cascade failed to build "
                 f"({type(error).__name__}: {error})",
    }


def cascade_failed_run(framework: str, error: BaseException, started: datetime) -> Dict[str, Any]:
    return {
        "error": f"The {framework} agent's model cascade failed: {error}",
        "status": "failed",
        "duration_ms": (datetime.utcnow() - started).total_seconds() * 1000,
    }
