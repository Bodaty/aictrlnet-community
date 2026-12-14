"""Log a failure by its type and a reference, never its text.

An exception's message, and so its traceback, can carry what the failing call was given: a prompt, a
message's body, a document, a URL with a token in it. On adapter, send and webhook error paths the
log gets what failed, the error's type and a fresh reference; whoever reports the failure (an API
answer, a step's output) can carry the same reference, so the two can be matched without the text
ever being written down. tests/integration/regressions/test_failure_logs_carry_no_exception_text.py
keeps these paths to it.
"""
import logging
import uuid


def log_failure(logger: logging.Logger, what: str, error: BaseException, level: int = logging.ERROR) -> str:
    """Log `what` failed with `error`'s type and a new reference; return the reference."""
    ref = uuid.uuid4().hex[:12]
    logger.log(level, "%s failed (%s) [ref %s]", what, type(error).__name__, ref)
    return ref


def failure_message(logger: logging.Logger, what: str, error: BaseException, level: int = logging.ERROR) -> str:
    """"Failed to <what> (ref <ref>)" for a caller outside HTTP (an MCP tool's answer), logged as
    log_failure does. tests/integration/regressions/test_api_errors_carry_no_exception_text.py keeps
    the MCP server's handlers to it."""
    return f"Failed to {what} (ref {log_failure(logger, what, error, level)})"


def failure_answer(logger: logging.Logger, what: str, error: BaseException, status_code: int = 500,
                   level: int = logging.ERROR):
    """An HTTPException for an API handler whose call failed: the log gets `what`, the error's type
    and a reference (log_failure); the caller gets "Failed to <what> (ref <ref>)", never the
    error's text. tests/integration/regressions/test_api_errors_carry_no_exception_text.py keeps
    API handlers to it."""
    from fastapi import HTTPException

    ref = log_failure(logger, what, error, level)
    return HTTPException(status_code=status_code, detail=f"Failed to {what} (ref {ref})")
