"""core.error_refs.log_failure logs what failed, the error's type and a reference: never its text."""
import logging

from core.error_refs import log_failure

SECRET = "body of a message to Jane Roe, 555-0100"


def test_the_log_has_the_type_and_a_ref_never_the_text(caplog):
    log = logging.getLogger("test.error_refs")
    with caplog.at_level(logging.DEBUG, logger="test.error_refs"):
        ref = log_failure(log, "Sending the reply", ValueError(f"bad input: {SECRET}"))
    record, = caplog.records
    assert record.levelno == logging.ERROR and record.exc_info is None
    assert record.getMessage() == f"Sending the reply failed (ValueError) [ref {ref}]"
    assert SECRET not in caplog.text and len(ref) == 12


def test_a_level_can_be_given(caplog):
    log = logging.getLogger("test.error_refs")
    with caplog.at_level(logging.DEBUG, logger="test.error_refs"):
        log_failure(log, "A turn", RuntimeError(SECRET), level=logging.WARNING)
    assert caplog.records[0].levelno == logging.WARNING and SECRET not in caplog.text
