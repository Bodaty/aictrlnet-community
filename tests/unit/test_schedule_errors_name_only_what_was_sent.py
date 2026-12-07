"""A bad cron expression or timezone is answered with what the caller sent, never the library's text.

compute_next_run's errors reach the create-schedule answer as written (InvalidRequest). Before
tranche 4b they carried croniter's or zoneinfo's own message after the caller's input; the library's
reason now goes to the log by type only (7 Dec 2026).
"""
import pytest

from services.schedule_utils import compute_next_run


def test_an_unknown_timezone_names_only_the_timezone():
    with pytest.raises(ValueError) as raised:
        compute_next_run("0 9 * * *", "Mars/Olympus_Mons")
    assert str(raised.value) == "Unknown timezone 'Mars/Olympus_Mons'"


def test_an_invalid_cron_expression_names_only_the_expression():
    with pytest.raises(ValueError) as raised:
        compute_next_run("61 25 * * *", "UTC")
    assert str(raised.value) == "Invalid cron expression '61 25 * * *'"


def test_the_errors_are_our_own_answers_and_still_value_errors():
    """The handler answers InvalidRequest as written; every existing caller still catches ValueError."""
    from core.exceptions import InvalidRequest

    for cron, tz in (("not-a-cron", "UTC"), ("0 9 * * *", "Nowhere/Nothing")):
        with pytest.raises(InvalidRequest):
            compute_next_run(cron, tz)
        assert issubclass(InvalidRequest, ValueError)
