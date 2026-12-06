"""core.utc compares a row's datetime with now whichever way the column stores it (fix-queue row of
6 Dec 2026: Python-side expiry checks raised TypeError on timestamptz columns)."""
from datetime import datetime, timedelta, timezone

from core.utc import as_utc, utc_now


def test_a_naive_value_is_read_as_utc():
    assert as_utc(datetime(2026, 12, 6, 12, 0)) == datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)


def test_an_aware_value_is_moved_to_utc():
    ist = timezone(timedelta(hours=5, minutes=30))
    assert as_utc(datetime(2026, 12, 6, 17, 30, tzinfo=ist)) == datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)


def test_none_stays_none():
    assert as_utc(None) is None


def test_an_aware_row_and_a_naive_now_compare_and_subtract():
    aware_row = datetime.now(timezone.utc) - timedelta(minutes=5)
    naive_now = datetime.utcnow()
    assert as_utc(aware_row) < as_utc(naive_now)
    assert 299 <= (utc_now() - as_utc(aware_row)).total_seconds() < 360
