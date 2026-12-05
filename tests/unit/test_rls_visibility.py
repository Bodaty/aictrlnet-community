"""The cross-tenant visibility guard's rules (scripts/rls_visibility.py).

Shared by the key rotation and the demo-row cleanup; their own tests drive it
through a session. Here: when a count checks out, is short, or can't be checked.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from rls_visibility import hidden_rows  # noqa: E402


@pytest.mark.parametrize("visible,estimate,problem", [
    (100, 100, None),
    (90, 100, None),      # within the estimate's margin
    (0, 0, None),         # analyzed and empty
    (89, 100, "short"),   # rows may be hidden
    (0, 5, "short"),
    (4, 0, "unverified"),  # statistics say empty while rows are visible: stale
    (3, -1, "unverified"),  # never analyzed
    (0, -1, "unverified"),  # never analyzed: every row could be hidden
])
def test_a_count_is_checked_short_or_unverified(visible, estimate, problem):
    assert hidden_rows(visible, estimate) == problem
