"""Smoke test configuration for Community Edition."""

import os
import sys

# The smoke environment (ENVIRONMENT, data paths, scripted model answers) is applied from
# pytest_configure below, never at import: see tests/smoke_common/smoke_environment.py.

# smoke_common resolution, most-specific first:
# 1. Edition-local tests dir (Community ships its own tests/smoke_common/)
# 2. Repo-root tests/ (where Business/Enterprise pull it from)
# 3. Docker-compose container mount at /workspace/tests
_this_dir = os.path.dirname(os.path.abspath(__file__))           # editions/community/tests/smoke/
_tests_dir = os.path.dirname(_this_dir)                           # editions/community/tests/
_repo_tests = os.path.abspath(os.path.join(_tests_dir, "..", "..", "..", "tests"))

if _tests_dir not in sys.path:
    sys.path.insert(0, _tests_dir)
if _repo_tests not in sys.path and os.path.isdir(_repo_tests):
    sys.path.insert(0, _repo_tests)
if "/workspace/tests" not in sys.path and os.path.isdir("/workspace/tests"):
    sys.path.insert(0, "/workspace/tests")

# Block third-party network calls BEFORE the app is imported, for the same
# reason the smoke environment redirects filesystem paths: the schema-derived body probe
# executes handlers for real. On 2026-08-07 that sent 28 live SendGrid emails to
# the sales inbox from a container holding a production key. Credentials must be
# cleared pre-import because modules latch them at module scope (contact.py
# computes SENDGRID_ENABLED on import, so clearing later has no effect).
# --- BEGIN outbound-egress guard (identical in every conftest — see tests/smoke_common/egress_guard.py) ---
# Runs before any application import: contact.py computes SENDGRID_ENABLED at
# module scope, so a credential scrub that happens later changes nothing. The
# walk locates tests/smoke_common from any depth, including inside the edition
# containers, where only parts of the repo are mounted.
import os as _egress_os
import sys as _egress_sys

_egress_root = _egress_os.path.dirname(_egress_os.path.abspath(__file__))
while not _egress_os.path.isfile(
    _egress_os.path.join(_egress_root, "tests", "smoke_common", "egress_guard.py")
):
    _egress_parent = _egress_os.path.dirname(_egress_root)
    if _egress_parent == _egress_root:
        raise RuntimeError(
            "tests/smoke_common/egress_guard.py not found above "
            f"{_egress_os.path.abspath(__file__)}. The guard that stops test runs "
            "from reaching live third parties cannot be loaded, so this refuses "
            "to collect rather than running unprotected."
        )
    _egress_root = _egress_parent

if _egress_os.path.join(_egress_root, "tests") not in _egress_sys.path:
    _egress_sys.path.insert(0, _egress_os.path.join(_egress_root, "tests"))

from smoke_common.egress_guard import install_test_egress_guard  # noqa: E402

install_test_egress_guard()
# --- END outbound-egress guard ---

# The suite's own auth rate-limit windows from an earlier run today would turn
# passes into skips; start every session with them cleared.
from smoke_common.rate_limits import clear_smoke_rate_limits  # noqa: E402

clear_smoke_rate_limits()

from smoke_common.smoke_environment import SmokeEnvironment  # noqa: E402

_smoke_environment = SmokeEnvironment("community", __file__)


def pytest_configure(config):
    _smoke_environment.apply()


def pytest_collection_modifyitems(config, items):
    _smoke_environment.refuse_other_suites(items)


def pytest_unconfigure(config):
    _smoke_environment.restore()
