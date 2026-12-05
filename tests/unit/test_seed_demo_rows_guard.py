"""Demonstration rows are never seeded on Cloud Run or under the minimal profile.

Hosted's seed job runs on every deploy with no AICTRLNET_SEED_PROFILE, so the
profile was 'demo' and the Enterprise and Operations seeds wrote fabricated
companies, federation partners and Operations Center data into production
(fix-queue, 3 Dec 2026). Business already skipped them on Cloud Run; this is that
check, in one place. ENVIRONMENT is deliberately not read: a selfhosted demo box
runs ENVIRONMENT=production with the demo profile and keeps its demo rows.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from seed_profile import demo_rows_allowed, on_cloud_run  # noqa: E402


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for name in ("K_SERVICE", "CLOUD_RUN_JOB", "AICTRLNET_SEED_PROFILE", "ENVIRONMENT"):
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize("name", ["K_SERVICE", "CLOUD_RUN_JOB"])
def test_cloud_run_service_or_job_is_detected(monkeypatch, name):
    monkeypatch.setenv(name, "enterprise-seed-job")
    assert on_cloud_run() is True


@pytest.mark.parametrize("value", ["", " "])
def test_an_empty_cloud_run_variable_is_not_cloud_run(monkeypatch, value):
    monkeypatch.setenv("CLOUD_RUN_JOB", value)
    assert on_cloud_run() is False


def test_off_cloud_run_with_the_demo_profile_demo_rows_are_seeded():
    assert demo_rows_allowed() is True


@pytest.mark.parametrize("name", ["K_SERVICE", "CLOUD_RUN_JOB"])
def test_never_on_cloud_run(monkeypatch, name):
    monkeypatch.setenv(name, "x")
    monkeypatch.setenv("AICTRLNET_SEED_PROFILE", "demo")
    assert demo_rows_allowed() is False


def test_never_under_the_minimal_profile(monkeypatch):
    monkeypatch.setenv("AICTRLNET_SEED_PROFILE", "minimal")
    assert demo_rows_allowed() is False


def test_a_selfhosted_demo_box_in_production_keeps_them(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("AICTRLNET_SEED_PROFILE", "demo")
    assert demo_rows_allowed() is True
