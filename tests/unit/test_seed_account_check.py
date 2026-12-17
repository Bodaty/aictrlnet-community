"""At startup a deployment says, loudly, when a known seed account is active or a published password
still opens an account; with AICTRLNET_REFUSE_SEED_ACCOUNTS=true it refuses to start instead.

The case it exists for: hosted production, 17 Dec 2026, dev@aictrlnet.com active as a superuser since
16 Mar, signed in to on 25 Nov with the published testpass123, and nothing at startup said so.
"""

import logging
from types import SimpleNamespace

import pytest

from core import seed_account_check as sac
from core.security import get_password_hash

DEV = sac.SeedAccount(id="516eda90", email="dev@aictrlnet.com", is_superuser=True)
TEST = sac.SeedAccount(id="7e57", email="test@example.com", is_superuser=False)


def _settings(environment):
    return SimpleNamespace(ENVIRONMENT=environment)


def test_production_with_an_active_seed_account_logs_critical(caplog, monkeypatch):
    monkeypatch.delenv("AICTRLNET_REFUSE_SEED_ACCOUNTS", raising=False)
    with caplog.at_level(logging.CRITICAL, logger=sac.logger.name):
        sac.judge_seed_accounts([DEV, TEST], _settings("production"))
    text = caplog.text
    assert "[seed-accounts]" in text and "dev@aictrlnet.com" in text and "superuser" in text
    assert "test@example.com" in text


def test_refuse_mode_stops_startup(monkeypatch):
    monkeypatch.setenv("AICTRLNET_REFUSE_SEED_ACCOUNTS", "true")
    with pytest.raises(sac.SeedAccountsActive) as e:
        sac.judge_seed_accounts([DEV], _settings("production"))
    assert "dev@aictrlnet.com" in str(e.value)


@pytest.mark.parametrize("environment", ["production", "staging", None, ""])
def test_no_active_seed_account_is_quiet(environment, caplog, monkeypatch):
    monkeypatch.setenv("AICTRLNET_REFUSE_SEED_ACCOUNTS", "true")
    with caplog.at_level(logging.INFO, logger=sac.logger.name):
        sac.judge_seed_accounts([], _settings(environment))
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_a_development_stack_is_not_judged(monkeypatch, caplog):
    """make fresh seeds dev@ on every development stack; that is what it is for."""
    monkeypatch.setenv("AICTRLNET_REFUSE_SEED_ACCOUNTS", "true")
    with caplog.at_level(logging.INFO, logger=sac.logger.name):
        sac.judge_seed_accounts([DEV], _settings("development"))
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_the_known_accounts_include_every_seeded_login():
    assert {"dev@aictrlnet.com", "admin@aictrlnet.com", "test@example.com",
            "staff1@example.com", "staff2@example.com"} <= set(sac.KNOWN_SEED_EMAILS)


def test_published_password_scan_finds_every_user_it_opens():
    published = get_password_hash("testpass123")
    rows = [
        ("u-dev", published),
        ("u-copied", published),                       # the tutorial scripts copy dev@'s hash
        ("u-admin", get_password_hash("admin123")),
        ("u-private", get_password_hash("a-long-private-pass-17")),
        ("u-nohash", None),
        ("u-invalid", "$2b$12$dummy_hashed_password"),  # seed@: not a valid hash
    ]
    assert sac.users_opened_by_published_passwords(rows) == ["u-admin", "u-copied", "u-dev"]


def test_published_password_scan_logs_critical(caplog):
    with caplog.at_level(logging.CRITICAL, logger=sac.logger.name):
        sac.judge_published_passwords(["u-dev"], _settings("production"))
    assert "[seed-accounts]" in caplog.text and "u-dev" in caplog.text and "published password" in caplog.text
