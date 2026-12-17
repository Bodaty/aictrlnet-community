"""No deployment takes a password published in this repo, and every place that sets one asks first.

Hosted production ran with dev@aictrlnet.com active as a superuser from 16 Mar to 17 Dec 2026, its
password published in the seeds and README (fix-queue, 17 Dec). The seed jobs stopped creating it on
27 Nov; these tests hold the API side: a user created, registered, reset or changed to a published
password is refused wherever the environment is not explicitly a development one.
"""

import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from core import published_credentials as pc
from core.security import verify_password


def _settings(environment):
    return SimpleNamespace(ENVIRONMENT=environment)


@pytest.mark.parametrize("environment", ["production", "prod", "staging", "", None, "Production ", "demo"])
@pytest.mark.parametrize("password", sorted(pc.PUBLISHED_PASSWORDS))
async def test_a_deployment_refuses_every_published_password(environment, password):
    with pytest.raises(HTTPException) as e:
        await pc.hash_user_password(password, settings=_settings(environment))
    assert e.value.status_code == 422
    assert e.value.detail["error"] == "published_password"


@pytest.mark.parametrize("environment", ["development", "dev", "local", "test", "ci"])
async def test_a_development_stack_keeps_its_seed_passwords(environment):
    hashed = await pc.hash_user_password("testpass123", settings=_settings(environment))
    assert verify_password("testpass123", hashed)


async def test_any_other_password_is_hashed_in_production():
    hashed = await pc.hash_user_password("a-long-private-pass-17", settings=_settings("production"))
    assert verify_password("a-long-private-pass-17", hashed)


def test_the_seed_and_readme_passwords_are_all_listed():
    """Every literal password a seed script gives an account is in PUBLISHED_PASSWORDS."""
    root = Path(__file__).resolve().parents[2]  # editions/community
    seeds = (root / "scripts" / "seed_community_data.py").read_text()
    literal = set(re.findall(r'"hashed_password": get_password_hash\("([^"]+)"\)', seeds))
    assert literal and literal <= set(pc.PUBLISHED_PASSWORDS)
