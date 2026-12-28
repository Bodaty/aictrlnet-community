"""Failed sign-ins are throttled per address and per account, in the shared rate-limit store.

27 Dec 2026, hosted: the intruder rotated through a pool of 129 addresses. The old limiter
kept its counts in a per-process dict keyed on the raw username, and a successful sign-in
(to the intruder's own account) cleared its address's count. Now the counts live in
core.rate_limit (Redis, per-process only where there is none), the account key is
normalised, account attempts are reserved atomically before the password check (a parallel
burst can't pass), the strict limit is per account and address with a higher account-wide
backstop (so a few tries from one place can't lock a person out), and a correct password
clears only the account's windows.
"""

import pytest
from fastapi import HTTPException

from api.v1.endpoints import auth
from core import rate_limit


@pytest.fixture(autouse=True)
def fresh_windows():
    rate_limit._memory_windows.clear()
    yield
    rate_limit._memory_windows.clear()


async def _fail(key, times):
    for _ in range(times):
        await auth._record_failed_login(key)


async def _reserve(key, times):
    for _ in range(times):
        await auth._reserve_login_attempt(key)


@pytest.mark.asyncio
async def test_one_account_from_one_address_is_stopped_after_its_attempts():
    key = "acctip:victim@example.com|203.0.113.9"
    await _reserve(key, auth._LOGIN_FAILURE_LIMITS["acctip"])
    with pytest.raises(HTTPException) as refused:
        await auth._reserve_login_attempt(key)
    assert refused.value.status_code == 429


@pytest.mark.asyncio
async def test_guessing_one_account_from_many_addresses_hits_the_account_backstop():
    await _reserve("user:victim@example.com", auth._LOGIN_FAILURE_LIMITS["user"])
    with pytest.raises(HTTPException):
        await auth._reserve_login_attempt("user:victim@example.com")


@pytest.mark.asyncio
async def test_a_few_tries_from_one_place_dont_lock_the_account_out_elsewhere():
    await _reserve("acctip:person@example.com|198.51.100.1", auth._LOGIN_FAILURE_LIMITS["acctip"])
    await _reserve("user:person@example.com", auth._LOGIN_FAILURE_LIMITS["acctip"])
    await auth._reserve_login_attempt("acctip:person@example.com|192.0.2.44")
    await auth._reserve_login_attempt("user:person@example.com")


@pytest.mark.asyncio
async def test_reserving_is_atomic_so_a_parallel_burst_cant_pass():
    import asyncio

    key = "acctip:burst@example.com|203.0.113.10"
    results = await asyncio.gather(
        *[auth._reserve_login_attempt(key) for _ in range(25)], return_exceptions=True)
    assert sum(1 for r in results if r is None) == auth._LOGIN_FAILURE_LIMITS["acctip"]


@pytest.mark.asyncio
async def test_one_address_is_stopped_at_its_failure_limit_across_accounts():
    await _fail("ip:198.51.100.7", auth._LOGIN_FAILURE_LIMITS["ip"] - 1)
    await auth._check_login_rate_limit("ip:198.51.100.7")
    await _fail("ip:198.51.100.7", 1)
    with pytest.raises(HTTPException):
        await auth._check_login_rate_limit("ip:198.51.100.7")


@pytest.mark.asyncio
async def test_clearing_the_account_leaves_its_address_count():
    await _fail("ip:198.51.100.8", auth._LOGIN_FAILURE_LIMITS["ip"])
    await _reserve("acctip:own@example.com|198.51.100.8", auth._LOGIN_FAILURE_LIMITS["acctip"])
    await auth._clear_login_attempts("acctip:own@example.com|198.51.100.8")
    await auth._reserve_login_attempt("acctip:own@example.com|198.51.100.8")
    with pytest.raises(HTTPException):
        await auth._check_login_rate_limit("ip:198.51.100.8")


def test_login_reserves_before_the_password_check_and_never_clears_the_address():
    import inspect

    source = inspect.getsource(auth.login)
    assert '(form_data.username or "").strip().lower()' in source
    assert source.index("_reserve_login_attempt(f\"user:") < source.index("_password_matches(")
    assert source.index("_reserve_login_attempt(f\"acctip:") < source.index("_password_matches(")
    assert "_clear_login_attempts(f\"ip:" not in source


def test_register_is_limited_per_email_as_well_as_per_address():
    import inspect

    source = inspect.getsource(auth.register)
    assert '"register_email"' in source and '"register_ip"' in source
