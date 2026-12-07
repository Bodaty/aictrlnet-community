"""A run's driver id names one process: a forked worker, or a restart that reuses a pid, is a
different driver, so its heartbeat never keeps another process's runs alive."""
import os

from services import run_ownership


def test_the_driver_id_is_stable_in_a_process_and_new_after_a_fork(monkeypatch):
    monkeypatch.setattr(run_ownership, "_driver", None)
    first = run_ownership.driver_id()
    assert run_ownership.driver_id() == first
    assert f":{os.getpid()}:" in first

    child = os.getpid() + 1
    monkeypatch.setattr(run_ownership.os, "getpid", lambda: child)
    forked = run_ownership.driver_id()
    assert forked != first and f":{child}:" in forked


def test_a_claim_names_this_process_and_now(monkeypatch):
    monkeypatch.setattr(run_ownership, "_driver", None)
    values = run_ownership.claim()
    assert values["driven_by"] == run_ownership.driver_id()
    assert values["heartbeat_at"] is not None


def test_the_lease_outlasts_many_missed_beats():
    assert run_ownership.RUN_LEASE_SECONDS >= 10 * run_ownership.HEARTBEAT_SECONDS


# The beat belongs to the run's own task, and every way that task ends stops it (coordinator3,
# 7 Dec 2026): a beat that outlived its run would keep the run alive, so the sweep would never end
# a run whose task stopped without writing its end.

async def _run_task_ending_with(monkeypatch, body):
    """Run `_execute_workflow_locally` with its work replaced by `body`; return the beat tasks it
    started, after the run task has ended."""
    import asyncio
    import uuid

    import services.workflow_execution as module

    beats = []

    async def beat_until_stopped(execution_id):
        beats.append(asyncio.current_task())
        await asyncio.Event().wait()

    monkeypatch.setattr(run_ownership, "_beat_while_running", beat_until_stopped)
    service = module.WorkflowExecutionService.__new__(module.WorkflowExecutionService)
    service._execute_workflow_in_tenant = body
    run = asyncio.create_task(service._execute_workflow_locally(uuid.uuid4()))
    await asyncio.gather(run, return_exceptions=True)
    return run, beats


async def test_the_beat_stops_when_the_run_returns(monkeypatch):
    """A run that completes, pauses for a person or is handed to another driver returns."""
    import asyncio

    async def returns(execution_id, tenant_id):
        await asyncio.sleep(0.01)

    _, beats = await _run_task_ending_with(monkeypatch, returns)
    assert len(beats) == 1 and beats[0].done()


async def test_the_beat_stops_when_the_run_raises(monkeypatch):
    import asyncio

    async def raises(execution_id, tenant_id):
        await asyncio.sleep(0.01)
        raise RuntimeError("the run's last write failed")

    run, beats = await _run_task_ending_with(monkeypatch, raises)
    assert isinstance(run.exception(), RuntimeError)
    assert len(beats) == 1 and beats[0].done()


async def test_the_beat_stops_when_the_run_is_stopped(monkeypatch):
    """Cancelled: a worker shutting down, or the run's own cancel."""
    import asyncio

    started = asyncio.Event()

    async def waits(execution_id, tenant_id):
        started.set()
        await asyncio.Event().wait()

    async def stop_once_started():
        await started.wait()
        await asyncio.sleep(0.01)
        for task in asyncio.all_tasks():
            if task.get_coro().__qualname__.endswith("_execute_workflow_locally"):
                task.cancel()

    stopper = asyncio.create_task(stop_once_started())
    run, beats = await _run_task_ending_with(monkeypatch, waits)
    await stopper
    assert run.cancelled()
    assert len(beats) == 1 and beats[0].done()
