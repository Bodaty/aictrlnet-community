"""Which steps a run carried over from an ended run skips, and which it runs again (G135).

A step carries over only when the ended run finished it; a step that failed, was still running,
was skipped or never started runs again. Steps keep the definition's order, and a finished step
the definition no longer has is not carried.
"""
import sys as _sys, pathlib as _pathlib
_sys.path.append(str(_pathlib.Path(__file__).resolve().parent))

from services.workflow_execution import carry_over_plan

DEFINITION = {"nodes": [{"id": "start", "type": "start"}, {"id": "send", "type": "emailAdapter"},
                        {"id": "log", "type": "task"}, {"id": "done", "type": "workItemComplete"}]}


def test_finished_steps_carry_over_and_the_rest_run_again():
    assert carry_over_plan(DEFINITION, {"start": "completed", "send": "completed", "log": "failed"}) == {
        "carried": ["start", "send"], "rerun": ["log", "done"]}


def test_a_step_that_was_running_or_skipped_runs_again():
    plan = carry_over_plan(DEFINITION, {"start": "completed", "send": "running", "log": "skipped"})
    assert plan == {"carried": ["start"], "rerun": ["send", "log", "done"]}


def test_a_finished_step_the_definition_no_longer_has_is_not_carried():
    assert carry_over_plan(DEFINITION, {"gone": "completed"})["carried"] == []


def test_a_malformed_definition_carries_nothing():
    assert carry_over_plan({"nodes": "x"}, {"send": "completed"}) == {"carried": [], "rerun": []}
