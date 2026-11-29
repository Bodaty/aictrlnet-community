"""Who may hand over, accept, decline, cancel and clear a workflow's run-as owner.

Owning a workflow binds the owner's saved connections to its unattended runs, so ownership is
only ever offered: the offered user alone can accept it. Every change is recorded.
"""
from types import SimpleNamespace

import pytest

from services import run_as_handover as h

TENANT = "t-practice"
USERS = {"owner": (TENANT, True), "admin": (TENANT, True), "nurse": (TENANT, True),
         "gone": (TENANT, False), "outsider": ("t-other", True)}


class _Session:
    def __init__(self):
        self.added, self.commits = [], 0

    async def execute(self, stmt, params=None):
        row = USERS.get((params or {}).get("u"))
        return SimpleNamespace(first=lambda: row)

    def add(self, obj):
        self.added.append(obj)

    async def commit(self):
        self.commits += 1


def _wf(name="Intake", owner="owner", **kw):
    base = dict(id=f"wf-{name}", name=name, tenant_id=TENANT, run_as_user_id=owner,
                run_as_pending_user_id=None, run_as_requested_by=None, run_as_requested_at=None,
                run_as_batch_id=None, tags=[])
    base.update(kw)
    return SimpleNamespace(**base)


def _actions(db):
    return [(e.action, e.from_user_id, e.to_user_id, e.actor_id) for e in db.added]


@pytest.mark.asyncio
async def test_the_owner_offers_and_only_the_offered_user_can_accept():
    db, wf = _Session(), _wf()
    await h.offer(db, [wf], "owner", False, "nurse")
    assert wf.run_as_user_id == "owner" and wf.run_as_pending_user_id == "nurse"
    for someone in ("owner", "admin"):
        with pytest.raises(h.HandoverError) as e:
            await h.accept(db, [wf], someone)
        assert e.value.status == 403
    await h.accept(db, [wf], "nurse")
    assert wf.run_as_user_id == "nurse" and wf.run_as_pending_user_id is None
    assert _actions(db) == [("requested", "owner", "nurse", "owner"), ("accepted", "owner", "nurse", "nurse")]


@pytest.mark.asyncio
async def test_someone_else_cannot_offer_a_workflow_they_dont_own():
    with pytest.raises(h.HandoverError) as e:
        await h.offer(_Session(), [_wf()], "nurse", False, "nurse")
    assert e.value.status == 403


@pytest.mark.asyncio
async def test_an_administrator_can_offer_an_ownerless_workflow():
    db, wf = _Session(), _wf(owner=None)
    await h.offer(db, [wf], "admin", True, "nurse")
    assert wf.run_as_pending_user_id == "nurse"


@pytest.mark.asyncio
@pytest.mark.parametrize("target", ["gone", "outsider", "nobody"])
async def test_ownership_goes_only_to_an_active_user_of_the_organisation(target):
    with pytest.raises(h.HandoverError) as e:
        await h.offer(_Session(), [_wf()], "owner", False, target)
    assert e.value.status == 422


@pytest.mark.asyncio
async def test_a_new_offer_replaces_an_open_one_and_says_so():
    db, wf = _Session(), _wf()
    await h.offer(db, [wf], "owner", False, "nurse")
    await h.offer(db, [wf], "owner", False, "admin")
    assert wf.run_as_pending_user_id == "admin"
    assert [a[0] for a in _actions(db)] == ["requested", "cancelled", "requested"]


@pytest.mark.asyncio
async def test_the_offered_user_declines_and_the_maker_cancels():
    db, wf = _Session(), _wf()
    await h.offer(db, [wf], "owner", False, "nurse")
    with pytest.raises(h.HandoverError):
        await h.decline(db, [wf], "owner")
    await h.decline(db, [wf], "nurse")
    assert wf.run_as_pending_user_id is None and wf.run_as_user_id == "owner"
    await h.offer(db, [wf], "owner", False, "nurse")
    with pytest.raises(h.HandoverError):
        await h.cancel(db, [wf], "nurse", False)
    await h.cancel(db, [wf], "owner", False)
    assert wf.run_as_pending_user_id is None


@pytest.mark.asyncio
async def test_only_an_administrator_clears_the_owner_and_any_open_offer_goes_with_it():
    db, wf = _Session(), _wf()
    await h.offer(db, [wf], "owner", False, "nurse")
    with pytest.raises(h.HandoverError) as e:
        await h.clear(db, [wf], "owner", False)
    assert e.value.status == 403
    await h.clear(db, [wf], "admin", True)
    assert wf.run_as_user_id is None and wf.run_as_pending_user_id is None
    assert [a[0] for a in _actions(db)][-2:] == ["cancelled", "cleared"]


@pytest.mark.asyncio
async def test_a_solution_batch_is_offered_and_accepted_together_and_is_all_or_nothing():
    db = _Session()
    a, b = _wf("Intake"), _wf("Report")
    payloads = await h.offer(db, [a, b], "owner", False, "nurse", solution_id="practices")
    assert a.run_as_batch_id and a.run_as_batch_id == b.run_as_batch_id
    assert {p["solution_id"] for p in payloads} == {"practices"}
    await h.accept(db, [a, b], "nurse", solution_id="practices")
    assert a.run_as_user_id == b.run_as_user_id == "nurse"

    c, d = _wf("C"), _wf("D", owner="admin")  # the owner doesn't own D
    with pytest.raises(h.HandoverError):
        await h.offer(db, [c, d], "owner", False, "nurse", solution_id="practices")
    assert c.run_as_pending_user_id is None  # nothing changed


@pytest.mark.asyncio
async def test_listeners_get_one_event_per_workflow_and_a_summary_for_a_solution():
    seen = []

    async def listener(events, summary):
        seen.append((events, summary))

    h.register_listener(listener)
    try:
        await h.offer(_Session(), [_wf("Intake"), _wf("Report")], "owner", False, "nurse",
                      solution_id="practices")
    finally:
        h._listeners.remove(listener)
    [(events, summary)] = seen
    assert len(events) == 2 and summary["workflows"] == 2 and summary["action"] == "requested"


def test_what_each_person_may_do():
    wf = _wf(run_as_pending_user_id="nurse", run_as_requested_by="owner")
    assert h.state(wf, "nurse", False)["can_accept"] is True
    assert h.state(wf, "owner", False)["can_cancel"] is True and h.state(wf, "owner", False)["can_clear"] is False
    admin = h.state(wf, "admin", True)
    assert admin["can_clear"] is True and admin["clear_warning"] == h.CLEAR_WARNING


def test_the_migration_adds_the_offer_and_a_tenant_events_table_with_forced_rls():
    import importlib.util
    from pathlib import Path
    from unittest.mock import MagicMock, patch

    path = Path(__file__).resolve().parents[2] / "migrations/versions/hb1ow2nr3ev4_run_as_handover.py"
    spec = importlib.util.spec_from_file_location("_mig_hb1ow2nr3ev4", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.down_revision == "ac1ch2al3ng4"
    inspector = MagicMock()
    inspector.get_columns.return_value = [{"name": "id"}, {"name": "run_as_user_id"}]
    inspector.get_table_names.return_value = ["workflow_definitions", "users"]
    op = MagicMock()
    with patch.object(mod, "op", op), patch.object(mod.sa, "inspect", return_value=inspector):
        mod.upgrade()
    added = [c.args[1].name for c in op.add_column.call_args_list]
    assert added == ["run_as_pending_user_id", "run_as_requested_by", "run_as_requested_at", "run_as_batch_id"]
    assert op.create_table.call_args.args[0] == "workflow_owner_events"
    sql = [" ".join(str(c.args[0]).split()) for c in op.execute.call_args_list]
    assert "ALTER TABLE workflow_owner_events FORCE ROW LEVEL SECURITY" in sql
    assert any(s.startswith("CREATE POLICY tenant_isolation_workflow_owner_events") and "WITH CHECK" in s for s in sql)
