"""A basic agent reads back through every path for any value its row can hold.

``basic_agents.temperature`` is an Integer on a 0-10 scale, written as ``temperature * 10``.
``BasicAgentResponse`` was built from the row (``from_orm``) and inherited ``temperature le=1.0``,
so every agent at 0.2 or above failed validation on create, get, list and update. The assistant's
"list my agents" failed, and its "create an agent" committed the row and then reported failure,
because pydantic's ValidationError is a ValueError and the tool bridge catches ValueError. The
response also inherited the create-time checks on model and agent type, and required columns the
table leaves nullable. Caught by the tier-A conversation sweep's log, 3 Dec 2026. No Trello card.
"""
import sys as _sys
import pathlib as _pathlib
import uuid

import pytest
import pytest_asyncio
from sqlalchemy import inspect as sa_inspect, select, text

for _root in _pathlib.Path(__file__).resolve().parents:  # tests/smoke_common, wherever it is mounted
    if (_root / "tests" / "smoke_common" / "sweep_residue.py").is_file():
        _sys.path.append(str(_root / "tests"))
        break
else:
    _sys.path.append("/workspace/tests")

from smoke_common.sweep_residue import create_sweep_owner, delete_owned_rows  # noqa: E402

from models.basic_agent import BasicAgent  # noqa: E402
from schemas.basic_agent import BasicAgentCreate, BasicAgentResponse, BasicAgentUpdate  # noqa: E402
from services.basic_agent_service import BasicAgentService  # noqa: E402


@pytest_asyncio.fixture
async def owner(db):
    created = await create_sweep_owner(db)
    try:
        yield created
    finally:
        await db.rollback()
        async with db.begin():
            await db.execute(text("SET LOCAL app.is_admin = 'true'"))
            await db.execute(text("DELETE FROM basic_agents WHERE user_id = :u"), {"u": created.user_id})
        await delete_owned_rows(db, created.tenant_id, created.user_id)


async def _insert(db, owner, **values):
    """A row as the table allows it, written straight to the table."""
    agent_id = uuid.uuid4()
    await db.rollback()
    async with db.begin():
        await db.execute(text("SET LOCAL app.is_admin = 'true'"))
        db.add(BasicAgent(id=agent_id, user_id=owner.user_id, name="edge", agent_type="assistant", **values))
    return agent_id


def _service(db):
    service = BasicAgentService.__new__(BasicAgentService)
    service.db = db
    return service


@pytest.mark.asyncio
@pytest.mark.parametrize("stored,reads", [(0, 0.0), (1, 0.1), (7, 0.7), (10, 1.0)])
async def test_the_stored_temperature_reads_back_on_its_own_scale(db, owner, stored, reads):
    agent_id = await _insert(db, owner, temperature=stored)
    service = _service(db)
    assert (await service.get_agent(agent_id, owner.user_id)).temperature == pytest.approx(reads)
    assert [a.temperature for a in await service.list_agents(owner.user_id)] == [pytest.approx(reads)]


@pytest.mark.asyncio
async def test_a_row_with_every_nullable_column_null_reads_back(db, owner):
    agent_id = await _insert(db, owner, model=None, temperature=None, capabilities=None, is_active=None,
                             execution_count=None, created_at=None, updated_at=None)
    await db.rollback()
    async with db.begin():  # the model's column defaults filled them in; the table allows NULL
        await db.execute(text(
            "UPDATE basic_agents SET model = NULL, temperature = NULL, capabilities = NULL, is_active = NULL, "
            "execution_count = NULL, created_at = NULL, updated_at = NULL WHERE id = :i"), {"i": agent_id})
    service = _service(db)
    agent = await service.get_agent(agent_id, owner.user_id)
    assert agent is not None and agent.temperature is None and agent.capabilities == []
    assert (await service.list_agents_tool(owner.user_id))["count"] == 1
    status = await service.get_status(owner.user_id, str(agent_id), include_metrics=True)
    assert status["execution_count"] == 0


@pytest.mark.asyncio
async def test_a_model_or_type_outside_the_create_list_reads_back(db, owner):
    agent_id = await _insert(db, owner, model="llama3.1:8b", temperature=7)
    await db.rollback()
    async with db.begin():
        await db.execute(text("UPDATE basic_agents SET agent_type = 'research' WHERE id = :i"), {"i": agent_id})
    agent = await _service(db).get_agent(agent_id, owner.user_id)
    assert (agent.model, agent.agent_type) == ("llama3.1:8b", "research")


@pytest.mark.asyncio
async def test_create_and_update_return_the_agent_they_saved(db, owner):
    service = _service(db)
    await db.rollback()
    created = await service.create_agent(owner.user_id, BasicAgentCreate(name="a", temperature=0.7))
    assert created.temperature == pytest.approx(0.7)
    updated = await service.update_agent(created.id, owner.user_id, BasicAgentUpdate(temperature=0.29))
    assert updated.temperature == pytest.approx(0.3)  # one decimal is what the column keeps, rounded
    stored = (await db.execute(select(BasicAgent.temperature).where(BasicAgent.id == created.id))).scalar_one()
    assert stored == 3


@pytest.mark.asyncio
async def test_the_assistants_create_reports_the_agent_it_created(db, owner):
    service = _service(db)
    await db.rollback()
    result = await service.create_agent_tool(owner.user_id, name="helper")
    assert "error" not in result, result
    listed = await service.list_agents_tool(owner.user_id)
    assert [a["id"] for a in listed["agents"]] == [result["agent_id"]]


def test_every_nullable_column_is_optional_in_the_response():
    columns = {c.key: c for c in sa_inspect(BasicAgent).columns}
    required = {name for name, field in BasicAgentResponse.model_fields.items() if field.is_required()}
    for name, column in columns.items():
        if name in BasicAgentResponse.model_fields and column.nullable:
            assert name not in required, f"{name} is nullable in basic_agents but required in the response"
            BasicAgentResponse.model_fields[name]  # and None must validate:
    nulls = {name: None for name, c in columns.items() if c.nullable and name in BasicAgentResponse.model_fields}
    BasicAgentResponse.model_validate({"id": uuid.uuid4(), "user_id": "u", "name": "n", "agent_type": "x", **nulls})


@pytest.mark.asyncio
async def test_the_assistants_tools_report_a_committed_write_even_if_the_response_cannot_be_built(
        db, owner, monkeypatch):
    """The class: a tool never reports failure after its write committed."""
    from services import basic_agent_service

    def _unbuildable(agent):
        BasicAgentResponse.model_validate({"id": "not-a-uuid"})  # raises ValidationError, a ValueError

    monkeypatch.setattr(basic_agent_service, "_response", _unbuildable)
    service = _service(db)
    await db.rollback()
    created = await service.create_agent_tool(owner.user_id, name="helper")
    assert "error" not in created, created
    from_executor = await service.create_agent_from_progressive_executor(owner.user_id, name="second")
    assert from_executor["success"] is True, from_executor
    updated = await service.update_agent_tool(owner.user_id, created["agent_id"], name="renamed")
    assert "error" not in updated and updated["name"] == "renamed", updated
    count = (await db.execute(text("SELECT count(*) FROM basic_agents WHERE user_id = :u"),
                              {"u": owner.user_id})).scalar_one()
    assert count == 2
