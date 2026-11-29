"""Handing a workflow's run-as owner to someone else, or clearing it.

Owning a workflow binds the owner's saved connections to its unattended runs
(``services.run_as``), so a new owner is never set by someone else: the current owner or a
tenant administrator *offers* it, and only the offered user can accept. The offered user can
decline; whoever made the offer, the current owner or an administrator can cancel it. An
administrator can clear the owner (when someone leaves): scheduled runs then carry no saved keys.

A solution hands over all its workflows in one batch, accepted or declined in one step. Every
change is a ``WorkflowOwnerEvent`` (the record in every edition); registered listeners (the
Enterprise audit trail) receive the events after they commit.

Each action checks every workflow it covers before changing any, so a batch is all or nothing.
"""

import logging
import uuid
from datetime import datetime
from typing import Any, Awaitable, Callable, Dict, List, Optional

from sqlalchemy import select, text

from models.workflow_owner_event import WorkflowOwnerEvent
from services.run_as import _same_tenant

logger = logging.getLogger(__name__)

Listener = Callable[[List[Dict[str, Any]], Optional[Dict[str, Any]]], Awaitable[None]]
_listeners: List[Listener] = []

CLEAR_WARNING = "Scheduled runs will run without saved keys until someone accepts ownership."


class HandoverError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status, self.message = status, message


def register_listener(fn: Listener) -> None:
    """``fn(events, summary)`` is awaited after an action commits; what it raises is logged."""
    if fn not in _listeners:
        _listeners.append(fn)


async def _active_member(db, user_id: Optional[str], tenant_id: Optional[str]) -> bool:
    if not user_id:
        return False
    row = (await db.execute(text("SELECT tenant_id, is_active FROM users WHERE id = :u"), {"u": user_id})).first()
    return row is not None and bool(row[1]) and _same_tenant(row[0], tenant_id)


def _event(workflow, action: str, actor: str, *, from_user=None, to_user=None,
           batch_id=None, solution_id=None) -> WorkflowOwnerEvent:
    return WorkflowOwnerEvent(id=str(uuid.uuid4()), tenant_id=workflow.tenant_id or "default-tenant",
                              workflow_id=str(workflow.id), action=action, from_user_id=from_user,
                              to_user_id=to_user, actor_id=actor, batch_id=batch_id,
                              solution_id=solution_id, created_at=datetime.utcnow())


def _clear_offer(workflow) -> None:
    workflow.run_as_pending_user_id = None
    workflow.run_as_requested_by = None
    workflow.run_as_requested_at = None
    workflow.run_as_batch_id = None


def _payload(event: WorkflowOwnerEvent, names: Dict[str, str]) -> Dict[str, Any]:
    return {"id": event.id, "tenant_id": event.tenant_id, "workflow_id": event.workflow_id,
            "workflow_name": names.get(event.workflow_id), "action": event.action,
            "from_user_id": event.from_user_id, "to_user_id": event.to_user_id,
            "actor_id": event.actor_id, "batch_id": event.batch_id, "solution_id": event.solution_id,
            "created_at": event.created_at.isoformat()}


async def _commit_and_notify(db, workflows, events: List[WorkflowOwnerEvent],
                             solution_id: Optional[str]) -> List[Dict[str, Any]]:
    for event in events:
        db.add(event)
    await db.commit()
    names = {str(w.id): w.name for w in workflows}
    payloads = [_payload(e, names) for e in events]
    summary = None
    if solution_id and payloads:
        first = payloads[0]
        summary = {"tenant_id": first["tenant_id"], "solution_id": solution_id, "action": first["action"],
                   "batch_id": first["batch_id"], "actor_id": first["actor_id"],
                   "from_user_id": first["from_user_id"], "to_user_id": first["to_user_id"],
                   "workflows": len(payloads)}
    for fn in list(_listeners):
        try:
            await fn(payloads, summary)
        except Exception as e:  # noqa: BLE001 - a listener never undoes a committed change
            logger.error("Run-as owner event listener failed for %s: %s", payloads[0]["action"], e)
    return payloads


def _require(workflows, message: str = "No workflows to hand over") -> None:
    if not workflows:
        raise HandoverError(404, message)


async def offer(db, workflows: List[Any], actor: str, actor_is_admin: bool, to_user: str,
                solution_id: Optional[str] = None) -> List[Dict[str, Any]]:
    """Offer ownership of ``workflows`` to ``to_user``; replaces any open offer."""
    _require(workflows)
    for wf in workflows:
        if not (actor_is_admin or (wf.run_as_user_id and str(wf.run_as_user_id) == str(actor))):
            raise HandoverError(403, "Only the workflow's owner or an administrator can hand it over")
        if wf.run_as_user_id and str(wf.run_as_user_id) == str(to_user):
            raise HandoverError(409, f"'{wf.name}' already runs as that person")
        if not await _active_member(db, to_user, wf.tenant_id):
            raise HandoverError(422, "Ownership can only go to an active user of this organisation")
    batch_id = str(uuid.uuid4()) if solution_id or len(workflows) > 1 else None
    now = datetime.utcnow()
    events = []
    for wf in workflows:
        if wf.run_as_pending_user_id:
            events.append(_event(wf, "cancelled", actor, from_user=wf.run_as_user_id,
                                 to_user=wf.run_as_pending_user_id, batch_id=wf.run_as_batch_id,
                                 solution_id=solution_id))
        wf.run_as_pending_user_id = str(to_user)
        wf.run_as_requested_by = str(actor)
        wf.run_as_requested_at = now
        wf.run_as_batch_id = batch_id
        events.append(_event(wf, "requested", actor, from_user=wf.run_as_user_id, to_user=str(to_user),
                             batch_id=batch_id, solution_id=solution_id))
    return await _commit_and_notify(db, workflows, events, solution_id)


async def accept(db, workflows: List[Any], actor: str, solution_id: Optional[str] = None) -> List[Dict[str, Any]]:
    """The offered user takes ownership of every workflow offered to them."""
    _require(workflows, "Nothing here has been offered to you")
    for wf in workflows:
        if not wf.run_as_pending_user_id or str(wf.run_as_pending_user_id) != str(actor):
            raise HandoverError(403, "Only the person ownership was offered to can accept it")
    events = []
    for wf in workflows:
        events.append(_event(wf, "accepted", actor, from_user=wf.run_as_user_id, to_user=str(actor),
                             batch_id=wf.run_as_batch_id, solution_id=solution_id))
        wf.run_as_user_id = str(actor)
        _clear_offer(wf)
    return await _commit_and_notify(db, workflows, events, solution_id)


async def decline(db, workflows: List[Any], actor: str, solution_id: Optional[str] = None) -> List[Dict[str, Any]]:
    _require(workflows, "Nothing here has been offered to you")
    for wf in workflows:
        if not wf.run_as_pending_user_id or str(wf.run_as_pending_user_id) != str(actor):
            raise HandoverError(403, "Only the person ownership was offered to can decline it")
    events = []
    for wf in workflows:
        events.append(_event(wf, "declined", actor, from_user=wf.run_as_user_id, to_user=str(actor),
                             batch_id=wf.run_as_batch_id, solution_id=solution_id))
        _clear_offer(wf)
    return await _commit_and_notify(db, workflows, events, solution_id)


async def cancel(db, workflows: List[Any], actor: str, actor_is_admin: bool,
                 solution_id: Optional[str] = None) -> List[Dict[str, Any]]:
    """Withdraw an open offer: whoever made it, the current owner or an administrator."""
    _require(workflows)
    for wf in workflows:
        if not wf.run_as_pending_user_id:
            raise HandoverError(409, f"'{wf.name}' has no open hand-over")
        mine = str(actor) in {str(wf.run_as_requested_by), str(wf.run_as_user_id)}
        if not (mine or actor_is_admin):
            raise HandoverError(403, "Only whoever offered it, the owner or an administrator can cancel it")
    events = []
    for wf in workflows:
        events.append(_event(wf, "cancelled", actor, from_user=wf.run_as_user_id,
                             to_user=wf.run_as_pending_user_id, batch_id=wf.run_as_batch_id,
                             solution_id=solution_id))
        _clear_offer(wf)
    return await _commit_and_notify(db, workflows, events, solution_id)


async def clear(db, workflows: List[Any], actor: str, actor_is_admin: bool,
                solution_id: Optional[str] = None) -> List[Dict[str, Any]]:
    """An administrator removes the owner (and any open offer)."""
    _require(workflows)
    if not actor_is_admin:
        raise HandoverError(403, "Only an administrator can clear a workflow's owner")
    events = []
    for wf in workflows:
        if wf.run_as_pending_user_id:
            events.append(_event(wf, "cancelled", actor, from_user=wf.run_as_user_id,
                                 to_user=wf.run_as_pending_user_id, batch_id=wf.run_as_batch_id,
                                 solution_id=solution_id))
            _clear_offer(wf)
        events.append(_event(wf, "cleared", actor, from_user=wf.run_as_user_id, solution_id=solution_id))
        wf.run_as_user_id = None
    return await _commit_and_notify(db, workflows, events, solution_id)


def state(workflow, actor: str, actor_is_admin: bool) -> Dict[str, Any]:
    """What the caller sees and may do about one workflow's owner."""
    owner = str(workflow.run_as_user_id) if workflow.run_as_user_id else None
    pending = str(workflow.run_as_pending_user_id) if workflow.run_as_pending_user_id else None
    mine_to_offer = actor_is_admin or (owner is not None and owner == str(actor))
    return {
        "owner_id": owner,
        "pending_user_id": pending,
        "requested_by": workflow.run_as_requested_by,
        "requested_at": workflow.run_as_requested_at.isoformat() if workflow.run_as_requested_at else None,
        "batch_id": workflow.run_as_batch_id,
        "can_offer": mine_to_offer,
        "can_accept": pending is not None and pending == str(actor),
        "can_cancel": pending is not None and (
            actor_is_admin or str(actor) in {str(workflow.run_as_requested_by), str(owner)}),
        "can_clear": actor_is_admin and owner is not None,
        "clear_warning": CLEAR_WARNING,
    }


async def offers_for(db, user_id: str, tenant_id: str) -> List[Dict[str, Any]]:
    """Open offers waiting for ``user_id``: one entry per batch (or single workflow)."""
    from models.community_complete import WorkflowDefinition

    rows = (await db.execute(select(WorkflowDefinition).where(
        WorkflowDefinition.run_as_pending_user_id == str(user_id),
        WorkflowDefinition.tenant_id == tenant_id,
    ).order_by(WorkflowDefinition.run_as_requested_at))).scalars().all()
    grouped: Dict[str, Dict[str, Any]] = {}
    for wf in rows:
        key = wf.run_as_batch_id or str(wf.id)
        entry = grouped.setdefault(key, {
            "batch_id": wf.run_as_batch_id, "requested_by": wf.run_as_requested_by,
            "requested_at": wf.run_as_requested_at.isoformat() if wf.run_as_requested_at else None,
            "solution_id": _solution_of(wf), "workflows": []})
        entry["workflows"].append({"id": str(wf.id), "name": wf.name})
    return list(grouped.values())


async def user_names(db, *user_ids) -> Dict[str, str]:
    """Display names (full name, else email) for the given user ids."""
    ids = [str(u) for u in user_ids if u]
    if not ids:
        return {}
    rows = (await db.execute(text("SELECT id, full_name, email FROM users WHERE id = ANY(:ids)"),
                             {"ids": ids})).all()
    return {str(r[0]): (r[1] or r[2]) for r in rows}


def with_names(view: Dict[str, Any], names: Dict[str, str]) -> Dict[str, Any]:
    return {**view, "owner_name": names.get(view.get("owner_id")),
            "pending_user_name": names.get(view.get("pending_user_id")),
            "requested_by_name": names.get(view.get("requested_by"))}


async def candidates(db, tenant_id: Optional[str], exclude: Optional[str] = None) -> List[Dict[str, Any]]:
    """Active users of the organisation ownership can be offered to (everyone but ``exclude``)."""
    rows = (await db.execute(text(
        "SELECT id, full_name, email, tenant_id FROM users WHERE is_active = true "
        "AND (tenant_id = :t OR (:t = 'default-tenant' AND tenant_id IS NULL)) ORDER BY full_name, email"),
        {"t": tenant_id or "default-tenant"})).all()
    return [{"id": str(r[0]), "name": r[1] or r[2], "email": r[2]}
            for r in rows if not exclude or str(r[0]) != str(exclude)]


def _solution_of(workflow) -> Optional[str]:
    for tag in workflow.tags or []:
        if isinstance(tag, str) and tag.startswith("solution:"):
            return tag.split(":", 1)[1]
    return None

