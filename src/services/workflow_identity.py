"""Who may give a workflow a protected identity.

A workflow whose definition is marked ``phi``, or which carries a template id
an edition has registered as protected (its curated, PHI-handling templates),
is recognised by other parts of the platform by that identity. Only an
administrator (or the system acting on an administrator's behalf) creates,
duplicates or instantiates such a workflow, the same rule as for the autonomy
dial. ``services.workflow.check_definition_change`` applies the same rule to
updates.

Each of those paths, once it has checked the caller, stamps the definition with
the administrator's grant (``grant_identity``). The Documents area drives only
granted workflows, and the model layer (``models.identity_grant``) removes any
grant the server didn't issue, so a path that forgets its gate creates only an
inert row.
"""

from typing import Any, Awaitable, Callable, Dict, Iterable, List, Optional

from core.exceptions import ValidationError
from models.identity_grant import GRANT_KEY, is_granted, stamp  # noqa: F401

SYSTEM_ACTOR = "system"

_protected_template_ids: set = set()
_reserved_names: set = set()

# Trigger types that bind a workflow to something only the server sets up (the
# Documents inbox). The generic trigger route never inserts one itself: it hands
# an administrator's request to the creator the owning edition registered, which
# applies that feature's own checks, and refuses everyone else.
SERVER_MANAGED_TRIGGER_TYPES = frozenset({"document_inbox"})
_trigger_creators: Dict[str, Callable[..., Awaitable[Any]]] = {}


class DefinitionChangeForbidden(PermissionError):
    """A non-admin would give a workflow a protected identity (phi, or a template id)."""

    def __init__(self, fields: List[str]):
        super().__init__(f"Only an administrator can set {', '.join(fields)} on a workflow")
        self.fields = fields


class ReservedWorkflowName(ValidationError):
    """A non-admin would give a workflow a name an edition reserved (422)."""

    def __init__(self, name: str):
        super().__init__(f"The workflow name {name!r} is reserved; only an administrator can use it")
        self.name = name


class GrantedWorkflowChangeForbidden(PermissionError):
    """A non-admin would change, delete, reschedule or re-trigger a workflow
    whose identity an administrator granted (403)."""

    def __init__(self):
        super().__init__("Only an administrator can change this workflow, its schedules or its triggers")


def check_granted_workflow_change(workflow: Any, is_admin: bool) -> None:
    """The one rule for every mutation of a granted workflow (the document
    workflows and the nightly purge): updating or deleting it, its runs'
    pause/resume/cancel, and creating or deleting its schedules and triggers
    are an administrator's acts (GrantedWorkflowChangeForbidden otherwise).
    A workflow without a grant is unaffected."""
    if not is_admin and is_granted(getattr(workflow, "definition", None)):
        raise GrantedWorkflowChangeForbidden()


class TriggerRefused(Exception):
    """A server-managed trigger the generic route won't create (an HTTP status)."""

    def __init__(self, status_code: int, detail: str):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


def register_protected_template_ids(template_ids: Iterable[str]) -> None:
    """Editions register the template ids of their curated PHI templates."""
    _protected_template_ids.update(str(t) for t in template_ids)


def register_reserved_workflow_names(names: Iterable[str]) -> None:
    """Editions register workflow names other parts of the platform look up
    (the Documents area's stage workflows)."""
    _reserved_names.update(_name_key(n) for n in names)


def _name_key(name: Any) -> str:
    """Reserved names match whatever the case or surrounding whitespace."""
    return str(name).strip().casefold()


def check_workflow_name(name: Any, is_admin: bool, current_name: Any = None) -> None:
    """Raise ReservedWorkflowName when a non-admin would create a workflow with
    a reserved name, or rename one to it. Keeping a name it already has is fine."""
    if is_admin or name is None or name == current_name:
        return
    if _name_key(name) in _reserved_names:
        raise ReservedWorkflowName(str(name))


def register_trigger_creator(trigger_type: str, creator: Callable[..., Awaitable[Any]]) -> None:
    """An edition registers how a server-managed trigger type is created:
    ``await creator(workflow=<WorkflowDefinition>, trigger_data=<WorkflowTriggerCreate>)``,
    returning the trigger or raising TriggerRefused."""
    _trigger_creators[trigger_type] = creator


async def create_server_managed_trigger(workflow: Any, trigger_data: Any, is_admin: bool) -> Any:
    """Create a SERVER_MANAGED_TRIGGER_TYPES trigger for the generic route:
    an administrator only (403), through the owning edition's creator (422 when
    this edition has none, or when the creator refuses)."""
    if not is_admin:
        raise TriggerRefused(403, f"Only an administrator can create a {trigger_data.trigger_type} trigger")
    creator = _trigger_creators.get(trigger_data.trigger_type)
    if creator is None:
        raise TriggerRefused(422, f"{trigger_data.trigger_type} triggers are not available in this edition")
    return await creator(workflow=workflow, trigger_data=trigger_data)


def protected_identity(definition: Any) -> List[str]:
    """The parts of ``definition`` that only an administrator may give a workflow."""
    if isinstance(definition, str):
        import json

        try:
            definition = json.loads(definition)
        except ValueError:
            return []
    if not isinstance(definition, dict):
        return []
    fields = []
    if bool(definition.get("phi")):
        fields.append("phi")
    template_id = (definition.get("metadata") or {}).get("templateId")
    if template_id is not None and str(template_id) in _protected_template_ids:
        fields.append("templateId")
    return fields


def without_protected_identity(definition: Any) -> Any:
    """``definition`` with its protected identity (phi, a protected template id,
    any grant) removed, for paths that never give one (generated workflows)."""
    if not isinstance(definition, dict) or not (protected_identity(definition) or GRANT_KEY in definition):
        return definition
    cleaned = {k: v for k, v in definition.items() if k not in ("phi", GRANT_KEY)}
    metadata = dict(cleaned.get("metadata") or {})
    if str(metadata.get("templateId")) in _protected_template_ids:
        metadata.pop("templateId", None)
    cleaned["metadata"] = metadata
    return cleaned


GOVERNANCE_MARKER_KEY = "governance"
# What Q/G/S/M writes on a step: quality/governance/monitoring (read as "this step is governed"),
# ai_governance on an AI step, and the dynamic policy's qgsm_policy.
NODE_GOVERNANCE_KEYS = ("quality", "governance", "monitoring", "ai_governance", "qgsm_policy")


def _without_node_governance(node: Any) -> Any:
    if not isinstance(node, dict) or not isinstance(node.get("metadata"), dict):
        return node
    if not any(k in node["metadata"] for k in NODE_GOVERNANCE_KEYS):
        return node
    return {**node, "metadata": {k: v for k, v in node["metadata"].items() if k not in NODE_GOVERNANCE_KEYS}}


def without_governance_claims(definition: Any) -> Any:
    """``definition`` without the keys only the server's governance writes: ``metadata.qgsm_*`` (the
    Q/G/S/M stamp, which apply_qgsm trusts and then skips the definition), the top-level
    ``governance`` marker, and each step's ``metadata`` NODE_GOVERNANCE_KEYS (quality/governance/
    monitoring, which the save-time check reads as "this step is governed", ai_governance and
    qgsm_policy). The save-time listener calls it on every definition it didn't govern itself."""
    if hasattr(definition, "model_dump"):
        definition = definition.model_dump()
    if not isinstance(definition, dict):
        return definition
    cleaned = {k: v for k, v in definition.items() if k != GOVERNANCE_MARKER_KEY}
    metadata = cleaned.get("metadata")
    if isinstance(metadata, dict) and any(str(k).startswith("qgsm_") for k in metadata):
        cleaned["metadata"] = {k: v for k, v in metadata.items() if not str(k).startswith("qgsm_")}
    if isinstance(cleaned.get("nodes"), list):
        cleaned["nodes"] = [_without_node_governance(node) for node in cleaned["nodes"]]
    return cleaned


def _with_stored_node_governance(current_nodes: Any, incoming_nodes: list) -> list:
    """Each incoming step (already stripped) gets back the governance the stored step with the same
    id carries, only when the step is otherwise unchanged; a new or changed step stays bare, so the
    save-time check governs it."""
    stored = {n.get("id"): n for n in (current_nodes or []) if isinstance(n, dict) and n.get("id") is not None}
    restored = []
    for node in incoming_nodes:
        previous = stored.get(node.get("id")) if isinstance(node, dict) else None
        if previous is None or _without_node_governance(previous) != node:
            restored.append(node)
            continue
        kept = {k: previous["metadata"][k] for k in NODE_GOVERNANCE_KEYS if k in (previous.get("metadata") or {})}
        restored.append({**node, "metadata": {**(node.get("metadata") or {}), **kept}} if kept else node)
    return restored


def with_stored_governance(current: Any, incoming: Any) -> Any:
    """An update's ``incoming`` definition with the client's governance claims replaced by what the
    stored definition (``current``) carries: its ``metadata.qgsm_*`` keys when the update sends
    ``metadata``, and its marker. The client can neither forge a stamp nor drop a real one."""
    incoming = without_governance_claims(incoming)
    if not isinstance(incoming, dict):
        return incoming
    if isinstance(current, str):
        import json

        try:
            current = json.loads(current)
        except ValueError:
            current = None
    current = current if isinstance(current, dict) else {}
    stored = {k: v for k, v in (current.get("metadata") or {}).items() if str(k).startswith("qgsm_")}
    if stored and isinstance(incoming.get("metadata"), dict):
        incoming = {**incoming, "metadata": {**incoming["metadata"], **stored}}
    if GOVERNANCE_MARKER_KEY in current:
        incoming = {**incoming, GOVERNANCE_MARKER_KEY: current[GOVERNANCE_MARKER_KEY]}
    if isinstance(incoming.get("nodes"), list):
        incoming = {**incoming, "nodes": _with_stored_node_governance(current.get("nodes"), incoming["nodes"])}
    return incoming


def grant_identity(definition: Dict[str, Any], granted_by: str) -> Dict[str, Any]:
    """``definition`` stamped with an administrator's grant of its protected
    identity. Call only after the caller is known to be an administrator: the
    model layer keeps this stamp (once) and no other."""
    return stamp(definition, granted_by, protected_identity(definition))


def grant_if_protected(definition: Any, granted_by: Optional[str]) -> Any:
    """Stamp a grant when ``definition`` has a protected identity; else as is."""
    if isinstance(definition, dict) and protected_identity(definition) and granted_by:
        return grant_identity(definition, granted_by)
    return definition


def check_identity_grant(definition: Any, is_admin: bool) -> None:
    """Raise DefinitionChangeForbidden when a non-admin would create a workflow
    with a protected identity."""
    fields = protected_identity(definition)
    if fields and not is_admin:
        raise DefinitionChangeForbidden(fields)


async def actor_is_admin(db: Any, user_id: Optional[str]) -> bool:
    """The system actor, or an active administrator of the tenant explicitly
    bound to the session, else set for the request. With neither, no one is an
    administrator: the ``default-tenant`` fallback is not a tenant anyone chose."""
    if user_id == SYSTEM_ACTOR:
        return True
    if not user_id:
        return False
    from sqlalchemy import select
    from core.tenant_context import _current_tenant_id
    from models.user import User

    # The tenant is stated, not left to row-level security: a session with the
    # admin bypass would otherwise see every tenant's administrators.
    info = getattr(db, "info", None) or {}
    tenant_id = info.get("tenant_id") or _current_tenant_id.get()
    if not tenant_id:
        return False
    row = (await db.execute(
        select(User.is_superuser, User.is_active).where(
            User.id == str(user_id), User.tenant_id == str(tenant_id))
    )).first()
    return bool(row and row[0] and row[1])


async def actor_administers_tenant(db: Any, user_id: Optional[str]) -> bool:
    """Who may administer a tenant's solutions: anyone ``actor_is_admin`` accepts, or an
    administrator of the tenant bound to the session (``core.iam_access``: on Enterprise, a
    ``tenant_users`` admin). As there, the tenant is the one explicitly bound, else set for
    the request; with neither, nobody, and nobody but a superuser administers the shared
    default tenant. The protected workflow identity stays with ``actor_is_admin``."""
    if await actor_is_admin(db, user_id):
        return True
    if not user_id:
        return False
    from core.iam_access import _is_tenant_admin
    from core.tenant_context import _current_tenant_id

    info = getattr(db, "info", None) or {}
    tenant_id = info.get("tenant_id") or _current_tenant_id.get()
    return await _is_tenant_admin(db, str(user_id), str(tenant_id) if tenant_id else None)


def definition_dict(definition: Any) -> Dict[str, Any]:
    if hasattr(definition, "model_dump"):
        return definition.model_dump()
    return definition if isinstance(definition, dict) else {}
