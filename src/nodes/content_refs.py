"""Content by reference for workflow steps.

Every step's inputs and outputs are persisted to run history, so a step that
handles a PHI pipeline's page images, page text or extracted values must not
carry them inline. It names them instead: `input_ref = {"kind", "id"}` is read
through a resolver registered for that kind, and `output_sink = {"kind", "id"}`
is written through a registered sink. Both are called with the run's tenant.
A sink returns ids and counts only; that is what the step keeps.

Editions register their resolvers and sinks at startup.
"""

from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple, TypedDict


class ResolvedContent(TypedDict, total=False):
    text: Optional[str]
    images: Optional[List[str]]  # base64, no data-URI prefix


Resolver = Callable[[str, str, dict], Awaitable[ResolvedContent]]
Sink = Callable[[str, str, dict, dict], Awaitable[dict]]


class ContentRefError(ValueError):
    """A content reference that is malformed, unregistered or unresolvable."""


class ContentRefConfigError(ContentRefError):
    """The step is configured wrong (a malformed reference, an unregistered kind, no
    tenant, a sink that breaks its contract), as distinct from a resolver refusing
    one piece of content. A step that continues past its failures still fails on it."""


_resolvers: Dict[str, Resolver] = {}
_sinks: Dict[str, Sink] = {}
# Sinks that handle a preview run themselves. In a preview any other sink is
# not called, so a sink can't act in a preview unless it says it handles one.
_preview_sinks: set = set()


def register_resolver(kind: str, resolve: Resolver) -> None:
    _resolvers[kind] = resolve


def unregister_resolver(kind: str) -> None:
    _resolvers.pop(kind, None)


def register_sink(kind: str, write: Sink, *, previews: bool = False) -> None:
    _sinks[kind] = write
    if previews:
        _preview_sinks.add(kind)
    else:
        _preview_sinks.discard(kind)


def unregister_sink(kind: str) -> None:
    _sinks.pop(kind, None)
    _preview_sinks.discard(kind)


def parse_ref(ref: Any, field: str) -> Tuple[str, str]:
    if not isinstance(ref, dict) or not ref.get("kind") or not ref.get("id"):
        raise ContentRefConfigError(f"'{field}' must be an object with 'kind' and 'id'; got {type(ref).__name__}")
    return str(ref["kind"]), str(ref["id"])


def check_registered(input_ref: Any, output_sink: Any) -> None:
    """Fail before any model call when either side cannot be handled."""
    in_kind, _ = parse_ref(input_ref, "input_ref")
    out_kind, _ = parse_ref(output_sink, "output_sink")
    if in_kind not in _resolvers:
        raise ContentRefConfigError(f"No content resolver is registered for input_ref kind '{in_kind}'")
    if out_kind not in _sinks:
        raise ContentRefConfigError(f"No content sink is registered for output_sink kind '{out_kind}'")


def _require_tenant(tenant_id: Optional[str]) -> str:
    if not tenant_id:
        raise ContentRefConfigError("Content by reference needs the run's tenant; none is set")
    return tenant_id


async def resolve_input(input_ref: Any, tenant_id: Optional[str], context: dict) -> ResolvedContent:
    kind, ref_id = parse_ref(input_ref, "input_ref")
    resolve = _resolvers.get(kind)
    if resolve is None:
        raise ContentRefConfigError(f"No content resolver is registered for input_ref kind '{kind}'")
    resolved = await resolve(_require_tenant(tenant_id), ref_id, context)
    if not isinstance(resolved, dict) or not (resolved.get("text") or resolved.get("images")):
        raise ContentRefError(f"The '{kind}' resolver returned no content for id '{ref_id}'")
    return resolved


async def write_output(output_sink: Any, tenant_id: Optional[str], context: dict, data: dict) -> dict:
    kind, sink_id = parse_ref(output_sink, "output_sink")
    write = _sinks.get(kind)
    if write is None:
        raise ContentRefConfigError(f"No content sink is registered for output_sink kind '{kind}'")
    if (context or {}).get("preview") and kind not in _preview_sinks:
        return {"saved": False, "preview": True}
    result = await write(_require_tenant(tenant_id), sink_id, context, data)
    if not isinstance(result, dict):
        raise ContentRefConfigError(f"The '{kind}' sink must return a dict of ids and counts")
    return result


def scrub_error(msg: str, workflow_phi: bool, exc_type: str = "Error") -> str:
    """An error text safe to store: in a `phi: true` workflow any message may
    quote document content, so only the exception type is kept. A PHI-egress refusal is stored
    as fixed text with its marker: its detail goes to the audit log (record_phi_refusal)."""
    from core.phi_egress import PHI_REFUSAL_MARKER, PHI_REFUSAL_STORED

    if PHI_REFUSAL_MARKER in (msg or ""):
        return PHI_REFUSAL_STORED
    if workflow_phi:
        return f"<redacted: {exc_type}>"
    return msg
