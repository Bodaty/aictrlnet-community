"""previousRun node: named fields of this workflow's previous finished run.

A workflow that should act only on a change (a probe that emails when a service goes down and
again when it comes back) needs to know what its previous run found. This step reads it: the
newest completed run of the same workflow, in the same tenant, other than this one, leaving out
previews and dry runs. Platform gap G187.

Parameters:
  fields       {name: "dotted.path"} into that run's output, e.g. {"was_healthy": "health.healthy"}
  output_key   where the answer goes (default "previous")

Output: {output_key: {"found": bool, "execution_id": str|None, "completed_at": ISO|None,
                      <name>: value|None for each field}}

A run's output is what its end step carries (its output_fields), so the field read here must be
one the workflow's end step keeps.
"""

from typing import Any, Dict, Optional

from sqlalchemy import text

from ..base_node import BaseNode

_PREVIOUS_RUN = text(
    "SELECT id::text AS id, completed_at, output_data FROM workflow_executions "
    "WHERE tenant_id = :tenant_id AND workflow_id = :workflow_id AND id::text <> :execution_id "
    "AND status = 'completed' "
    "AND coalesce(context ->> 'preview', '') <> 'true' "
    "AND coalesce(context ->> 'is_dry_run', '') <> 'true' "
    "AND coalesce(metadata ->> 'preview', '') <> 'true' "
    "ORDER BY completed_at DESC NULLS LAST LIMIT 1"
)


async def previous_run(tenant_id: str, workflow_id: str, execution_id: str) -> Optional[Dict[str, Any]]:
    """The workflow's newest completed run before this one, in the tenant, or None."""
    from core.daily_counters import tenant_session

    async with tenant_session(tenant_id) as db:
        row = (await db.execute(_PREVIOUS_RUN, {"tenant_id": tenant_id, "workflow_id": workflow_id,
                                                "execution_id": execution_id})).mappings().first()
    return dict(row) if row else None


def _walk(value: Any, path: str) -> Any:
    for part in path.split("."):
        if isinstance(value, dict):
            value = value.get(part)
        elif isinstance(value, list) and part.isdigit() and int(part) < len(value):
            value = value[int(part)]
        else:
            return None
    return value


def pick(output: Any, fields: Dict[str, str]) -> Dict[str, Any]:
    """Each field's value at its dotted path in ``output``; None where the path doesn't lead."""
    return {name: _walk(output, path) for name, path in fields.items()}


class PreviousRunNode(BaseNode):

    async def execute(self, input_data: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
        parameters = self.config.parameters or {}
        fields = parameters.get("fields")
        if not isinstance(fields, dict) or not fields or not all(
                isinstance(k, str) and k and isinstance(v, str) and v for k, v in fields.items()):
            raise ValueError('previousRun needs fields: {"name": "dotted.path", ...}')
        tenant_id = context.get("tenant_id")
        if not tenant_id:
            raise ValueError("previousRun needs the run's tenant")
        # The step's context names the run as workflow_instance_id and its workflow as
        # workflow_definition_id (services/workflow_execution.py).
        workflow_id = context.get("workflow_definition_id")
        if not workflow_id:
            raise ValueError("previousRun runs only inside a workflow run")
        row = await previous_run(str(tenant_id), str(workflow_id), str(context.get("workflow_instance_id") or ""))
        completed_at = row.get("completed_at") if row else None
        answer = {
            "found": row is not None,
            "execution_id": row.get("id") if row else None,
            "completed_at": completed_at.isoformat() if hasattr(completed_at, "isoformat") else completed_at,
            **pick(row.get("output_data") if row else None, fields),
        }
        return {parameters.get("output_key") or "previous": answer}
