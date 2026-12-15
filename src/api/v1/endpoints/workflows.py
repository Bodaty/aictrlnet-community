"""Workflow-related endpoints."""

import logging
import time
from typing import List, Optional, Dict, Any
from fastapi import APIRouter, Depends, HTTPException, Query, Response
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from sqlalchemy.orm import selectinload
from core.exceptions import InvalidRequest

logger = logging.getLogger(__name__)

from core.database import get_db
from core.security import get_current_active_user
from core.enforcement_dependency import enforce_limit
from core.enforcement_simple import LimitType
from core.usage_tracker import get_usage_tracker
from core.tenant_context import get_current_tenant_id, writer_tenant
from core.authz import assert_tenant_access, is_superuser, resolve_caller_tenant
from core.iam_access import is_tenant_admin
from middleware.enforcement import require_feature
from core.upgrade_hints import attach_upgrade_hints
from models.community import WorkflowDefinition, WorkflowInstance
from models.workflow_execution import (
    WorkflowExecution,
    WorkflowExecutionStatus,
    NodeExecution,
)
from models.community_complete import Adapter, MCPTool
from models.iam import IAMAgent
from schemas.workflow import (
    WorkflowCreate,
    WorkflowUpdate,
    WorkflowResponse,
    WorkflowInstanceResponse,
)
from schemas.workflow_templates import (
    WorkflowTemplateResponse,
    WorkflowFromTemplate
)
from core.exceptions import ForbiddenError
from services.managed_workflows import MANAGED_KEY, copy_tags, managed_by, managed_steps_detail
from services.workflow_identity import (
    SERVER_MANAGED_TRIGGER_TYPES,
    GrantedWorkflowChangeForbidden,
    check_granted_workflow_change,
    ReservedWorkflowName,
    TriggerRefused,
    check_identity_grant,
    check_workflow_name,
    create_server_managed_trigger,
    grant_if_protected,
    with_stored_governance,
    without_governance_claims,
)
from services.workflow import (
    AutonomyChangeForbidden,
    DefinitionChangeForbidden,
    PhiDefinitionChangeForbidden,
    WorkflowService,
    audit_workflow_dial_change,
    check_autonomy_change,
    check_definition_change,
    merge_definition_update,
    refuse_clearing_phi_definition,
    regrant_on_admin_update,
)
from services.workflow_template_service import create_workflow_template_service
from services.workflow_execution import WorkflowExecutionService
from core.mcp_access import mcp_caller
from services.node_catalog import DynamicNodeCatalogService
from services.workflow_scheduler import WorkflowScheduler as _CommunityScheduler, TriggerType
from api.v1.endpoints._auth_helpers import get_safe_user_id, get_safe_attr

# Edition-aware scheduler: use Business scheduler if available (has cron/webhook/event support)
try:
    from aictrlnet_business.services.workflow_scheduler_business import WorkflowScheduler, TriggerType
except ImportError:
    WorkflowScheduler = _CommunityScheduler
from nodes.registry import node_registry
from schemas.workflow_execution import (
    WorkflowExecuteRequest,
    WorkflowExecutionCreate,
    WorkflowExecutionResponse,
    WorkflowTriggerCreate,
    WorkflowScheduleCreate
)
from schemas.workflow_node import (
    WorkflowCatalog,
    WorkflowValidationResult
)

from services.run_as import owner_for
from core.error_refs import failure_answer

router = APIRouter()


async def _authorize_workflow(db, workflow_id, current_user):
    """Load a workflow by id and enforce tenant ownership (404 on miss/mismatch).

    Shared by the by-id endpoints so tenant scoping is applied uniformly.
    """
    wf = (await db.execute(
        select(WorkflowDefinition).filter(WorkflowDefinition.id == str(workflow_id))
    )).scalar_one_or_none()
    if not wf:
        raise HTTPException(status_code=404, detail="Workflow not found")
    assert_tenant_access(wf, current_user, resource_name="Workflow")
    return wf


async def _is_tenant_admin(db, current_user, workflow) -> bool:
    """An administrator of the workflow's own tenant: a platform superuser acting in it, or
    (Enterprise) a ``tenant_users`` admin of it (core.iam_access)."""
    if is_superuser(current_user):
        return str(resolve_caller_tenant(current_user)) == str(workflow.tenant_id)
    return await is_tenant_admin(db, current_user, workflow.tenant_id)


async def _refuse_granted_change(db, workflow, current_user) -> None:
    """403 unless the caller may mutate this workflow: a granted one (the
    document workflows, the nightly purge) is its tenant administrator's to
    change, delete, run-control, reschedule or re-trigger. Every mutating route
    below passes through here after its tenant check."""
    try:
        check_granted_workflow_change(workflow, await _is_tenant_admin(db, current_user, workflow))
    except GrantedWorkflowChangeForbidden as e:
        raise HTTPException(status_code=403, detail=str(e))


async def _authorize_workflow_change(db, workflow_id, current_user):
    """`_authorize_workflow` for a mutating route (see `_refuse_granted_change`)."""
    wf = await _authorize_workflow(db, workflow_id, current_user)
    await _refuse_granted_change(db, wf, current_user)
    return wf


# --- run-as owner hand-over (services.run_as_handover) --------------------------------------


class RunAsHandoverRequest(BaseModel):
    to_user_id: str


async def _run_as_caller(db, current_user):
    """The caller's id and whether they administer the tenant the session acts in."""
    from core.iam_access import iam_caller

    caller = await iam_caller(db, current_user)
    if not caller.user_id:
        raise HTTPException(status_code=401, detail="Sign in to change a workflow's owner")
    return caller.user_id, caller.sees_all


async def _run_as_view(db, wf, actor, is_admin) -> Dict[str, Any]:
    from services import run_as_handover

    view = run_as_handover.state(wf, actor, is_admin)
    names = await run_as_handover.user_names(db, view["owner_id"], view["pending_user_id"], view["requested_by"])
    return run_as_handover.with_names(view, names)


async def _run_as_action(db, workflow_id, current_user, action, *args):
    from services import run_as_handover

    wf = await _authorize_workflow(db, workflow_id, current_user)
    actor, is_admin = await _run_as_caller(db, current_user)
    try:
        if action == "offer":
            await run_as_handover.offer(db, [wf], actor, is_admin, *args)
        elif action in ("cancel", "clear"):
            await getattr(run_as_handover, action)(db, [wf], actor, is_admin)
        else:
            await getattr(run_as_handover, action)(db, [wf], actor)
    except run_as_handover.HandoverError as e:
        raise HTTPException(status_code=e.status, detail=e.message)
    return await _run_as_view(db, wf, actor, is_admin)


@router.get("/run-as/offers")
async def run_as_offers(db: AsyncSession = Depends(get_db), current_user=Depends(get_current_active_user)):
    """Ownership offers waiting for the caller, one per solution batch or workflow."""
    from core.database import session_tenant
    from services import run_as_handover

    actor, _ = await _run_as_caller(db, current_user)
    offers = await run_as_handover.offers_for(db, actor, session_tenant(db))
    names = await run_as_handover.user_names(db, *[o["requested_by"] for o in offers])
    return [{**o, "requested_by_name": names.get(o["requested_by"])} for o in offers]


@router.get("/{workflow_id}/run-as")
async def get_run_as(workflow_id: str, db: AsyncSession = Depends(get_db),
                     current_user=Depends(get_current_active_user)):
    """Who the workflow's unattended runs act as, any open offer, and what the caller may do."""
    wf = await _authorize_workflow(db, workflow_id, current_user)
    actor, is_admin = await _run_as_caller(db, current_user)
    return await _run_as_view(db, wf, actor, is_admin)


@router.get("/{workflow_id}/run-as/candidates")
async def run_as_candidates(workflow_id: str, db: AsyncSession = Depends(get_db),
                            current_user=Depends(get_current_active_user)):
    """Who the caller can offer this workflow to: active users of the caller's own organisation.

    A user list open to non-administrators, so it is as narrow as it can be: only the tenant the
    caller's session acts in (a workflow of another tenant is refused, superusers included), only
    to someone who may offer this workflow (its owner or an administrator), and only id, name and
    email."""
    from core.database import session_tenant
    from services import run_as_handover

    wf = await _authorize_workflow(db, workflow_id, current_user)
    tenant = session_tenant(db)
    if str(wf.tenant_id or "default-tenant") != str(tenant):
        raise HTTPException(status_code=404, detail="Workflow not found")
    actor, is_admin = await _run_as_caller(db, current_user)
    if not run_as_handover.state(wf, actor, is_admin)["can_offer"]:
        raise HTTPException(status_code=403, detail="Only the workflow's owner or an administrator can hand it over")
    return await run_as_handover.candidates(db, tenant, exclude=wf.run_as_user_id)


@router.post("/{workflow_id}/run-as/handover")
async def offer_run_as(workflow_id: str, body: RunAsHandoverRequest, db: AsyncSession = Depends(get_db),
                       current_user=Depends(get_current_active_user)):
    """Offer the workflow's ownership to another user of the organisation; they must accept."""
    return await _run_as_action(db, workflow_id, current_user, "offer", body.to_user_id)


@router.post("/{workflow_id}/run-as/accept")
async def accept_run_as(workflow_id: str, db: AsyncSession = Depends(get_db),
                        current_user=Depends(get_current_active_user)):
    return await _run_as_action(db, workflow_id, current_user, "accept")


@router.post("/{workflow_id}/run-as/decline")
async def decline_run_as(workflow_id: str, db: AsyncSession = Depends(get_db),
                         current_user=Depends(get_current_active_user)):
    return await _run_as_action(db, workflow_id, current_user, "decline")


@router.post("/{workflow_id}/run-as/cancel")
async def cancel_run_as(workflow_id: str, db: AsyncSession = Depends(get_db),
                        current_user=Depends(get_current_active_user)):
    return await _run_as_action(db, workflow_id, current_user, "cancel")


@router.delete("/{workflow_id}/run-as")
async def clear_run_as(workflow_id: str, db: AsyncSession = Depends(get_db),
                       current_user=Depends(get_current_active_user)):
    """An administrator removes the owner: scheduled runs then carry no saved keys."""
    return await _run_as_action(db, workflow_id, current_user, "clear")


@router.get("/create")
async def get_workflow_create_info(
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_active_user),
):
    """Get information needed to create a workflow (templates, node types, etc.)."""
    # Get available templates
    template_service = create_workflow_template_service()
    
    from schemas.workflow_templates import TemplateListRequest
    request = TemplateListRequest(
        edition=get_safe_attr(current_user, "edition", "community"),
        include_system=True,
        include_public=True,
        include_private=False,
        limit=100
    )
    
    templates, total = await template_service.list_templates(
        db, get_safe_user_id(current_user) or "unknown", request
    )
    
    # Get available node types from registry
    node_types = node_registry.list_node_types()
    
    return {
        "templates": templates,
        "node_types": node_types,
        "categories": ["data_processing", "ai_ml", "integration", "control_flow", "quality", "governance"],
        "editions": {
            "community": ["basic nodes", "templates"],
            "business": ["AI governance", "quality checks", "advanced templates"],
            "enterprise": ["multi-tenant", "federation", "compliance"]
        }
    }


@router.get("/catalog", response_model=WorkflowCatalog)
async def get_workflow_catalog(
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_active_user),
):
    """Get the dynamic workflow node catalog with available components."""
    tenant_id = get_safe_attr(current_user, "tenant_id", None) or get_current_tenant_id()
    edition = get_safe_attr(current_user, "edition", "community")

    # Use dynamic catalog service
    catalog_service = DynamicNodeCatalogService(db, caller=mcp_caller(current_user))
    catalog = await catalog_service.get_catalog(tenant_id, edition)
    
    return catalog


@router.get("/", response_model=List[WorkflowResponse])
async def list_workflows(
    response: Response,
    skip: int = Query(0, ge=0),
    limit: int = Query(500, ge=1, le=5000),
    category: Optional[str] = None,
    is_template: Optional[bool] = None,
    search: Optional[str] = None,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_active_user),
):
    """List the caller's workflows.

    Tenant-scoped, fail closed. This previously ran an unscoped
    `select(WorkflowDefinition)` — `current_user` was injected for
    authentication and never used to scope — so any authenticated user was
    returned every workflow in the database. Confirmed live on Beast
    2026-08-19: a `default-tenant` caller received all 40 workflows across two
    tenants.

    The superuser branch skips this filter, but the session is still bound to the
    caller's tenant (get_db) and row-level security holds, so a superuser sees
    their own tenant's workflows. Ruled 3 Dec 2026: superuser requests get no
    cross-tenant reach; a real admin need gets an explicit get_admin_db path
    with an audit row (fix-queue: is_superuser cross-tenant branches).
    """
    attach_upgrade_hints(response, "workflows")
    query = select(WorkflowDefinition)

    if not is_superuser(current_user):
        caller_tenant = resolve_caller_tenant(current_user)
        if not caller_tenant:
            # Fail closed: an underivable tenant denies rather than widening to
            # everything. core/authz.py — "never default to a shared/permissive
            # tenant".
            return []
        query = query.filter(WorkflowDefinition.tenant_id == caller_tenant)
    
    # WorkflowDefinition has no `category` or `is_template` columns (the model is
    # user-workflows only; templates live in WorkflowTemplate). Accept those
    # query params for API back-compat but don't filter on non-existent columns.
    if search:
        query = query.filter(WorkflowDefinition.name.ilike(f"%{search}%"))
    
    # Apply pagination
    query = query.offset(skip).limit(limit).order_by(WorkflowDefinition.created_at.desc())
    
    # Execute query
    result = await db.execute(query)
    workflows = result.scalars().all()
    
    # Convert to response models with error handling
    valid_workflows = []
    for workflow in workflows:
        try:
            # Try to convert workflow definition positions if needed
            if workflow.definition and isinstance(workflow.definition, dict):
                workflow_def = workflow.definition
                # Fix node positions if they're arrays
                if 'nodes' in workflow_def and isinstance(workflow_def['nodes'], list):
                    for node in workflow_def['nodes']:
                        if 'position' in node and isinstance(node['position'], list):
                            if len(node['position']) >= 2:
                                # Convert array [x, y] to object {x: x, y: y}
                                node['position'] = {
                                    'x': float(node['position'][0]),
                                    'y': float(node['position'][1])
                                }
                                logger.warning(f"Fixed position format for workflow {workflow.id} node {node.get('id', 'unknown')}")
            
            # Validate and add to response
            valid_workflows.append(WorkflowResponse.model_validate(workflow))
            
        except Exception as e:
            # Log the error but don't fail the entire request
            logger.error(f"Failed to validate workflow {workflow.id}: {str(e)}")
            logger.debug(f"Workflow {workflow.id} definition causing error: {workflow.definition}")
            
            # Optionally, add a minimal version of the workflow with error info
            try:
                # Create a minimal response without the problematic definition
                minimal_workflow = {
                    'id': str(workflow.id),
                    'name': workflow.name or f"Workflow {workflow.id}",
                    'description': workflow.description or "Error loading workflow definition",
                    'created_at': workflow.created_at,
                    'updated_at': workflow.updated_at,
                    'active': workflow.active,
                    'tenant_id': workflow.tenant_id,
                    'definition': {'error': 'Invalid workflow definition format', 'nodes': [], 'edges': []},
                    'tags': workflow.tags or []
                }
                valid_workflows.append(WorkflowResponse.model_validate(minimal_workflow))
                logger.info(f"Added minimal version of workflow {workflow.id} due to validation errors")
            except Exception as e2:
                logger.error(f"Could not create minimal workflow for {workflow.id}: {str(e2)}")
                # Skip this workflow entirely
                continue
    
    return valid_workflows


@router.post("/", response_model=WorkflowResponse, status_code=201)
async def create_workflow(
    workflow_data: WorkflowCreate,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_active_user),
):
    """Create a new workflow."""
    t0 = time.monotonic()
    # Check workflow limit
    tenant_id = get_safe_attr(current_user, "tenant_id", None) or writer_tenant(db)
    await enforce_limit(db, tenant_id, LimitType.WORKFLOWS)
    logger.info(f"[TIMING] create_workflow license_check={time.monotonic() - t0:.3f}s")

    workflow_service = WorkflowService(db)

    # Check if creating from template
    if workflow_data.template_id:
        # Use the template service's instantiate method which properly handles everything
        template_service = create_workflow_template_service()

        from schemas.workflow_templates import InstantiateTemplateRequest
        instantiate_request = InstantiateTemplateRequest(
            name=workflow_data.name,
            description=workflow_data.description,
            parameters=workflow_data.parameters if hasattr(workflow_data, 'parameters') else {}
        )

        # Use the working instantiate method. A phi template is an
        # administrator's to instantiate (ForbiddenError otherwise).
        try:
            result = await template_service.instantiate_template(
                db=db,
                template_id=workflow_data.template_id,
                user_id=get_safe_user_id(current_user),
                request=instantiate_request
            )
        except ForbiddenError as e:
            raise HTTPException(status_code=403, detail=str(e))
        except ReservedWorkflowName as e:
            raise HTTPException(status_code=422, detail=str(e))

        # Get the created workflow
        workflow_id = result.get('workflow_id')
        if not workflow_id:
            raise HTTPException(status_code=500, detail="Failed to create workflow from template")

        # Load the created workflow to return it
        from sqlalchemy import select
        from models.community import WorkflowDefinition
        query = select(WorkflowDefinition).where(WorkflowDefinition.id == workflow_id)
        db_result = await db.execute(query)
        workflow = db_result.scalar_one_or_none()

        if not workflow:
            raise HTTPException(status_code=500, detail="Workflow created but not found")
    else:
        # Create workflow from definition
        if not workflow_data.definition:
            raise HTTPException(
                status_code=400,
                detail="Either template_id or definition must be provided"
            )
        # Only the server's governance writes the Q/G/S/M stamp and the curated PHI marker: a client's
        # claim to either is dropped before Q/G/S/M runs (apply_qgsm skips a stamped definition).
        from schemas.workflow import WorkflowDefinitionSchema

        workflow_data.definition = WorkflowDefinitionSchema(**without_governance_claims(workflow_data.definition))
        # A phi definition, or a protected template id, is an administrator's to give.
        try:
            check_identity_grant(workflow_data.definition.model_dump(), is_superuser(current_user))
        except DefinitionChangeForbidden as e:
            raise HTTPException(status_code=403, detail=str(e))

        # Apply Q/G/S/M metadata before saving (Business/Enterprise)
        # Prefer dynamic (risk-driven) path when db is available
        t_qgsm = time.monotonic()
        # Fails closed: a Q/G/S/M failure refuses the save (Community has none and saves as before).
        from services.workflow_governance import GovernanceUnavailable, apply_governance

        try:
            qgsm_result = await apply_governance(
                {"definition": workflow_data.definition},
                context={"prompt": workflow_data.description or workflow_data.name},
                db=db,
            )
        except GovernanceUnavailable as gov_err:
            await db.rollback()  # Clear any dirty session state from failed Q/G/S/M
            raise HTTPException(status_code=503, detail=str(gov_err))
        enhanced_defn = qgsm_result.get("definition")
        if enhanced_defn is not None:
            # Re-wrap as Pydantic model so downstream create_workflow works
            if isinstance(enhanced_defn, dict):
                workflow_data.definition = WorkflowDefinitionSchema(**enhanced_defn)
            else:
                workflow_data.definition = enhanced_defn
        logger.info(f"[TIMING] create_workflow qgsm={time.monotonic() - t_qgsm:.3f}s")

        t_db = time.monotonic()
        # A reserved name is an administrator's to use (ReservedWorkflowName).
        try:
            workflow = await workflow_service.create_workflow(
                workflow_data, tenant_id=tenant_id, actor_is_admin=is_superuser(current_user),
                actor_id=get_safe_user_id(current_user))
        except ReservedWorkflowName as e:
            raise HTTPException(status_code=422, detail=str(e))
        logger.info(f"[TIMING] create_workflow db_insert={time.monotonic() - t_db:.3f}s")
    
    # Track usage
    tracker = await get_usage_tracker(db)
    await tracker.track_usage(
        tenant_id=tenant_id,
        metric_type="workflows_created",
        metadata={"workflow_id": str(workflow.id), "name": workflow.name}
    )

    logger.info(f"[TIMING] create_workflow total={time.monotonic() - t0:.3f}s workflow_id={workflow.id}")
    return WorkflowResponse.model_validate(workflow)


@router.post("/from-template", response_model=WorkflowResponse, status_code=201)
async def create_workflow_from_template(
    request: WorkflowFromTemplate,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_active_user),
):
    """Create a workflow from a template."""
    # Check workflow limit
    tenant_id = get_safe_attr(current_user, "tenant_id", None) or writer_tenant(db)
    await enforce_limit(db, tenant_id, LimitType.WORKFLOWS)
    
    workflow_service = WorkflowService(db)
    template_service = create_workflow_template_service()
    
    # Get template by ID (convert string to UUID if needed)
    import uuid
    try:
        template_uuid = uuid.UUID(request.template_id) if isinstance(request.template_id, str) else request.template_id
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid template ID format")

    # Use the template service's instantiate method - the ONE correct implementation
    from schemas.workflow_templates import InstantiateTemplateRequest
    instantiate_request = InstantiateTemplateRequest(
        name=request.name,
        description=request.description,
        parameters=request.parameters if hasattr(request, 'parameters') and request.parameters is not None else {}
    )

    try:
        result = await template_service.instantiate_template(
            db=db,
            template_id=template_uuid,
            user_id=get_safe_user_id(current_user),
            request=instantiate_request
        )
    except ForbiddenError as e:  # a phi template is an administrator's to instantiate
        raise HTTPException(status_code=403, detail=str(e))
    except ReservedWorkflowName as e:
        raise HTTPException(status_code=422, detail=str(e))

    # Get the created workflow definition
    workflow_def_id = result.get('workflow_definition_id') or result.get('workflow_id')
    if not workflow_def_id:
        raise HTTPException(status_code=500, detail="Failed to create workflow from template")

    from models.community import WorkflowDefinition
    from sqlalchemy import select
    query = select(WorkflowDefinition).where(WorkflowDefinition.id == workflow_def_id)
    db_result = await db.execute(query)
    workflow = db_result.scalar_one_or_none()

    if not workflow:
        raise HTTPException(status_code=500, detail="Workflow created but not found")
    
    return WorkflowResponse.model_validate(workflow)


@router.get("/{workflow_id}", response_model=WorkflowResponse)
async def get_workflow(
    workflow_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_active_user),
):
    """Get a specific workflow."""
    result = await db.execute(
        select(WorkflowDefinition).filter(WorkflowDefinition.id == workflow_id)
    )
    workflow = result.scalar_one_or_none()

    if not workflow:
        raise HTTPException(status_code=404, detail="Workflow not found")
    assert_tenant_access(workflow, current_user, resource_name="Workflow")

    return WorkflowResponse.model_validate(workflow)


# Metadata a duplicate starts fresh on: its own lifecycle status, and nothing
# that would make the copy run on someone else's schedule or trigger.
_DUPLICATE_RESET_METADATA = {"status", "schedule", "schedules", "trigger", "triggers"}


@router.post("/{workflow_id}/duplicate", response_model=WorkflowResponse, status_code=201)
async def duplicate_workflow(
    workflow_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_active_user),
):
    """Copy a workflow into the caller's workspace as a draft.

    The copy keeps the definition, description and tags; it carries no
    schedule or trigger, so it runs only when someone runs it.
    """
    result = await db.execute(
        select(WorkflowDefinition).filter(WorkflowDefinition.id == workflow_id)
    )
    source = result.scalar_one_or_none()
    if not source:
        raise HTTPException(status_code=404, detail="Workflow not found")
    assert_tenant_access(source, current_user, resource_name="Workflow")
    # Copying a phi workflow (or one made from a protected template) gives the
    # copy that identity: an administrator's act.
    try:
        check_identity_grant(source.definition, is_superuser(current_user))
    except DefinitionChangeForbidden as e:
        raise HTTPException(status_code=403, detail=str(e))

    tenant_id = resolve_caller_tenant(current_user) or source.tenant_id
    marker = managed_by(source)
    metadata = {
        k: v for k, v in (source.workflow_metadata or {}).items()
        if k not in _DUPLICATE_RESET_METADATA and k != MANAGED_KEY
    }
    metadata["status"] = "draft"
    metadata["duplicated_from"] = str(source.id)
    copy_name = f"Copy of {source.name}"[:256]
    try:
        check_workflow_name(copy_name, is_superuser(current_user))
    except ReservedWorkflowName as e:
        raise HTTPException(status_code=422, detail=str(e))
    from core.enforcement_dependency import enforce_workflow_creation
    await enforce_workflow_creation(db, tenant_id)
    copy = WorkflowDefinition(
        name=copy_name,
        description=source.description,
        definition=grant_if_protected(source.definition, get_safe_user_id(current_user)),
        active=True,
        tags=copy_tags(source.tags, marker),
        tenant_id=tenant_id,
        workflow_metadata=metadata,
        autonomy_level=source.autonomy_level,
        autonomy_locked=bool(source.autonomy_locked),
        # The copy is its copier's: never the source's owner.
        run_as_user_id=owner_for(get_safe_user_id(current_user)),
    )
    db.add(copy)
    await db.commit()
    await db.refresh(copy)
    return WorkflowResponse.model_validate(copy)


@router.get("/{workflow_id}/status")
async def get_workflow_status(
    workflow_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_active_user),
):
    """Get the execution status of a workflow."""
    import logging
    logger = logging.getLogger(__name__)
    logger.info(f"Getting status for workflow: {workflow_id}")
    
    # First check if workflow exists
    result = await db.execute(
        select(WorkflowDefinition).filter(WorkflowDefinition.id == workflow_id)
    )
    workflow = result.scalar_one_or_none()
    
    if not workflow:
        logger.error(f"Workflow not found: {workflow_id}")
        raise HTTPException(status_code=404, detail="Workflow not found")
    # Fail-closed tenant scoping: the run-view status payload now exposes
    # per-node inputs/outputs (draft text, recipients, PII), so a cross-tenant
    # read here would leak another tenant's execution data.
    assert_tenant_access(workflow, current_user, resource_name="Workflow")

    # Prefer the most recent WorkflowExecution row. The execute endpoint
    # creates these and they carry the live status (running/paused/completed/
    # failed). WorkflowInstance rows are typically seeded once and never
    # advanced past PENDING, so checking them first masked active executions
    # — the UI polling stayed stuck at 'pending' even while the workflow was
    # actually progressing. Demo bug surfaced by the Txley walkthrough:
    # demo.py's seed creates a WorkflowInstance and every subsequent /execute
    # creates a WorkflowExecution; the latter is what the UI needs.
    exec_result = await db.execute(
        select(WorkflowExecution)
        .filter(WorkflowExecution.workflow_id == workflow_id)
        .order_by(WorkflowExecution.created_at.desc())
        .limit(1)
    )
    execution = exec_result.scalar_one_or_none()

    if execution:
        # Per-node states keyed by node_id so the canvas can color nodes by
        # progress. Status is normalized to the string value the UI expects
        # ('completed' | 'failed' | 'running' | 'pending' | etc.). Outputs
        # are passed through so the dry-run interception border can render.
        node_rows = (await db.execute(
            select(NodeExecution).where(NodeExecution.execution_id == execution.id)
        )).scalars().all()
        node_states: Dict[str, Any] = {}
        for row in node_rows:
            raw_status = row.status.value if hasattr(row.status, 'value') else row.status
            node_states[row.node_id] = {
                "status": str(raw_status or "pending").lower(),
                "node_type": row.node_type,  # lets the UI tag action-needed nodes
                "started_at": row.started_at,
                "completed_at": row.completed_at,
                "duration_ms": row.duration_ms,
                # inputs + outputs let the run view show what fed each node and
                # what it produced (incl. the aiProcess draft). Both are real
                # persisted data and are present even in dry-run: only
                # side-effect nodes are simulated, and the per-node row keeps
                # whatever the node actually returned. See node-output drawer.
                "inputs": row.inputs or {},
                "outputs": row.outputs or {},
                "error": (row.error_details or {}).get("error") if row.error_details else None,
            }
        return {
            "workflow_id": workflow_id,
            "execution_id": str(execution.id),
            "status": execution.status.value if hasattr(execution.status, 'value') else execution.status,
            "started_at": execution.started_at,
            "completed_at": execution.completed_at,
            "outputs": execution.output_data or {},
            "context": execution.context or {},
            "dry_run": (execution.context or {}).get("is_dry_run", False),
            "nodes_intercepted": (execution.execution_metadata or {}).get("nodes_intercepted", 0) if hasattr(execution, 'execution_metadata') else 0,
            "error": (execution.error_details or {}).get("error") if execution.error_details else None,
            "node_states": node_states,
        }

    if not execution:
        # Fall back to WorkflowInstance — covers workflows that have a
        # config-level instance but never been executed.
        instance_result = await db.execute(
            select(WorkflowInstance)
            .filter(WorkflowInstance.definition_id == workflow_id)
            .order_by(WorkflowInstance.created_at.desc())
            .limit(1)
        )
        instance = instance_result.scalar_one_or_none()

        if instance:
            # WorkflowInstance's actual model fields are input_data,
            # output_data, instance_metadata (DB column 'metadata'). Prior
            # to this fix the response referenced .context and .outputs —
            # neither exists — so this branch 500'd on any hit.
            meta = getattr(instance, 'instance_metadata', None) or {}
            return {
                "workflow_id": workflow_id,
                "instance_id": instance.id,
                "status": instance.status,
                "started_at": instance.started_at,
                "completed_at": instance.completed_at,
                "context": meta,
                "outputs": instance.output_data or {},
                "dry_run": meta.get("is_dry_run", False),
            }


    # No instance or execution found
    return {
        "workflow_id": workflow_id,
        "status": "not_started",
        "message": "Workflow has not been executed yet"
    }


@router.put("/{workflow_id}", response_model=WorkflowResponse)
async def update_workflow(
    workflow_id: str,
    workflow_update: WorkflowUpdate,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_active_user),
):
    """Update a workflow."""
    # Get existing workflow
    result = await db.execute(
        select(WorkflowDefinition).filter(WorkflowDefinition.id == workflow_id)
    )
    workflow = result.scalar_one_or_none()
    
    if not workflow:
        raise HTTPException(status_code=404, detail="Workflow not found")
    assert_tenant_access(workflow, current_user, resource_name="Workflow")
    await _refuse_granted_change(db, workflow, current_user)

    # Update fields
    update_data = workflow_update.model_dump(exclude_unset=True)
    marker = managed_by(workflow)
    if marker and "definition" in update_data:
        raise HTTPException(status_code=409, detail=managed_steps_detail(marker))
    if "autonomy_locked" in update_data and update_data["autonomy_locked"] is None:
        raise HTTPException(status_code=422, detail="autonomy_locked must be true or false")
    # Moving the dial or its lock is an administrator's job; a full-object
    # save that repeats the current values is fine.
    try:
        check_autonomy_change(workflow, update_data, is_superuser(current_user))
        # What the definition says it is (phi, its template, a phi workflow's
        # name) changes only as an administrator's act, or not at all.
        check_definition_change(workflow, update_data, is_superuser(current_user))
    except (AutonomyChangeForbidden, DefinitionChangeForbidden) as e:
        raise HTTPException(status_code=403, detail=str(e))
    except (PhiDefinitionChangeForbidden, ReservedWorkflowName) as e:
        raise HTTPException(status_code=422, detail=str(e))

    # A definition update keeps the keys it does not carry; a PHI workflow
    # keeps its phi flag and templateId (422 for an update that would not).
    if "definition" in update_data:
        try:
            if update_data["definition"] is None:
                refuse_clearing_phi_definition(workflow.definition)
            else:
                update_data["definition"] = regrant_on_admin_update(
                    workflow.definition,
                    merge_definition_update(workflow.definition,
                                            with_stored_governance(workflow.definition,
                                                                   update_data["definition"])),
                    is_superuser(current_user), get_safe_user_id(current_user))
        except PhiDefinitionChangeForbidden as e:
            raise HTTPException(status_code=422, detail=str(e))

    # Validate definition if provided
    if "definition" in update_data and update_data["definition"]:
        definition = update_data["definition"]
        if not isinstance(definition, dict):
            raise HTTPException(status_code=400, detail="Definition must be a JSON object")
        nodes = definition.get("nodes", [])
        node_ids = {n.get("id") for n in nodes if isinstance(n, dict)}
        for edge in definition.get("edges", []):
            source = edge.get("source")
            target = edge.get("target")
            if source and source not in node_ids:
                raise HTTPException(status_code=400, detail=f"Edge references missing source node: {source}")
            if target and target not in node_ids:
                raise HTTPException(status_code=400, detail=f"Edge references missing target node: {target}")
        workflow.version += 1

    # `status` and `category` have no columns — they live inside the JSON
    # `workflow_metadata`, which is where WorkflowService.create_workflow writes
    # them and where WorkflowResponse.extract_metadata_fields reads them back.
    # setattr'ing them set a transient Python attribute that committed cleanly
    # and stored nothing, so an archive request returned 200 and did nothing.
    metadata_backed = {"status", "category", "is_template", "template_id"}
    metadata_updates = {f: v for f, v in update_data.items() if f in metadata_backed}

    audit_workflow_dial_change(db, workflow, update_data, get_safe_user_id(current_user), via="api")
    for field, value in update_data.items():
        if field not in metadata_backed:
            setattr(workflow, field, value)

    if metadata_updates:
        # Merge, and REASSIGN rather than mutate: a plain JSON column is not
        # change-tracked, so an in-place edit would be dropped at flush — a
        # silent no-op replacing the one being fixed. Merging (not replacing)
        # keeps sibling keys such as template_id intact.
        merged = dict(workflow.workflow_metadata or {})
        merged.update(metadata_updates)
        workflow.workflow_metadata = merged

    try:
        await db.commit()
        await db.refresh(workflow)
    except Exception as e:
        await db.rollback()
        raise failure_answer(logger, "save workflow", e)

    return WorkflowResponse.model_validate(workflow)


@router.delete("/{workflow_id}", status_code=204)
async def delete_workflow(
    workflow_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_active_user),
):
    """Delete a workflow and all related records."""
    # Get existing workflow
    result = await db.execute(
        select(WorkflowDefinition).filter(WorkflowDefinition.id == workflow_id)
    )
    workflow = result.scalar_one_or_none()
    
    if not workflow:
        raise HTTPException(status_code=404, detail="Workflow not found")
    assert_tenant_access(workflow, current_user, resource_name="Workflow")
    await _refuse_granted_change(db, workflow, current_user)

    # Import models that have foreign keys to workflow_definitions
    from models.workflow_execution import WorkflowExecution, WorkflowTrigger, WorkflowSchedule
    from sqlalchemy import delete
    
    # Delete related records in correct order to avoid foreign key violations
    # Use proper delete statements without select
    
    # Delete workflow executions
    await db.execute(
        delete(WorkflowExecution).where(WorkflowExecution.workflow_id == workflow_id)
    )
    
    # Delete workflow instances
    await db.execute(
        delete(WorkflowInstance).where(WorkflowInstance.definition_id == workflow_id)
    )
    
    # Delete workflow triggers
    await db.execute(
        delete(WorkflowTrigger).where(WorkflowTrigger.workflow_id == workflow_id)
    )
    
    # Delete workflow schedules
    await db.execute(
        delete(WorkflowSchedule).where(WorkflowSchedule.workflow_id == workflow_id)
    )
    
    # Now delete the workflow itself
    await db.delete(workflow)
    await db.commit()
    
    return None


@router.get("/{workflow_id}/instances", response_model=List[WorkflowInstanceResponse])
async def list_workflow_instances(
    workflow_id: str,
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=1000),
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_active_user),
):
    """List instances of a workflow."""
    # Check workflow exists
    result = await db.execute(
        select(WorkflowDefinition).filter(WorkflowDefinition.id == str(workflow_id))
    )
    workflow = result.scalar_one_or_none()
    
    if not workflow:
        raise HTTPException(status_code=404, detail="Workflow not found")
    assert_tenant_access(workflow, current_user, resource_name="Workflow")

    # Get instances
    query = (
        select(WorkflowInstance)
        .filter(WorkflowInstance.definition_id == workflow_id)
        .options(selectinload(WorkflowInstance.steps))
        .offset(skip)
        .limit(limit)
        .order_by(WorkflowInstance.created_at.desc())
    )
    
    result = await db.execute(query)
    instances = result.scalars().all()
    
    return [WorkflowInstanceResponse.model_validate(instance) for instance in instances]


@router.post("/{workflow_id}/execute", response_model=WorkflowExecutionResponse)
async def execute_workflow(
    workflow_id: str,
    request: WorkflowExecuteRequest = WorkflowExecuteRequest(),
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_active_user),
):
    """Execute a workflow."""
    # Check execution limit
    tenant_id = get_safe_attr(current_user, "tenant_id", None) or writer_tenant(db)
    await enforce_limit(db, tenant_id, LimitType.EXECUTIONS)

    # Check workflow exists
    result = await db.execute(
        select(WorkflowDefinition).filter(WorkflowDefinition.id == str(workflow_id))
    )
    workflow = result.scalar_one_or_none()

    if not workflow:
        raise HTTPException(status_code=404, detail="Workflow not found")
    assert_tenant_access(workflow, current_user, resource_name="Workflow")

    # Track execution start
    import time
    start_time = time.time()

    # Create workflow execution using new service
    execution_service = WorkflowExecutionService(db)
    import uuid

    # Extract dry_run flag and pass via trigger_metadata
    trigger_metadata = {**(request.trigger_metadata or {}), "is_dry_run": request.dry_run}

    # Create execution with tenant/user context for RLS
    user_id = get_safe_user_id(current_user)

    execution = await execution_service.create_execution(
        workflow_id=workflow_id,  # Already a string
        input_data=request.input_data or {},
        triggered_by=request.trigger_source or "manual",
        trigger_metadata=trigger_metadata,
        tenant_id=tenant_id,
        user_id=str(user_id) if user_id else None
    )
    
    # Start execution
    execution = await execution_service.start_execution(
        execution_id=execution.id,
        agent_id=None  # Local execution
    )
    
    # Track workflow execution
    tracker = await get_usage_tracker(db)
    await tracker.track_workflow_execution(
        tenant_id=tenant_id,
        workflow_id=workflow_id,
        duration_seconds=time.time() - start_time,
        status="running",  # Execution is now async
        node_count=len(workflow.definition.get("nodes", []))
    )
    
    # Track in learning loop (Business edition feature)
    try:
        from aictrlnet_business.services.learning_loop_service import learning_loop_service
        
        # Determine initiator type
        is_ai_agent = request.trigger_source == "ai_agent"
        initiated_by = "ai_agent" if is_ai_agent else "human"
        
        # Get initiator ID safely
        user_id = get_safe_user_id(current_user) or "unknown"
        
        # Convert to UUID or use default
        if user_id == "unknown" or not user_id:
            initiator_id = uuid.UUID("00000000-0000-0000-0000-000000000003")  # Default for workflow execution
        else:
            try:
                initiator_id = uuid.UUID(user_id)
            except (ValueError, TypeError):
                initiator_id = uuid.UUID("00000000-0000-0000-0000-000000000003")
        
        # Track execution start in learning loop
        learning_execution = await learning_loop_service.track_workflow_execution(
            db=db,
            workflow_id=uuid.UUID(workflow_id),
            workflow_config=workflow.definition,
            initiated_by=initiated_by,
            initiator_id=initiator_id,
            modifications_made=None
        )
        
        # Store learning execution ID for later update.
        # ORM attribute is `execution_metadata` (column-aliased to `metadata`);
        # writing to `.metadata` clashes with SQLAlchemy's MetaData descriptor.
        execution.execution_metadata = execution.execution_metadata or {}
        execution.execution_metadata["learning_execution_id"] = str(learning_execution.id)
        await db.commit()
    except ImportError:
        # Learning loop is a Business edition feature
        pass
    except Exception as e:
        logger.warning(f"Failed to track execution in learning loop: {str(e)}")
    
    return execution


@router.post("/{workflow_id}/pause", status_code=200)
async def pause_workflow(
    workflow_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_active_user),
):
    """Pause a running workflow."""
    _wf = (await db.execute(
        select(WorkflowDefinition).filter(WorkflowDefinition.id == workflow_id)
    )).scalar_one_or_none()
    if not _wf:
        raise HTTPException(status_code=404, detail="Workflow not found")
    assert_tenant_access(_wf, current_user, resource_name="Workflow")
    await _refuse_granted_change(db, _wf, current_user)
    # Get the latest running instance
    result = await db.execute(
        select(WorkflowInstance)
        .filter(
            WorkflowInstance.definition_id == workflow_id,
            WorkflowInstance.status == "running"
        )
        .order_by(WorkflowInstance.created_at.desc())
        .limit(1)
    )
    instance = result.scalar_one_or_none()
    
    if not instance:
        raise HTTPException(status_code=404, detail="No running workflow instance found")
    
    # Pause the instance
    instance.status = "paused"
    await db.commit()
    
    return {"message": f"Workflow {workflow_id} paused successfully"}


@router.post("/{workflow_id}/resume", status_code=200)
async def resume_workflow(
    workflow_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_active_user),
):
    """Resume a paused workflow."""
    _wf = (await db.execute(
        select(WorkflowDefinition).filter(WorkflowDefinition.id == workflow_id)
    )).scalar_one_or_none()
    if not _wf:
        raise HTTPException(status_code=404, detail="Workflow not found")
    assert_tenant_access(_wf, current_user, resource_name="Workflow")
    await _refuse_granted_change(db, _wf, current_user)
    # Get the latest paused instance
    result = await db.execute(
        select(WorkflowInstance)
        .filter(
            WorkflowInstance.definition_id == workflow_id,
            WorkflowInstance.status == "paused"
        )
        .order_by(WorkflowInstance.created_at.desc())
        .limit(1)
    )
    instance = result.scalar_one_or_none()
    
    if not instance:
        raise HTTPException(status_code=404, detail="No paused workflow instance found")
    
    # Resume the instance
    instance.status = "running"
    await db.commit()
    
    return {"message": f"Workflow {workflow_id} resumed successfully"}


@router.post("/{workflow_id}/cancel", status_code=200)
async def cancel_workflow(
    workflow_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_active_user),
):
    """Cancel a running workflow."""
    _wf = (await db.execute(
        select(WorkflowDefinition).filter(WorkflowDefinition.id == workflow_id)
    )).scalar_one_or_none()
    if not _wf:
        raise HTTPException(status_code=404, detail="Workflow not found")
    assert_tenant_access(_wf, current_user, resource_name="Workflow")
    await _refuse_granted_change(db, _wf, current_user)
    # Get the latest active instance
    result = await db.execute(
        select(WorkflowInstance)
        .filter(
            WorkflowInstance.definition_id == workflow_id,
            WorkflowInstance.status.in_(["running", "paused"])
        )
        .order_by(WorkflowInstance.created_at.desc())
        .limit(1)
    )
    instance = result.scalar_one_or_none()

    if instance:
        instance.status = "cancelled"
        await db.commit()
        return {"message": f"Workflow {workflow_id} cancelled successfully"}

    # Fallback: check WorkflowExecution table (execute endpoint creates these)
    exec_result = await db.execute(
        select(WorkflowExecution)
        .filter(
            WorkflowExecution.workflow_id == workflow_id,
            WorkflowExecution.status.in_([
                WorkflowExecutionStatus.RUNNING,
                WorkflowExecutionStatus.PENDING,
                WorkflowExecutionStatus.PAUSED,
                WorkflowExecutionStatus.RESUMING
            ])
        )
        .order_by(WorkflowExecution.created_at.desc())
        .limit(1)
    )
    execution = exec_result.scalar_one_or_none()

    if execution:
        cancelled = await WorkflowExecutionService(db).cancel_execution(execution.id)
        if cancelled.status == WorkflowExecutionStatus.CANCELLED:
            return {"message": f"Workflow {workflow_id} cancelled successfully"}

    raise HTTPException(status_code=404, detail="No active workflow instance found")


@router.get("/{workflow_id}/executions", response_model=List[WorkflowExecutionResponse])
async def list_workflow_executions(
    workflow_id: str,
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=1000),
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_active_user),
):
    """List executions of a workflow."""
    await _authorize_workflow(db, workflow_id, current_user)
    execution_service = WorkflowExecutionService(db)
    executions = await execution_service.list_executions(
        workflow_id=workflow_id,
        skip=skip,
        limit=limit
    )
    return executions


@router.get("/executions/{execution_id}")
async def get_execution_details(
    execution_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_active_user),
):
    """Get detailed execution information."""
    import uuid
    # Scope by the parent workflow's tenant — this returns per-node inputs/outputs
    # (draft text, recipients, PII), so a cross-tenant read here is the NEW-Z1 leak.
    exec_row = (await db.execute(
        select(WorkflowExecution).filter(WorkflowExecution.id == execution_id)
    )).scalar_one_or_none()
    if not exec_row:
        raise HTTPException(status_code=404, detail="Execution not found")
    await _authorize_workflow(db, exec_row.workflow_id, current_user)
    execution_service = WorkflowExecutionService(db)
    try:
        details = await execution_service.get_execution_details(
            execution_id=uuid.UUID(execution_id)
        )
    except InvalidRequest as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise failure_answer(logger, "get execution details", exc, 404)
    return details


@router.post("/{workflow_id}/triggers", response_model=dict)
async def create_workflow_trigger(
    workflow_id: str,
    trigger_data: WorkflowTriggerCreate,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_active_user),
):
    """Create a trigger for a workflow."""
    import uuid

    # NEW-Z2: only the workflow's tenant may attach a trigger (otherwise an
    # attacker binds a run-as-owner Gmail poller to another tenant's workflow).
    workflow = await _authorize_workflow_change(db, workflow_id, current_user)

    # A server-managed type (the Documents inbox) is created only by an
    # administrator of the workflow's tenant (403), through the owning edition's
    # own checks (422 when it refuses); never inserted here as given.
    if trigger_data.trigger_type in SERVER_MANAGED_TRIGGER_TYPES:
        is_admin = await _is_tenant_admin(db, current_user, workflow)
        try:
            trigger = await create_server_managed_trigger(workflow, trigger_data, is_admin)
        except TriggerRefused as e:
            raise HTTPException(status_code=e.status_code, detail=e.detail)
        return {
            "id": str(trigger.id),
            "workflow_id": str(trigger.workflow_id),
            "trigger_type": trigger.trigger_type,
            "config": trigger.config,
            "is_active": trigger.is_active
        }

    # A webhook trigger is created only by POST /{workflow_id}/triggers/webhook, which generates its id and
    # secret and checks its fields and limit. Stored as given here, a caller could copy another tenant's
    # webhook_id and write their own secret hash and limit.
    if trigger_data.trigger_type.strip().lower() == "webhook":
        raise HTTPException(status_code=400,
                            detail=f"Create a webhook trigger with POST /api/v1/workflows/{workflow_id}/triggers/webhook")

    # Gmail inbound trigger: enrich config so the scheduler can poll run-as-owner.
    # The Business scheduler's _process_gmail_triggers reads owner_user_id/provider/
    # query/processed_ids from this config; owner_user_id has no default, so set it
    # from the authenticated user here.
    if trigger_data.trigger_type == "gmail":
        owner_id = get_safe_user_id(current_user)
        cfg = dict(trigger_data.config or {})
        cfg.setdefault("owner_user_id", str(owner_id) if owner_id else None)
        cfg.setdefault("provider", "google_gmail")
        cfg.setdefault("query", "is:unread")
        cfg.setdefault("poll_interval_seconds", 300)
        cfg.setdefault("processed_ids", [])
        trigger_data.config = cfg
        if not trigger_data.name:
            trigger_data.name = "Gmail inbound"

    # The workflow_triggers.name column is NOT NULL — default it from the type.
    if not trigger_data.name:
        trigger_data.name = f"{trigger_data.trigger_type.capitalize()} trigger"

    execution_service = WorkflowExecutionService(db)
    trigger = await execution_service.create_trigger(
        workflow_id=uuid.UUID(workflow_id),
        trigger_data=trigger_data
    )
    return {
        "id": str(trigger.id),
        "workflow_id": str(trigger.workflow_id),
        "trigger_type": trigger.trigger_type,
        "config": trigger.config,
        "is_active": trigger.is_active
    }


@router.get("/{workflow_id}/triggers")
async def list_workflow_triggers(
    workflow_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_active_user),
):
    """List the triggers configured for a workflow.

    Mirrors the access posture of the rest of this router (e.g. get_workflow):
    the WorkflowDefinition model carries no owner column, so per-user scoping is
    not available here — we at least 404 on a non-existent workflow. The trigger
    ``config`` can hold internal fields (the run-as-owner user id, the dedup
    cursor of processed message ids), so we return only display-safe keys rather
    than the raw config.
    """
    from models.workflow_execution import WorkflowTrigger

    workflow = (
        await db.execute(
            select(WorkflowDefinition).filter(WorkflowDefinition.id == workflow_id)
        )
    ).scalar_one_or_none()
    if not workflow:
        raise HTTPException(status_code=404, detail="Workflow not found")
    # NEW-Z2: only the workflow's tenant may attach triggers/schedules to it
    # (otherwise an attacker binds a run-as-owner Gmail poller to any workflow).
    assert_tenant_access(workflow, current_user, resource_name="Workflow")

    try:
        result = await db.execute(
            select(WorkflowTrigger).where(WorkflowTrigger.workflow_id == workflow_id)
        )
        triggers = result.scalars().all()
    except Exception as e:
        logger.warning(f"Failed to fetch triggers for workflow {workflow_id}: {e}")
        return []

    # Whitelist non-sensitive config keys; drop owner_user_id / processed_ids etc.
    safe_keys = {"query", "provider", "poll_interval_seconds", "webhook_path", "event_pattern", "webhook_url",
                 "accept_fields", "limit_per_minute"}
    return [
        {
            "id": str(t.id),
            "workflow_id": str(t.workflow_id),
            "name": t.name,
            "trigger_type": t.trigger_type,
            "config": {k: v for k, v in (t.config or {}).items() if k in safe_keys},
            "is_active": t.is_active,
        }
        for t in triggers
    ]


@router.get("/{workflow_id}/schedules", response_model=dict)
async def get_workflow_schedules(
    workflow_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_active_user),
):
    """Get all schedules for a workflow."""
    from models.workflow_execution import WorkflowSchedule
    await _authorize_workflow(db, workflow_id, current_user)

    try:
        result = await db.execute(
            select(WorkflowSchedule).where(
                WorkflowSchedule.workflow_id == workflow_id
            )
        )
        schedules = result.scalars().all()
    except Exception as e:
        logger.warning(f"Failed to fetch schedules for workflow {workflow_id}: {e}")
        return {"schedules": [], "total": 0}

    schedule_list = []
    for schedule in schedules:
        schedule_list.append({
            "id": str(schedule.id),
            "workflow_id": str(schedule.workflow_id),
            "name": getattr(schedule, 'name', None),
            "schedule_expression": schedule.schedule_expression,
            "timezone": schedule.timezone,
            "is_active": schedule.is_active,
            "trigger_type": getattr(schedule, 'trigger_type', 'schedule'),
            "next_run_at": schedule.next_run.isoformat() if schedule.next_run else None,
            "last_run": schedule.last_run.isoformat() if getattr(schedule, 'last_run', None) else None,
            "run_count": getattr(schedule, 'run_count', 0),
            "created_at": schedule.created_at.isoformat() if schedule.created_at else None,
            "updated_at": schedule.updated_at.isoformat() if schedule.updated_at else None,
        })

    return {
        "schedules": schedule_list,
        "total": len(schedule_list)
    }


@router.post("/{workflow_id}/schedules", response_model=dict)
async def create_workflow_schedule(
    workflow_id: str,
    schedule_data: WorkflowScheduleCreate,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_active_user),
):
    """Create a schedule for a workflow."""
    import uuid
    # NEW-Z2: only the workflow's tenant may schedule it.
    _wf = (await db.execute(
        select(WorkflowDefinition).filter(WorkflowDefinition.id == workflow_id)
    )).scalar_one_or_none()
    if not _wf:
        raise HTTPException(status_code=404, detail="Workflow not found")
    assert_tenant_access(_wf, current_user, resource_name="Workflow")
    await _refuse_granted_change(db, _wf, current_user)
    execution_service = WorkflowExecutionService(db)
    try:
        schedule = await execution_service.create_schedule(
            workflow_id=uuid.UUID(workflow_id),
            schedule_data=schedule_data
        )
    except InvalidRequest as e:
        raise HTTPException(status_code=400, detail=str(e))
    except ValueError as e:
        raise failure_answer(logger, "create workflow schedule", e, 400)
    return {
        "id": str(schedule.id),
        "workflow_id": str(schedule.workflow_id),
        "schedule_expression": schedule.schedule_expression,
        "timezone": schedule.timezone,
        "is_active": schedule.is_active,
        "next_run": schedule.next_run.isoformat() if schedule.next_run else None
    }


@router.delete("/schedules/{schedule_id}", status_code=204)
async def delete_workflow_schedule(
    schedule_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_active_user),
):
    """Delete a workflow schedule by its own id (not by workflow_id)."""
    from models.workflow_execution import WorkflowSchedule
    import uuid

    try:
        sched_uuid = uuid.UUID(schedule_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid schedule_id")

    schedule = await db.get(WorkflowSchedule, sched_uuid)
    if not schedule:
        raise HTTPException(status_code=404, detail="Schedule not found")
    # NEW-Z2: confine deletion to the owning tenant via the parent workflow.
    parent = (await db.execute(
        select(WorkflowDefinition).filter(WorkflowDefinition.id == str(schedule.workflow_id))
    )).scalar_one_or_none()
    if not parent:
        raise HTTPException(status_code=404, detail="Schedule not found")
    assert_tenant_access(parent, current_user, resource_name="Schedule")
    await _refuse_granted_change(db, parent, current_user)

    await db.delete(schedule)
    await db.commit()
    return Response(status_code=204)


@router.delete("/triggers/{trigger_id}", status_code=204)
async def delete_workflow_trigger(
    trigger_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_active_user),
):
    """Delete a workflow trigger by its own id (not by workflow_id)."""
    from models.workflow_execution import WorkflowTrigger
    import uuid

    try:
        trig_uuid = uuid.UUID(trigger_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid trigger_id")

    trigger = await db.get(WorkflowTrigger, trig_uuid)
    if not trigger:
        raise HTTPException(status_code=404, detail="Trigger not found")
    # NEW-Z2: confine deletion to the owning tenant via the parent workflow.
    parent = (await db.execute(
        select(WorkflowDefinition).filter(WorkflowDefinition.id == str(trigger.workflow_id))
    )).scalar_one_or_none()
    if not parent:
        raise HTTPException(status_code=404, detail="Trigger not found")
    assert_tenant_access(parent, current_user, resource_name="Trigger")
    await _refuse_granted_change(db, parent, current_user)
    # A server-managed trigger (the Documents inbox) is an administrator's to
    # remove, as to create: deleting it switches the practice's intake off.
    if trigger.trigger_type in SERVER_MANAGED_TRIGGER_TYPES and not await _is_tenant_admin(
            db, current_user, parent):
        raise HTTPException(
            status_code=403,
            detail=f"Only an administrator can delete a {trigger.trigger_type} trigger")

    await db.delete(trigger)
    await db.commit()
    return Response(status_code=204)


@router.post("/validate", response_model=WorkflowValidationResult)
async def validate_workflow(
    workflow_definition: Dict[str, Any],
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_active_user),
):
    """Validate a workflow definition before saving or executing."""
    edition = get_safe_attr(current_user, "edition", "community")
    
    nodes = workflow_definition.get("nodes", [])
    edges = workflow_definition.get("edges", [])
    
    # Use catalog service for validation
    catalog_service = DynamicNodeCatalogService(db, caller=mcp_caller(current_user))
    validation_result = await catalog_service.validate_workflow_definition(
        nodes=nodes,
        edges=edges,
        edition=edition
    )
    
    # Add resource estimation
    if validation_result["is_valid"]:
        # Estimate resources based on nodes
        ai_nodes = sum(1 for n in nodes if n.get("type", "").startswith("ai_"))
        mcp_nodes = sum(1 for n in nodes if n.get("type", "").startswith("mcp_"))
        
        validation_result["resource_requirements"] = {
            "compute": "1 vCPU" if ai_nodes == 0 else f"{ai_nodes * 2} vCPU",
            "memory": "2GB" if ai_nodes == 0 else f"{ai_nodes * 4}GB",
            "ml_models": ai_nodes,
            "external_apis": mcp_nodes
        }
        
        # Estimate execution time (rough estimate)
        validation_result["estimated_execution_time"] = (
            len(nodes) * 2 +  # Base time per node
            ai_nodes * 10 +   # AI nodes take longer
            mcp_nodes * 5     # MCP calls add time
        )
    
    return WorkflowValidationResult(**validation_result)


@router.post("/{workflow_id}/schedule")
async def create_workflow_schedule_via_scheduler(
    workflow_id: str,
    schedule_data: WorkflowScheduleCreate,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_active_user),
):
    """Create a schedule for workflow execution (Business/Enterprise only)."""
    # NEW-Z2: only the workflow's tenant may schedule it.
    _wf = (await db.execute(
        select(WorkflowDefinition).filter(WorkflowDefinition.id == workflow_id)
    )).scalar_one_or_none()
    if not _wf:
        raise HTTPException(status_code=404, detail="Workflow not found")
    assert_tenant_access(_wf, current_user, resource_name="Workflow")
    await _refuse_granted_change(db, _wf, current_user)
    scheduler = WorkflowScheduler(db)
    
    # Try to create schedule - will fail with upgrade message if Community
    result = await scheduler.create_schedule(
        workflow_id=workflow_id,
        name=schedule_data.name or f"Schedule for {workflow_id}",
        cron_expression=schedule_data.schedule_expression,
        timezone=schedule_data.timezone,
        config=schedule_data.execution_config or {}
    )
    
    # Check if it's an error (Community edition)
    if isinstance(result, dict) and "error" in result:
        raise HTTPException(status_code=403, detail=result["error"])
    
    return result


@router.post("/{workflow_id}/triggers/webhook")
async def create_webhook_trigger(
    workflow_id: str,
    trigger_data: WorkflowTriggerCreate,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_active_user),
):
    """Create a webhook trigger for workflow (Business/Enterprise only)."""
    await _authorize_workflow_change(db, workflow_id, current_user)
    scheduler = WorkflowScheduler(db)

    # Try to create webhook trigger
    try:
        result = await scheduler.create_webhook_trigger(
            workflow_id=workflow_id,
            name=trigger_data.name,
            webhook_path=trigger_data.config.get("webhook_path", ""),
            config=trigger_data.config
        )
    except InvalidRequest as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    
    # Check if it's an error (Community edition)
    if isinstance(result, dict) and "error" in result:
        raise HTTPException(status_code=403, detail=result["error"])

    # The secret is shown this once; the trigger keeps only its hash (G174).
    return {"id": str(result.id), "workflow_id": str(result.workflow_id), "name": result.name,
            "trigger_type": "webhook", "is_active": result.is_active,
            "config": {k: v for k, v in (result.config or {}).items() if k != "secret_sha256"},
            "secret": getattr(result, "issued_secret", None)}


@router.post("/{workflow_id}/triggers/event")
async def create_event_trigger(
    workflow_id: str,
    trigger_data: WorkflowTriggerCreate,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_active_user),
):
    """Create an event trigger for workflow (Business/Enterprise only)."""
    await _authorize_workflow_change(db, workflow_id, current_user)
    scheduler = WorkflowScheduler(db)

    # Try to create event trigger
    result = await scheduler.create_event_trigger(
        workflow_id=workflow_id,
        name=trigger_data.name,
        event_pattern=trigger_data.config.get("event_pattern", ""),
        config=trigger_data.config
    )
    
    # Check if it's an error (Community edition)
    if isinstance(result, dict) and "error" in result:
        raise HTTPException(status_code=403, detail=result["error"])
    
    return result


@router.get("/triggers/available")
async def get_available_triggers(
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_active_user),
):
    """Get available trigger types for current edition."""
    scheduler = WorkflowScheduler(db)
    return await scheduler.list_available_triggers()


@router.post("/{workflow_id}/trigger")
async def trigger_workflow_manual(
    workflow_id: str,
    trigger_data: Optional[Dict[str, Any]] = None,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_active_user),
):
    """Manually trigger a workflow execution."""
    await _authorize_workflow(db, workflow_id, current_user)
    scheduler = WorkflowScheduler(db)

    import uuid
    user_id = get_safe_user_id(current_user)
    tenant_id = get_safe_attr(current_user, "tenant_id", None) or writer_tenant(db)
    try:
        execution = await scheduler.trigger_workflow(
            workflow_id=uuid.UUID(workflow_id),
            trigger_type=TriggerType.MANUAL,
            trigger_data=trigger_data,
            user_id=str(user_id) if user_id else None,
            tenant_id=tenant_id,
        )
    except InvalidRequest as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise failure_answer(logger, "trigger workflow manual", exc, 404)

    return {
        "execution_id": str(execution.id),
        "workflow_id": str(execution.workflow_id),
        "status": execution.status.value,
        "triggered_by": execution.triggered_by,
        "created_at": execution.created_at.isoformat()
    }


@router.post("/create-manual")
async def create_manual_workflow(
    request_data: Dict[str, Any],
    db: AsyncSession = Depends(get_db),
    current_user = Depends(get_current_active_user)
):
    """
    Create a workflow manually with user-selected enhancements.
    
    This endpoint supports the manual workflow creation path where users:
    1. Define the basic workflow structure (nodes, edges)
    2. Choose which enhancements to apply
    3. Get the workflow enhanced through the unified pipeline
    """
    # A phi definition, or a protected template id, is an administrator's to give.
    try:
        check_identity_grant(request_data.get("definition") or {}, is_superuser(current_user))
    except DefinitionChangeForbidden as e:
        raise HTTPException(status_code=403, detail=str(e))
    try:
        check_workflow_name(request_data.get("name", "Manual Workflow"), is_superuser(current_user))
    except ReservedWorkflowName as e:
        raise HTTPException(status_code=422, detail=str(e))
    try:
        # Extract workflow definition
        workflow_name = request_data.get("name", "Manual Workflow")
        workflow_description = request_data.get("description", "")
        workflow_category = request_data.get("category", "custom")
        # A client's claim to the Q/G/S/M stamp or the curated PHI marker is dropped (as on create).
        workflow_definition = without_governance_claims(request_data.get("definition", {}))
        
        # Extract enhancement options
        enhancements = request_data.get("enhancements", {})
        enhancement_sub_options = request_data.get("enhancementSubOptions", {})
        
        # Check if unified pipeline is available
        try:
            from aictrlnet_business.services.unified_enhancement_pipeline import unified_enhancement_pipeline
            
            # Prepare workflow for enhancement
            workflow_dict = {
                "name": workflow_name,
                "description": workflow_description,
                "definition": workflow_definition
            }
            
            # Prepare enhancement config for manual path
            user_options = enhancements.copy() if enhancements else {}
            if enhancement_sub_options:
                user_options['sub_options'] = enhancement_sub_options
            
            enhancement_config = {
                'source': 'manual',
                'automatic': False,  # Manual creation requires user choice
                'user_options': user_options,
                'context': {
                    'category': workflow_category,
                    'user_id': get_safe_user_id(current_user) or 'anonymous',
                    'edition': 'community'  # Will be overridden by pipeline based on actual edition
                }
            }
            
            # Apply unified enhancement pipeline
            enhanced_workflow = await unified_enhancement_pipeline.enhance(
                workflow_dict,
                enhancement_config,
                db
            )
            
            # Extract enhanced definition
            final_definition = enhanced_workflow.get("definition", workflow_definition)
            
        except ImportError:
            logger.info("Unified enhancement pipeline not available, using basic workflow")
            final_definition = workflow_definition

        # Ensure Q/G/S/M metadata on every node (Business/Enterprise)
        # Prefer dynamic (risk-driven) path when db is available
        # Fails closed: a Q/G/S/M failure refuses the save (Community has none and saves as before).
        from services.workflow_governance import GovernanceUnavailable, apply_governance

        try:
            qgsm_workflow = await apply_governance(
                {"definition": final_definition},
                context={
                    "prompt": workflow_description or workflow_name,
                    "category": workflow_category,
                },
                db=db,
            )
        except GovernanceUnavailable as gov_err:
            await db.rollback()
            raise HTTPException(status_code=503, detail=str(gov_err))
        final_definition = qgsm_workflow.get("definition", final_definition)

        # Create the workflow in database (an administrator's protected
        # identity is stamped with the grant; anyone else's was refused above)
        from core.enforcement_dependency import enforce_workflow_creation
        await enforce_workflow_creation(db, get_safe_attr(current_user, 'tenant_id', None) or writer_tenant(db))
        workflow = WorkflowDefinition(
            name=workflow_name,
            description=workflow_description,
            definition=grant_if_protected(final_definition, get_safe_user_id(current_user)),
            active=True,
            tags=["manual_created", workflow_category],
            tenant_id=get_safe_attr(current_user, 'tenant_id', None) or writer_tenant(db),
            run_as_user_id=owner_for(get_safe_user_id(current_user)),
        )
        
        db.add(workflow)
        await db.commit()
        await db.refresh(workflow)
        
        # Track in learning loop for continuous improvement (Business/Enterprise only)
        try:
            from aictrlnet_business.services.learning_loop_service import LearningLoopService
            learning_service = LearningLoopService()
            
            await learning_service.track_workflow_execution(
                db=db,
                workflow_id=workflow.id,
                workflow_config=final_definition,
                initiated_by='human',  # Manual creation is human-initiated
                initiator_id=get_safe_user_id(current_user),
                modifications_made={
                    'source': 'manual',
                    'category': workflow_category,
                    'enhancements': enhancements,
                    'enhancements_applied': final_definition.get('metadata', {}).get('enhancements_applied', [])
                }
            )
            logger.info("✅ Tracked manual workflow creation in learning loop")
        except ImportError:
            logger.info("Learning loop not available in Community edition")
        except Exception as e:
            logger.warning(f"Could not track in learning loop (non-critical): {e}")
        
        # Now that workflow exists with an ID, connect to backend services
        try:
            from aictrlnet_business.services.workflow_metadata_connector import WorkflowMetadataConnector
            
            connector = WorkflowMetadataConnector()
            workflow_dict = {
                "id": str(workflow.id),
                "name": workflow.name,
                "definition": workflow.definition
            }
            
            connections = await connector.connect_metadata_to_hub_features(workflow_dict, db)
            logger.info(f"✅ Manual workflow connected to services: {connections.get('services_connected', [])}")
            
            # Update workflow metadata with connections
            updated_definition = dict(workflow.definition)
            if 'metadata' not in updated_definition:
                updated_definition['metadata'] = {}
            updated_definition['metadata']['hub_connections'] = connections
            workflow.definition = updated_definition
            
            db.add(workflow)
            await db.commit()
            await db.refresh(workflow)
            
        except ImportError:
            logger.info("WorkflowMetadataConnector not available (Community edition)")
        except Exception as e:
            logger.warning(f"Could not connect workflow to services (non-critical): {e}")
        
        # Track usage
        usage_tracker = await get_usage_tracker(db)
        await usage_tracker.track_usage(
            tenant_id=get_safe_attr(current_user, 'tenant_id', None) or writer_tenant(db),
            metric_type='workflow_manual_creation',
            value=1.0,
            metadata={'workflow_id': str(workflow.id), 'user_id': get_safe_user_id(current_user) or 'anonymous'}
        )
        
        return WorkflowResponse.model_validate(workflow)

    except HTTPException:
        raise  # a refusal (402 at the plan's workflow limit, 403, 422) keeps its status
    except Exception as e:
        raise failure_answer(logger, "create manual workflow", e)
