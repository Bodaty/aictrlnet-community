"""Workflow template service for managing template operations."""

import asyncio
import copy
import json
import os
from pathlib import Path
from typing import List, Optional, Dict, Any
from uuid import UUID
import logging
from datetime import datetime

from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, and_, or_, func
from sqlalchemy.orm import selectinload
from sqlalchemy.exc import IntegrityError

from models.workflow_templates import (
    WorkflowTemplate,
    WorkflowTemplatePermission,
    WorkflowTemplateUsage,
    WorkflowTemplateReview
)
from models.user import User
from models.community_complete import WorkflowInstance
from schemas.workflow_templates import (
    WorkflowTemplateCreate,
    WorkflowTemplateUpdate,
    WorkflowTemplateResponse,
    WorkflowTemplateDetail,
    TemplatePermission,
    TemplatePermissionCreate,
    TemplateListRequest,
    TemplateUsageCreate,
    TemplateReviewCreate,
    TemplateReviewUpdate,
    InstantiateTemplateRequest,
    ForkTemplateRequest,
    CustomizationLevel
)
from core.exceptions import NotFoundError, ForbiddenError, ValidationError
from core.error_refs import log_failure

logger = logging.getLogger(__name__)

# Template metadata a workflow made from the template keeps in its own metadata
# column, where the code that reads it looks first (``public_entry``: the public
# front door, services/public_entry).
PROMOTED_TEMPLATE_METADATA = ("public_entry",)


def promoted_template_metadata(definition: Any) -> Dict[str, Any]:
    """The ``PROMOTED_TEMPLATE_METADATA`` objects in a template definition's metadata."""
    import copy

    metadata = definition.get("metadata") if isinstance(definition, dict) else None
    if not isinstance(metadata, dict):
        return {}
    return {key: copy.deepcopy(metadata[key]) for key in PROMOTED_TEMPLATE_METADATA
            if isinstance(metadata.get(key), dict)}


def load_contained_template(definition_path: str, roots) -> Dict[str, Any]:
    """Load a template JSON from the first root that contains it.

    Path containment, mirroring FileProcessNode (nodes/implementations/
    file_process_node.py): resolve with realpath and require the result to sit
    under the root it was resolved against, so `..` cannot climb out and a
    symlink cannot point away. Absolute paths are rejected outright — every
    legitimate stored value is relative to an edition tree.

    All three editions share this. Business and Enterprise previously each
    carried their own copy that read absolute paths "as-is" and included the
    process CWD as a search base.

    Raises FileNotFoundError when the template is not found under any root, and
    ValueError when the path itself is unacceptable.
    """
    if not definition_path or not isinstance(definition_path, str):
        raise ValueError("definition_path is required and must be a string")
    if os.path.isabs(definition_path) or definition_path.startswith("\\"):
        raise ValueError(
            f"definition_path must be relative to a template root: {definition_path!r}"
        )
    if os.path.splitdrive(definition_path)[0]:
        raise ValueError(f"definition_path must not carry a drive: {definition_path!r}")

    for root in roots:
        if root is None:
            continue
        real_root = os.path.realpath(str(root))
        candidate = os.path.realpath(os.path.join(real_root, definition_path))
        # commonpath raises on inputs from different drives/roots; treat that as
        # "not contained" rather than letting it escape as an unrelated error.
        try:
            contained = os.path.commonpath([candidate, real_root]) == real_root
        except ValueError:
            contained = False
        if not contained:
            logger.warning(
                "Rejected template path %r: resolves outside %s", definition_path, real_root
            )
            continue
        if os.path.isfile(candidate):
            with open(candidate, "r") as f:
                return json.load(f)

    raise FileNotFoundError(f"Template file not found: {definition_path}")


def _relative_to_root(path: str, root) -> Optional[str]:
    """An absolute path under root, as a path relative to it; None otherwise.

    Sync (realpath touches the filesystem): call via asyncio.to_thread.
    """
    if not os.path.isabs(path):
        return None
    real_root = os.path.realpath(str(root))
    real = os.path.realpath(path)
    try:
        if os.path.commonpath([real, real_root]) != real_root:
            return None
    except ValueError:
        return None
    return os.path.relpath(real, real_root)


# Community's own template tree, as each image ships it:
# - this module's edition root: editions/community/workflow-templates, i.e.
#   /workspace/editions/community/workflow-templates in the Business and Enterprise
#   images (editions/business/Dockerfile:17, editions/enterprise/Dockerfile:26,
#   selfhosted/Dockerfile.enterprise:20, gcp/dockerfiles/Dockerfile.enterprise-service:24,
#   gcp/dockerfiles/Dockerfile.enterprise-seed-job:20) and /app/workflow-templates in
#   Community's (editions/community/Dockerfile:12, COPY . /app);
# - /app/workflow-templates and /workflow-templates, where compose mounts it.
# Never a path relative to the working directory: the seed scripts run from each
# edition's directory (selfhosted/startup-enterprise.sh run_seed), and from Business's
# a relative "workflow-templates" is Business's tree, whose templates were then seeded
# and labelled as Community's.
_COMMUNITY_TEMPLATE_ROOTS = (
    Path(__file__).resolve().parents[2] / "workflow-templates",
    Path("/app/workflow-templates"),
    Path("/workflow-templates"),
)


def community_template_root() -> Optional[Path]:
    """Community's template tree: $AICTRLNET_TEMPLATE_DIR if set, else the first shipped root with a system/ dir."""
    override = os.environ.get("AICTRLNET_TEMPLATE_DIR")
    if override:
        return Path(override)
    for root in _COMMUNITY_TEMPLATE_ROOTS:
        if (root / "system").is_dir():
            return root
    return None


_EDITION_ORDER = ("community", "business", "enterprise")


def visible_editions(edition: Optional[str]) -> List[str]:
    """The template editions a running edition offers: its own and every lower one."""
    edition = (edition or "community").lower()
    if edition not in _EDITION_ORDER:
        return ["community"]
    return list(_EDITION_ORDER[:_EDITION_ORDER.index(edition) + 1])


def reconcile_system_template_edition(row, definition_path: str, edition: str) -> bool:
    """Correct a seeded system template's edition from the file that defines it.

    Seeding is first-name-wins, and a template's label depended on which loader
    reached it first (Business's templates were labelled Community's when a seed
    ran from Business's directory). A row is corrected only when it is this file's
    row: same name (the caller's lookup) and the same stored definition_path.
    Returns True when the label changed.
    """
    if row.definition_path == definition_path and row.edition != edition:
        row.edition = edition
        return True
    return False


# Synchronous filesystem primitives. Async callers MUST reach these through
# asyncio.to_thread: a blocking syscall on the event loop parks the whole
# worker in uninterruptible D-state whenever the VirtioFS mount stalls, and a
# D-state task cannot be killed — not by gunicorn's timeout, not by SIGKILL,
# not by `docker kill`.
def _read_json(path: Path) -> Dict[str, Any]:
    with open(path, 'r') as f:
        return json.load(f)


def _list_category_json_files(system_dir: Path, categories: Optional[set] = None) -> List[tuple]:
    """Return (category_dir, [template files]) for each category directory."""
    if not system_dir.exists():
        return []
    found = []
    for category_dir in sorted(system_dir.iterdir()):
        if not category_dir.is_dir():
            continue
        if categories is not None and category_dir.name not in categories:
            continue
        files = [f for f in sorted(category_dir.glob("*.json"))
                 if not f.name.endswith('.metadata.json')]
        found.append((category_dir, files))
    return found


from services.run_as import owner_for

class WorkflowTemplateService:
    """Service for managing workflow templates."""
    
    def __init__(self):
        """Initialize the workflow template service."""
        self.base_template_dir = community_template_root()
        if self.base_template_dir is None:
            # Every image ships Community's tree (see community_template_root); none
            # found means a broken image. User templates no longer live here (they are
            # in the database), so this only leaves Community's system templates unseeded.
            self.base_template_dir = Path.home() / ".aictrlnet" / "workflow-templates"
            logger.warning(f"No Community templates found, using fallback: {self.base_template_dir.absolute()}")
        else:
            logger.info(f"Community templates: {self.base_template_dir}")

        self.system_dir = self.base_template_dir / "system"
        self.org_dir = self.base_template_dir / "organization"
        self.personal_dir = self.base_template_dir / "personal"
        # Nothing is written under these: the root is the image's own tree, and user
        # templates are stored in the database. personal_dir/org_dir only name a template.
    
    def _load_template_preview(self, definition_path: str) -> Optional[Dict[str, Any]]:
        """Load preview data from a template definition file."""
        try:
            # Try multiple potential paths. definition_path is stored relative
            # (e.g. "workflow-templates/system/data/x.json"); resolve it against
            # the live edition mounts. The old /workspace/aictrlnet-fastapi* paths
            # were dead monolith mounts and have been removed.
            paths_to_try = [
                Path(definition_path),
                self.base_template_dir.parent / definition_path,
                Path("/workspace/editions/community") / definition_path,
                Path("/workspace/editions/business") / definition_path,
                Path("/workspace/editions/enterprise") / definition_path,
            ]

            template_file = None
            for path in paths_to_try:
                if path.exists():
                    template_file = path
                    break

            if not template_file:
                logger.debug(f"Template file not found: {definition_path}")
                return None

            with open(template_file, 'r') as f:
                template_data = json.load(f)

            return self._preview_from_definition(template_data)
        except Exception as e:
            logger.debug(f"Error loading template preview from {definition_path}: {e}")
            return None

    @staticmethod
    def _preview_from_definition(template_data: Dict[str, Any]) -> Dict[str, Any]:
        """The list preview of a definition: its first 5 nodes and their edges."""
        # Extract preview data (first 5 nodes max)
        # Check if nodes are in workflow field (new format) or root (old format)
        if 'workflow' in template_data and isinstance(template_data['workflow'], dict):
            nodes = template_data['workflow'].get('nodes', [])
            edges = template_data['workflow'].get('edges', [])
        else:
            nodes = template_data.get('nodes', [])
            edges = template_data.get('edges', [])
        
        preview_nodes = nodes[:5] if nodes else []
        preview_edges = [e for e in edges if 
                        e.get('source') in [n.get('id') for n in preview_nodes] and 
                        e.get('target') in [n.get('id') for n in preview_nodes]]
        
        return {
            'preview': {
                'nodes': preview_nodes,
                'edges': preview_edges
            },
            'node_count': len(nodes),
            'edge_count': len(edges)
        }

    async def _template_preview(self, template: WorkflowTemplate) -> Optional[Dict[str, Any]]:
        """A listed template's preview: from its stored definition, else its file (off the loop)."""
        if template.definition is not None:
            try:
                return self._preview_from_definition(template.definition)
            except Exception as e:
                logger.debug(f"Error building the preview of template {template.id}: {e}")
                return None
        return await asyncio.to_thread(self._load_template_preview, template.definition_path)

    async def _read_definition(self, db: AsyncSession, template: WorkflowTemplate) -> Dict[str, Any]:
        """A template's definition: the database copy, else its file.

        User templates live in the database (migration td1ef2in3db4). One created
        before that still has only its file; read here, it is stored at once, so it
        survives the container. That covers the containers the migration couldn't
        see into: Business and Enterprise wrote theirs under their own home dirs.
        """
        if template.definition is not None:
            return copy.deepcopy(template.definition)
        path = str(template.definition_path)
        if not template.is_system and self.base_template_dir is not None:
            under_root = await asyncio.to_thread(_relative_to_root, path, self.base_template_dir)
        else:
            under_root = None
        if under_root is not None:
            # create_template stored absolute paths under this service's template root;
            # read one only from inside that root.
            definition = await asyncio.to_thread(
                load_contained_template, under_root, [self.base_template_dir])
        else:
            definition = await self._load_template_definition(path)
        if not template.is_system:
            await self._store_definition(db, template, definition)
        return definition

    async def _store_definition(self, db: AsyncSession, template: WorkflowTemplate,
                                definition: Dict[str, Any]) -> None:
        """Keep a user template's file-read definition in the database.

        Committed here only when the session has nothing else pending; otherwise it
        goes with the caller's own commit.
        """
        template.definition = definition
        if db.new or db.deleted or any(obj is not template for obj in db.dirty):
            return
        try:
            await db.commit()
            logger.info(f"Stored template {template.id}'s definition from its file in the database")
        except Exception as e:
            await db.rollback()
            logger.warning(f"Could not store template {template.id}'s definition in the database: {e}")
    
    async def _load_template_definition(self, definition_path: str) -> Dict[str, Any]:
        """Load the full template definition from a file, off the event loop.

        Subclasses override the sync body, not this wrapper — a blocking file
        read on the loop is what wedges workers when the mount stalls.
        """
        return await asyncio.to_thread(self._load_template_definition_sync, definition_path)

    def _load_template_definition_sync(self, definition_path: str) -> Dict[str, Any]:
        """Synchronous file read — call via asyncio.to_thread from async methods."""
        # Definition paths are stored relative
        # (e.g. "workflow-templates/system/finance/invoice-intake-starter.json")
        # and the file may live under any edition's tree. The current edition
        # roots MUST be tried, or the detail/preview load silently fails on
        # enterprise/business containers (workflow_definition=None,
        # parameters=[]), which breaks the template preview and the instantiate
        # "Configure Template Parameters" dialog (no editable fields render).
        roots = [self.base_template_dir.parent] if self.base_template_dir else []
        roots += [
            Path("/app"),
            Path("/workspace/editions/community"),
            Path("/workspace/editions/business"),
            Path("/workspace/editions/enterprise"),
        ]
        return load_contained_template(definition_path, roots)

    async def list_templates(
        self,
        db: AsyncSession,
        user_id: str,
        request: TemplateListRequest
    ) -> tuple[List[WorkflowTemplateResponse], int]:
        """List workflow templates accessible to the user."""
        query = select(WorkflowTemplate)
        
        # Build access filter
        access_conditions = []
        
        if request.include_public:
            access_conditions.append(WorkflowTemplate.is_public == True)
        
        if request.include_system:
            access_conditions.append(WorkflowTemplate.is_system == True)
        
        if request.include_private:
            # User's own templates
            access_conditions.append(WorkflowTemplate.owner_id == user_id)
            
            # Templates with explicit permissions
            permission_subquery = select(WorkflowTemplatePermission.template_id).where(
                WorkflowTemplatePermission.user_id == user_id,
                WorkflowTemplatePermission.permission.in_([TemplatePermission.VIEW, TemplatePermission.USE])
            )
            access_conditions.append(WorkflowTemplate.id.in_(permission_subquery))
        
        if access_conditions:
            query = query.where(or_(*access_conditions))
        
        # Apply filters
        if request.category:
            query = query.where(WorkflowTemplate.category == request.category)
        
        if request.tags:
            # Filter by any matching tag
            query = query.where(WorkflowTemplate.tags.overlap(request.tags))
        
        if request.edition:
            query = query.where(WorkflowTemplate.edition == request.edition)
        else:
            # Community edition can only see Community templates by default
            query = query.where(WorkflowTemplate.edition == 'community')
        
        if request.complexity:
            query = query.where(WorkflowTemplate.complexity == request.complexity)
        
        if request.search:
            search_term = f"%{request.search}%"
            query = query.where(
                or_(
                    WorkflowTemplate.name.ilike(search_term),
                    WorkflowTemplate.description.ilike(search_term)
                )
            )
        
        # Count total before pagination
        count_query = select(func.count()).select_from(query.subquery())
        total_result = await db.execute(count_query)
        total = total_result.scalar() or 0
        
        # Apply sorting
        if request.sort_by == "name":
            order_by = WorkflowTemplate.name
        elif request.sort_by == "updated_at":
            order_by = WorkflowTemplate.updated_at
        elif request.sort_by == "usage_count":
            order_by = WorkflowTemplate.usage_count
        elif request.sort_by == "rating":
            order_by = WorkflowTemplate.rating
        else:
            order_by = WorkflowTemplate.created_at
        
        if request.sort_desc:
            order_by = order_by.desc()
        
        query = query.order_by(order_by)
        
        # Apply pagination
        query = query.offset(request.skip).limit(request.limit)
        
        # Execute query
        result = await db.execute(query)
        templates = result.scalars().all()

        # Read-only listing: end the transaction now so the connection isn't
        # 'idle in transaction' while preview file I/O runs (sessions use
        # expire_on_commit=False, so the loaded rows stay usable).
        await db.commit()

        # Add preview data to each template
        responses = []
        for template in templates:
            response = WorkflowTemplateResponse.model_validate(template)

            # Preview from the stored definition, else the file (read off the
            # event loop); skipped when the caller doesn't need it (e.g. MCP
            # list_templates), to avoid per-row file reads.
            if request.load_preview and template.definition_path:
                preview_data = await self._template_preview(template)
                if preview_data:
                    response.preview = preview_data.get('preview')
                    response.node_count = preview_data.get('node_count')
                    response.edge_count = preview_data.get('edge_count')

            responses.append(response)

        return responses, total
    
    async def get_template(
        self,
        db: AsyncSession,
        template_id: UUID,
        user_id: str,
        load_definition: bool = False
    ) -> WorkflowTemplateDetail:
        """Get a specific workflow template."""
        query = select(WorkflowTemplate).where(WorkflowTemplate.id == template_id)
        result = await db.execute(query)
        template = result.scalar_one_or_none()
        
        if not template:
            raise NotFoundError(f"Template {template_id} not found")
        
        # Check access permissions
        if not await self._can_access_template(db, template, user_id):
            raise ForbiddenError("Access denied to this template")
        
        # Create response
        response = WorkflowTemplateDetail.model_validate(template)
        
        # Load owner name if available
        if template.owner_id:
            owner_query = select(User).where(User.id == template.owner_id)
            owner_result = await db.execute(owner_query)
            owner = owner_result.scalar_one_or_none()
            if owner:
                response.owner_name = owner.email
        
        # Check edit/delete permissions
        response.can_edit = await self._can_edit_template(db, template, user_id)
        response.can_delete = await self._can_delete_template(db, template, user_id)
        
        # Load workflow definition if requested
        if load_definition:
            try:
                definition = await self._read_definition(db, template)
                # Check if workflow is in a nested 'workflow' field (new format) or at root (old format)
                if 'workflow' in definition and isinstance(definition['workflow'], dict):
                    response.workflow_definition = definition['workflow']
                else:
                    response.workflow_definition = definition
                response.parameters = definition.get("parameters", [])

                # Derive the counts from what workflow_definition actually
                # holds. list_templates has always populated these from the
                # same file (via _load_template_preview), so a detail response
                # that left them None disagreed with the list about the same
                # template — and the preview dialog gates its
                # "(N nodes, M connections)" caption on both being truthy, so
                # the caption silently vanished on every template. The nodes
                # are already in memory here; this costs no extra file read.
                # Left None on a failed load below: 0 would read as a template
                # that legitimately has no nodes.
                if isinstance(response.workflow_definition, dict):
                    response.node_count = len(response.workflow_definition.get("nodes") or [])
                    response.edge_count = len(response.workflow_definition.get("edges") or [])
            except Exception as e:
                logger.error(f"Failed to load template definition: {e}")
                response.workflow_definition = None
        
        return response
    
    async def create_template(
        self,
        db: AsyncSession,
        user_id: str,
        create_data: WorkflowTemplateCreate
    ) -> WorkflowTemplateResponse:
        """Create a new workflow template.

        The definition is stored in the database row, never as a file: no install
        keeps the template directory on a volume, and hosted has no disk, so a file
        was lost whenever the container was recreated. definition_path stays a
        relative name for the template (personal/<user>/<name>.json).
        """
        import uuid as _uuid

        template_id = _uuid.uuid4()
        file_path = self._generate_file_path(user_id, create_data.name, is_personal=True)
        definition = self._new_definition(template_id, create_data, user_id)

        template = WorkflowTemplate(
            **create_data.model_dump(exclude={"definition_path", "definition"}),
            id=template_id,
            owner_id=user_id,
            definition_path=str(file_path.relative_to(self.base_template_dir)),
            definition=definition,
            # Column defaults, set here so the response never depends on a refresh.
            is_system=False,
            version=1,
            usage_count=0,
        )

        db.add(template)
        await db.commit()
        await db.refresh(template)

        return WorkflowTemplateResponse.model_validate(template)

    @staticmethod
    def _new_definition(template_id, create_data: WorkflowTemplateCreate, user_id: str) -> Dict[str, Any]:
        """A new template's stored definition, in the template file format.

        The supplied definition may be the file format ({"workflow": {...},
        "parameters": [...]}) or a bare workflow ({"nodes", "edges"}); none is an
        empty workflow.
        """
        supplied = copy.deepcopy(create_data.definition or {})
        metadata = supplied.pop("metadata", None) or {}
        if isinstance(supplied.get("workflow"), dict):
            body = supplied
        else:
            body = {"workflow": {"nodes": supplied.pop("nodes", []), "edges": supplied.pop("edges", [])}}
            if "parameters" in supplied:
                body["parameters"] = supplied["parameters"]
        for key in ("version", "id", "name", "description"):
            body.pop(key, None)
        return {
            "version": "1.0",
            "id": str(template_id),
            "name": create_data.name,
            "description": create_data.description,
            "metadata": {"created": datetime.utcnow().isoformat(), "author": user_id, **metadata},
            **body,
        }
    
    async def get_template_by_id(
        self,
        db: AsyncSession,
        template_id: UUID
    ) -> Optional[WorkflowTemplateDetail]:
        """Get a template by ID without user authorization checks (for internal use)."""
        query = select(WorkflowTemplate).where(WorkflowTemplate.id == template_id)
        result = await db.execute(query)
        template = result.scalar_one_or_none()
        
        if not template:
            return None
        
        # Create response
        response = WorkflowTemplateDetail.model_validate(template)
        
        # Load owner name if available
        if template.owner_id:
            owner_query = select(User).where(User.id == template.owner_id)
            owner_result = await db.execute(owner_query)
            owner = owner_result.scalar_one_or_none()
            if owner:
                response.owner_name = owner.email
        
        # Load definition if available
        try:
            if template.definition is not None or template.definition_path:
                definition = await self._read_definition(db, template)
                response.workflow_definition = definition
                response.parameters = definition.get("parameters", [])
        except Exception as e:
            logger.error(f"Failed to load template definition: {e}")
            response.workflow_definition = None
        
        return response
    
    async def update_template(
        self,
        db: AsyncSession,
        template_id: UUID,
        user_id: str,
        update_data: WorkflowTemplateUpdate
    ) -> WorkflowTemplateResponse:
        """Update a workflow template."""
        # Get template
        query = select(WorkflowTemplate).where(WorkflowTemplate.id == template_id)
        result = await db.execute(query)
        template = result.scalar_one_or_none()
        
        if not template:
            raise NotFoundError(f"Template {template_id} not found")
        
        # Check permissions
        if not await self._can_edit_template(db, template, user_id):
            raise ForbiddenError("You don't have permission to edit this template")
        
        # Update fields
        update_dict = update_data.model_dump(exclude_unset=True)
        for field, value in update_dict.items():
            setattr(template, field, value)
        
        template.updated_at = datetime.utcnow()
        
        await db.commit()
        await db.refresh(template)
        
        return WorkflowTemplateResponse.model_validate(template)
    
    async def instantiate_template(
        self,
        db: AsyncSession,
        template_id: UUID,
        user_id: str,
        request: InstantiateTemplateRequest
    ) -> Dict[str, Any]:
        """Create a workflow instance from a template."""
        # Get template
        template = await self.get_template(db, template_id, user_id, load_definition=True)
        
        if not template.workflow_definition:
            raise ValidationError("Template has no workflow definition")
        
        # Apply parameters to workflow
        workflow_config = self._apply_parameters(
            template.workflow_definition,
            request.parameters
        )
        
        # A phi template (or a protected template id) is an administrator's to
        # instantiate; the system actor acts for one.
        from services.workflow_identity import actor_is_admin, check_workflow_name, protected_identity
        is_admin = await actor_is_admin(db, user_id)
        if protected_identity(workflow_config) and not is_admin:
            raise ForbiddenError("Only an administrator can create a workflow from this template")
        # So is a reserved name (ReservedWorkflowName, a 422).
        check_workflow_name(request.name, is_admin)
        if protected_identity(workflow_config):
            from services.workflow_identity import grant_identity
            workflow_config = grant_identity(workflow_config, user_id)

        # Check if we should use the unified enhancement pipeline
        use_unified_pipeline = hasattr(request, 'enhancements')
        
        if use_unified_pipeline:
            # Use the new unified enhancement pipeline
            try:
                from aictrlnet_business.services.unified_enhancement_pipeline import unified_enhancement_pipeline
                
                # Prepare enhancement config with both main options and sub-options
                user_options = {}
                if hasattr(request, 'enhancements') and request.enhancements:
                    user_options.update(request.enhancements)
                if hasattr(request, 'enhancement_sub_options') and request.enhancement_sub_options:
                    user_options['sub_options'] = request.enhancement_sub_options
                
                enhancement_config = {
                    'source': 'template',
                    'automatic': False,
                    'user_options': user_options,
                    'context': {
                        'template_id': str(template_id),
                        'template_name': template.name,
                        'template_category': template.category,
                        'user_id': user_id
                    }
                }
                
                # Enhance the workflow
                workflow_config = await unified_enhancement_pipeline.enhance(
                    {'definition': workflow_config, 'name': request.name},
                    enhancement_config,
                    db
                )
                
                # Extract the definition back out
                if 'definition' in workflow_config:
                    enhanced_definition = workflow_config['definition']
                    enhanced_metadata = workflow_config.get('metadata', {})
                else:
                    enhanced_definition = workflow_config
                    enhanced_metadata = {}
                    
                workflow_config = enhanced_definition
                
            except ImportError:
                # Pipeline not available (Community edition), proceed without enhancement
                logger.info("Unified enhancement pipeline not available, using basic instantiation")
                enhanced_metadata = {}
        
        else:
            # No enhancement requested
            enhanced_metadata = {}
        
        # First, we need to create a WorkflowDefinition
        from models.community_complete import WorkflowDefinition, WorkflowStatus
        from core.tenant_context import writer_tenant
        from datetime import datetime
        
        # Merge template metadata with enhancement metadata. The template is a
        # response model with no metadata attribute: what the template file
        # declares is in its definition.
        full_metadata = {
            **promoted_template_metadata(template.workflow_definition),
            **enhanced_metadata
        }
        
        # Create workflow definition with enhanced metadata
        tenant_id = writer_tenant(db)
        from core.enforcement_dependency import enforce_workflow_creation
        await enforce_workflow_creation(db, tenant_id)
        workflow_def = WorkflowDefinition(
            name=request.name,
            description=request.description or template.description,
            definition=workflow_config,
            active=True,
            tags=template.tags,
            workflow_metadata=full_metadata if full_metadata else None,
            tenant_id=tenant_id,
            run_as_user_id=owner_for(user_id),
        )
        db.add(workflow_def)
        await db.flush()  # Get the ID without committing
        
        # Create workflow instance
        workflow = WorkflowInstance(
            definition_id=workflow_def.id,
            name=request.name,
            status=WorkflowStatus.PENDING,
            input_data=request.parameters,
            tenant_id=tenant_id
        )
        
        db.add(workflow)
        await db.flush()  # Get the ID without committing
        
        # Record usage
        usage = WorkflowTemplateUsage(
            template_id=template_id,
            user_id=user_id,
            workflow_id=workflow.id,
            customization_level=CustomizationLevel.NONE
        )
        db.add(usage)
        
        # Update usage count
        update_query = select(WorkflowTemplate).where(WorkflowTemplate.id == template_id)
        update_result = await db.execute(update_query)
        template_record = update_result.scalar_one()
        template_record.usage_count += 1
        
        # The answer is built before the commit, from what the flush assigned: once the
        # workflow is saved, failing to read it back must not report a failure that a retry
        # turns into a second workflow.
        result = {
            "workflow_id": workflow.id,  # Return the instance ID for tracking
            "workflow_definition_id": workflow_def.id,  # Also include definition ID
            "workflow_name": workflow.name,
            "template_id": str(template_id),
            "template_name": template.name,
            "created_at": None,
        }
        await db.commit()
        try:
            await db.refresh(workflow)
            result["created_at"] = (workflow.created_at.isoformat() if hasattr(workflow.created_at, 'isoformat')
                                    else str(workflow.created_at))
        except Exception as exc:
            logger.error(f"Workflow {result['workflow_id']} was created from template {template_id}, "
                         f"but reading it back failed: {exc}")
            result["warning"] = f"The workflow was created; reading it back failed: {exc}"

        # Note: WorkflowMetadataConnector is in Business edition
        # Template instantiation runs in Community edition
        # Service connection will happen when accessed through Business edition API

        return result
    
    async def fork_template(
        self,
        db: AsyncSession,
        template_id: UUID,
        user_id: str,
        request: ForkTemplateRequest
    ) -> WorkflowTemplateResponse:
        """Fork a template for customization."""
        # Get original template
        original = await self.get_template(db, template_id, user_id, load_definition=True)
        
        # Create new template
        create_data = WorkflowTemplateCreate(
            name=request.new_name,
            description=request.description or f"Forked from {original.name}",
            category=original.category,
            tags=original.tags + ["forked"],
            edition=original.edition,
            is_public=request.make_public,
            parent_template_id=template_id,
            complexity=original.complexity,
            estimated_duration=original.estimated_duration,
            required_adapters=original.required_adapters,
            required_capabilities=original.required_capabilities,
            definition=self._fork_definition(original, template_id),
        )

        return await self.create_template(db, user_id, create_data)

    @staticmethod
    def _fork_definition(original: WorkflowTemplateDetail, template_id) -> Dict[str, Any]:
        """The definition a fork starts with: a copy of the original's."""
        return {
            "metadata": {"forked_from": str(template_id)},
            "parameters": copy.deepcopy(original.parameters or []),
            "workflow": copy.deepcopy(original.workflow_definition or {"nodes": [], "edges": []}),
        }
    
    async def add_review(
        self,
        db: AsyncSession,
        template_id: UUID,
        user_id: str,
        review_data: TemplateReviewCreate
    ) -> None:
        """Add a review to a template."""
        # Check if template exists and user has access
        template = await self.get_template(db, template_id, user_id)
        
        # Check if user already reviewed
        existing_query = select(WorkflowTemplateReview).where(
            and_(
                WorkflowTemplateReview.template_id == template_id,
                WorkflowTemplateReview.user_id == user_id
            )
        )
        existing_result = await db.execute(existing_query)
        existing = existing_result.scalar_one_or_none()
        
        if existing:
            # Update existing review
            existing.rating = review_data.rating
            existing.review = review_data.review
        else:
            # Create new review
            review = WorkflowTemplateReview(
                template_id=template_id,
                user_id=user_id,
                **review_data.model_dump()
            )
            db.add(review)
        
        # Update template rating
        await self._update_template_rating(db, template_id)
        
        await db.commit()
    
    # Helper methods
    
    async def _can_access_template(
        self,
        db: AsyncSession,
        template: WorkflowTemplate,
        user_id: str
    ) -> bool:
        """Check if user can access a template."""
        # Public or system templates
        if template.is_public or template.is_system:
            return True
        
        # Owner
        if template.owner_id == user_id:
            return True
        
        # Check explicit permissions
        perm_query = select(WorkflowTemplatePermission).where(
            and_(
                WorkflowTemplatePermission.template_id == template.id,
                WorkflowTemplatePermission.user_id == user_id,
                WorkflowTemplatePermission.permission.in_([
                    TemplatePermission.VIEW,
                    TemplatePermission.USE,
                    TemplatePermission.EDIT,
                    TemplatePermission.DELETE
                ])
            )
        )
        perm_result = await db.execute(perm_query)
        return perm_result.scalar_one_or_none() is not None
    
    async def _can_edit_template(
        self,
        db: AsyncSession,
        template: WorkflowTemplate,
        user_id: str
    ) -> bool:
        """Check if user can edit a template."""
        # System templates cannot be edited
        if template.is_system:
            return False
        
        # Owner can edit
        if template.owner_id == user_id:
            return True
        
        # Check explicit edit permission
        perm_query = select(WorkflowTemplatePermission).where(
            and_(
                WorkflowTemplatePermission.template_id == template.id,
                WorkflowTemplatePermission.user_id == user_id,
                WorkflowTemplatePermission.permission == TemplatePermission.EDIT
            )
        )
        perm_result = await db.execute(perm_query)
        return perm_result.scalar_one_or_none() is not None
    
    async def _can_delete_template(
        self,
        db: AsyncSession,
        template: WorkflowTemplate,
        user_id: str
    ) -> bool:
        """Check if user can delete a template."""
        # System templates cannot be deleted
        if template.is_system:
            return False
        
        # Only owner can delete
        return template.owner_id == user_id
    
    # NOTE: _load_template_definition is defined at line ~138 with path resolution logic
    # DO NOT add another definition here - it would shadow the correct implementation
    
    def _generate_file_path(
        self,
        user_id: str,
        template_name: str,
        is_personal: bool = True
    ) -> Path:
        """Generate a file path for a template."""
        # Sanitize name for filesystem
        safe_name = "".join(c for c in template_name if c.isalnum() or c in (' ', '-', '_'))
        safe_name = safe_name.replace(' ', '-').lower()
        
        if is_personal:
            return self.personal_dir / user_id / f"{safe_name}.json"
        else:
            # Organization templates would go here
            return self.org_dir / f"{safe_name}.json"
    
    def _apply_parameters(
        self,
        workflow_definition: Dict[str, Any],
        parameters: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Apply instantiate-time parameters to a workflow definition.

        Substitutes ``{{params.<name>}}`` placeholders throughout the definition's
        string values (prompts, configs) with the user-supplied value, falling back
        to each parameter's declared ``default``. The ``params.`` prefix keeps these
        distinct from the runtime ``{{field}}`` / ``{{dotted.path}}`` templates the
        execution engine resolves later, so we never disturb those.
        """
        # Fix position format if needed (convert arrays to objects)
        workflow_def = self._fix_workflow_positions(workflow_definition)

        # Effective values = declared defaults overlaid with the provided values.
        # Templates declare parameters two ways: a list of {name|id, default}
        # or a dict keyed by name ({"boardSize": {"default": ...}}). Iterating
        # the dict form as a list crashed instantiation of every such template.
        declared = workflow_def.get("parameters") or []
        if isinstance(declared, dict):
            declared = [
                dict(spec, name=key) if isinstance(spec, dict) else {"name": key}
                for key, spec in declared.items()
            ]
        effective: Dict[str, Any] = {}
        for param in declared:
            if not isinstance(param, dict):
                continue
            key = param.get("name") or param.get("id")
            if key and param.get("default") is not None:
                effective[key] = param["default"]
        for key, value in (parameters or {}).items():
            if value is not None:
                effective[key] = value

        if not effective:
            return workflow_def

        def _subst(text: str) -> str:
            for name, value in effective.items():
                placeholder = "{{params.%s}}" % name
                if placeholder in text:
                    text = text.replace(placeholder, str(value))
            return text

        def _walk(obj: Any) -> Any:
            if isinstance(obj, dict):
                return {k: _walk(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_walk(v) for v in obj]
            if isinstance(obj, str):
                return _subst(obj)
            return obj

        return _walk(workflow_def)
    
    def _fix_workflow_positions(self, workflow_def: Dict[str, Any]) -> Dict[str, Any]:
        """Convert position arrays [x, y] to objects {x: x, y: y} for compatibility."""
        import copy
        fixed_def = copy.deepcopy(workflow_def)
        
        # Fix nodes positions
        if 'nodes' in fixed_def and isinstance(fixed_def['nodes'], list):
            for node in fixed_def['nodes']:
                if 'position' in node:
                    pos = node['position']
                    # Convert array to object if needed
                    if isinstance(pos, list) and len(pos) >= 2:
                        node['position'] = {'x': float(pos[0]), 'y': float(pos[1])}
                    elif isinstance(pos, dict):
                        # Ensure x and y are floats
                        if 'x' in pos:
                            pos['x'] = float(pos['x'])
                        if 'y' in pos:
                            pos['y'] = float(pos['y'])
        
        return fixed_def
    
    async def _update_template_rating(
        self,
        db: AsyncSession,
        template_id: UUID
    ) -> None:
        """Update the average rating for a template."""
        # Calculate average rating
        rating_query = select(func.avg(WorkflowTemplateReview.rating)).where(
            WorkflowTemplateReview.template_id == template_id
        )
        rating_result = await db.execute(rating_query)
        avg_rating = rating_result.scalar()
        
        if avg_rating is not None:
            # Update template
            template_query = select(WorkflowTemplate).where(WorkflowTemplate.id == template_id)
            template_result = await db.execute(template_query)
            template = template_result.scalar_one()
            template.rating = round(avg_rating, 2)
    
    async def get_template_usage_count(
        self,
        db: AsyncSession,
        template_id: UUID
    ) -> int:
        """Get the number of workflows the caller's tenant made from this template."""
        query = select(func.count()).where(
            WorkflowTemplateUsage.template_id == template_id,
            WorkflowTemplateUsage.in_session_tenant(db),
        )
        result = await db.execute(query)
        return result.scalar() or 0
    
    async def delete_template(
        self,
        db: AsyncSession,
        template_id: UUID,
        user_id: str,
        soft_delete: bool = True
    ) -> None:
        """Delete a template (soft or hard delete)."""
        # Get template
        template = await self.get_template(db, template_id, user_id)
        
        # Check permissions
        if not self._can_delete(template, user_id):
            raise ForbiddenError("You don't have permission to delete this template")
        
        if soft_delete:
            # Mark as deleted
            template.is_deleted = True
            template.deleted_at = datetime.utcnow()
        else:
            # Hard delete
            await db.delete(template)
        
        await db.commit()
    
    
    async def get_templates_by_ids(
        self,
        db: AsyncSession,
        template_ids: List[str],
        user_id: str
    ) -> List[WorkflowTemplate]:
        """Get multiple templates by their IDs."""
        if not template_ids:
            return []
        
        # Convert string IDs to UUIDs
        uuid_ids = [UUID(tid) for tid in template_ids]
        
        query = select(WorkflowTemplate).where(
            WorkflowTemplate.id.in_(uuid_ids)
        )
        
        result = await db.execute(query)
        templates = result.scalars().all()
        
        # Filter by access permissions
        accessible_templates = []
        for template in templates:
            if await self._can_view(db, template, user_id):
                accessible_templates.append(template)
        
        return accessible_templates
    
    async def import_template(
        self,
        source_url: str,
        format: str,
        user_id: str
    ) -> Dict[str, Any]:
        """Import a template from external source."""
        # This is a simplified implementation
        # In production, you'd need to:
        # 1. Fetch content from URL
        # 2. Parse based on format (JSON, YAML, BPMN)
        # 3. Convert to internal format
        # 4. Validate structure
        
        import httpx
        import yaml
        from core.ssrf import pin_outbound_client, validate_outbound_url

        # SSRF guard: template_url is user-supplied — block internal/metadata, pinned, no redirect.
        validate_outbound_url(source_url)
        async with pin_outbound_client(httpx.AsyncClient(follow_redirects=False)) as client:
            try:
                response = await client.get(source_url)
                response.raise_for_status()
                content = response.text
            except Exception as e:
                ref = log_failure(logger, "fetch template", e, logging.WARNING)
                raise ValidationError(f"Failed to fetch template (ref {ref})") from None
        
        # Parse based on format
        try:
            if format == "json":
                data = json.loads(content)
            elif format == "yaml":
                data = yaml.safe_load(content)
            elif format == "bpmn":
                data = self._parse_bpmn(content)
            else:
                raise ValidationError(f"Unsupported format: {format}")
        except ValidationError:
            raise
        except Exception as e:
            ref = log_failure(logger, "parse template", e, logging.WARNING)
            raise ValidationError(f"Failed to parse template (ref {ref})") from None
        
        # Convert to internal format
        template_data = {
            "name": data.get("name", "Imported Template"),
            "description": data.get("description", ""),
            "category": data.get("category", "imported"),
            "tags": data.get("tags", ["imported"]),
            "edition": "business",
            "is_public": False,
            "complexity": data.get("complexity", "moderate"),
            "estimated_duration": data.get("estimatedDuration", "varies"),
            "required_adapters": data.get("requiredAdapters", []),
            "required_capabilities": data.get("requiredCapabilities", []),
            "definition_path": f"imported/{user_id}/{data.get('name', 'template').lower().replace(' ', '-')}.json",
            "definition": self._imported_definition(data),
        }
        
        return template_data
    
    @staticmethod
    def _imported_definition(data: Dict[str, Any]) -> Dict[str, Any]:
        """An imported template's definition: its workflow and parameters, as parsed."""
        workflow = data.get("workflow") if isinstance(data.get("workflow"), dict) else data.get("definition")
        if not isinstance(workflow, dict):
            workflow = {"nodes": data.get("nodes", []), "edges": data.get("edges", [])}
        workflow = dict(workflow)
        if "edges" not in workflow and isinstance(workflow.get("connections"), list):
            workflow["edges"] = workflow.pop("connections")
        definition = {"workflow": workflow}
        if isinstance(data.get("parameters"), (list, dict)):
            definition["parameters"] = data["parameters"]
        return definition

    async def export_template(
        self,
        export_data: Dict[str, Any],
        format: str
    ) -> str:
        """Export a template to specified format."""
        if format == "json":
            return json.dumps(export_data, indent=2)
        elif format == "yaml":
            import yaml
            return yaml.dump(export_data, default_flow_style=False)
        elif format == "pdf":
            return self._export_pdf(export_data)
        elif format == "bpmn":
            return self._export_bpmn(export_data)
        else:
            raise ValidationError(f"Unsupported export format: {format}")
    
    def _parse_bpmn(self, xml_content: str) -> Dict[str, Any]:
        """Parse BPMN 2.0 XML into internal workflow template format."""
        # defusedxml hardens against billion-laughs / external-entity attacks on
        # user-uploaded BPMN. Falls back to stdlib only if defusedxml is absent.
        try:
            import defusedxml.ElementTree as ET
        except ImportError:  # pragma: no cover
            import xml.etree.ElementTree as ET

        BPMN_NS = {
            "bpmn": "http://www.omg.org/spec/BPMN/20100524/MODEL",
            "bpmndi": "http://www.omg.org/spec/BPMN/20100524/DI",
        }

        root = ET.fromstring(xml_content)
        process = root.find("bpmn:process", BPMN_NS)
        if process is None:
            # Try without namespace
            process = root.find("process")
        if process is None:
            raise ValidationError("No <process> element found in BPMN XML")

        name = process.get("name") or process.get("id") or "Imported BPMN Workflow"

        nodes = []
        connections = []

        def _find(parent, tag):
            """Find elements with or without BPMN namespace."""
            result = parent.findall(f"bpmn:{tag}", BPMN_NS)
            if not result:
                result = parent.findall(tag)
            return result

        # Map BPMN elements to workflow nodes
        task_tags = ["task", "serviceTask", "userTask", "scriptTask"]
        for tag in task_tags:
            for task in _find(process, tag):
                nodes.append({
                    "id": task.get("id"),
                    "name": task.get("name") or task.get("id"),
                    "type": task.tag.split("}")[-1] if "}" in task.tag else task.tag,
                })

        for tag in ["exclusiveGateway", "parallelGateway"]:
            for gw in _find(process, tag):
                nodes.append({
                    "id": gw.get("id"),
                    "name": gw.get("name") or gw.get("id"),
                    "type": gw.tag.split("}")[-1] if "}" in gw.tag else gw.tag,
                })

        for start in _find(process, "startEvent"):
            nodes.append({"id": start.get("id"), "name": "Start", "type": "startEvent"})
        for end in _find(process, "endEvent"):
            nodes.append({"id": end.get("id"), "name": "End", "type": "endEvent"})

        for flow in _find(process, "sequenceFlow"):
            connections.append({
                "id": flow.get("id"),
                "source": flow.get("sourceRef"),
                "target": flow.get("targetRef"),
                "name": flow.get("name"),
            })

        return {
            "name": name,
            "description": f"Imported from BPMN: {name}",
            "category": "imported",
            "tags": ["imported", "bpmn"],
            "definition": {"nodes": nodes, "connections": connections},
        }

    def _export_bpmn(self, export_data: Dict[str, Any]) -> str:
        """Export workflow template to BPMN 2.0 XML."""
        # defusedxml hardens against billion-laughs / external-entity attacks on
        # user-uploaded BPMN. Falls back to stdlib only if defusedxml is absent.
        try:
            import defusedxml.ElementTree as ET
        except ImportError:  # pragma: no cover
            import xml.etree.ElementTree as ET

        BPMN_NS = "http://www.omg.org/spec/BPMN/20100524/MODEL"
        ET.register_namespace("bpmn", BPMN_NS)

        definitions = ET.Element(f"{{{BPMN_NS}}}definitions", {
            "id": "Definitions_1",
            "targetNamespace": "http://aictrlnet.com/bpmn",
        })

        process_id = export_data.get("name", "Process_1").replace(" ", "_")
        process = ET.SubElement(definitions, f"{{{BPMN_NS}}}process", {
            "id": process_id,
            "name": export_data.get("name", "Workflow"),
            "isExecutable": "true",
        })

        definition = export_data.get("definition", {})
        nodes = definition.get("nodes", [])
        connections = definition.get("connections", [])

        type_map = {
            "startEvent": "startEvent",
            "endEvent": "endEvent",
            "exclusiveGateway": "exclusiveGateway",
            "parallelGateway": "parallelGateway",
        }

        for node in nodes:
            node_type = node.get("type", "task")
            bpmn_tag = type_map.get(node_type, "task")
            ET.SubElement(process, f"{{{BPMN_NS}}}{bpmn_tag}", {
                "id": node.get("id", f"Node_{nodes.index(node)}"),
                "name": node.get("name", ""),
            })

        for conn in connections:
            ET.SubElement(process, f"{{{BPMN_NS}}}sequenceFlow", {
                "id": conn.get("id", f"Flow_{connections.index(conn)}"),
                "sourceRef": conn.get("source", ""),
                "targetRef": conn.get("target", ""),
            })

        return ET.tostring(definitions, encoding="unicode", xml_declaration=True)

    def _export_pdf(self, export_data: Dict[str, Any]) -> str:
        """Export workflow template as a simple text-based PDF.

        Uses a minimal PDF generator so we don't require heavy external
        dependencies (reportlab, weasyprint, etc.).
        """
        name = export_data.get("name", "Workflow Template")
        description = export_data.get("description", "")
        category = export_data.get("category", "")
        tags = ", ".join(export_data.get("tags", []))
        definition = json.dumps(export_data.get("definition", {}), indent=2)

        # Build text content
        lines = [
            f"Workflow Template: {name}",
            f"Category: {category}",
            f"Tags: {tags}",
            "",
            "Description:",
            description,
            "",
            "Definition:",
            definition,
        ]
        text_content = "\n".join(lines)

        # Minimal PDF 1.4 — render each line separately
        import base64 as _b64

        def _escape(s):
            return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

        # Build page stream: position each line with Td
        stream_parts = ["BT", "/F1 10 Tf", "50 750 Td"]
        for line in lines:
            # Truncate very long lines to fit page width (~80 chars in Courier 10pt)
            for chunk in [line[i:i+80] for i in range(0, max(len(line), 1), 80)] if line else [""]:
                stream_parts.append(f"({_escape(chunk)}) Tj")
                stream_parts.append("0 -14 Td")  # Move down 14 points
        stream_parts.append("ET")
        page_stream = " ".join(stream_parts)
        stream_bytes = page_stream.encode("latin-1", errors="replace")
        stream_len = len(stream_bytes)

        # Build PDF objects with tracked byte offsets
        pdf_parts = ["%PDF-1.4\n"]
        offsets = []

        def _add_obj(content):
            offsets.append(sum(len(p.encode("latin-1")) for p in pdf_parts))
            pdf_parts.append(content + "\n")

        _add_obj("1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj")
        _add_obj("2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj")
        _add_obj("3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>endobj")
        _add_obj(f"4 0 obj<</Length {stream_len}>>stream\n{stream_bytes.decode('latin-1')}\nendstream endobj")
        _add_obj("5 0 obj<</Type/Font/Subtype/Type1/BaseFont/Courier>>endobj")

        xref_offset = sum(len(p.encode("latin-1")) for p in pdf_parts)

        xref_lines = [f"xref\n0 {len(offsets) + 1}\n"]
        xref_lines.append("0000000000 65535 f \n")
        for off in offsets:
            xref_lines.append(f"{off:010d} 00000 n \n")

        pdf_parts.extend(xref_lines)
        pdf_parts.append(f"trailer<</Size {len(offsets) + 1}/Root 1 0 R>>\n")
        pdf_parts.append(f"startxref\n{xref_offset}\n%%EOF")

        pdf_text = "".join(pdf_parts)
        return _b64.b64encode(pdf_text.encode("latin-1")).decode("ascii")

    def get_content_type(self, format: str) -> str:
        """Get the content type for a format."""
        content_types = {
            "json": "application/json",
            "yaml": "application/x-yaml",
            "pdf": "application/pdf",
            "bpmn": "application/xml"
        }
        return content_types.get(format, "application/octet-stream")
    
    def _validate_template_schema(self, template_data: Dict[str, Any], file_path: Path) -> List[str]:
        """Validate template data against schema requirements."""
        errors = []
        
        # Required fields
        required_fields = ['name', 'description', 'category', 'edition', 'version']
        for field in required_fields:
            if field not in template_data or not template_data[field]:
                errors.append(f"Missing required field: '{field}'")
        
        # Validate edition
        valid_editions = ['community', 'business', 'enterprise']
        if 'edition' in template_data and template_data['edition'] not in valid_editions:
            errors.append(f"Invalid edition '{template_data['edition']}'. Must be one of: {valid_editions}")
        
        # Validate complexity if present
        if 'complexity' in template_data:
            valid_complexities = ['simple', 'moderate', 'complex', 'expert', 'advanced']
            if template_data['complexity'] not in valid_complexities:
                errors.append(f"Invalid complexity '{template_data['complexity']}'. Must be one of: {valid_complexities}")
        
        # Validate steps structure if present
        if 'steps' in template_data:
            if not isinstance(template_data['steps'], list):
                errors.append("Field 'steps' must be a list")
            else:
                for i, step in enumerate(template_data['steps']):
                    if not isinstance(step, dict):
                        errors.append(f"Step {i} must be a dictionary")
                    elif 'name' not in step:
                        errors.append(f"Step {i} missing required field 'name'")
        
        # Validate tags if present
        if 'tags' in template_data and not isinstance(template_data['tags'], list):
            errors.append("Field 'tags' must be a list")
        
        return errors
    
    async def initialize_system_templates(self, db: AsyncSession) -> int:
        """Initialize system templates by scanning ONLY Community template directories.
        
        This method ONLY loads templates from Community-specific directories to prevent
        cross-contamination when called by Business/Enterprise services through inheritance.
        
        Returns the number of templates initialized.
        """
        count = 0
        errors = []
        skipped = 0
        relabelled = 0

        # self.system_dir is Community's own tree (community_template_root), so every
        # category in it is Community's.
        scanned = await asyncio.to_thread(_list_category_json_files, self.system_dir)
        for category_dir, template_files in scanned:
            logger.info(f"Processing Community category: {category_dir.name}")
            for template_file in template_files:
                try:
                    # Load template definition
                    template_data = await asyncio.to_thread(_read_json, template_file)

                    # Validate template schema
                    schema_errors = self._validate_template_schema(template_data, template_file)
                    if schema_errors:
                        error_msg = f"Schema validation failed for {template_file}: {'; '.join(schema_errors)}"
                        logger.error(error_msg)
                        errors.append(error_msg)
                        continue
                        
                    # Check if template already exists
                    existing = await db.execute(
                        select(WorkflowTemplate).where(
                            and_(
                                WorkflowTemplate.name == template_data.get('name'),
                                WorkflowTemplate.is_system == True
                            )
                        )
                    )
                    definition_path = str(template_file.relative_to(self.base_template_dir.parent))
                    row = existing.scalar_one_or_none()
                    if row:
                        if reconcile_system_template_edition(row, definition_path, 'community'):
                            relabelled += 1
                        skipped += 1
                        continue

                    # Force edition to 'community' for all templates loaded by this method
                    template = WorkflowTemplate(
                        name=template_data.get('name'),
                        description=template_data.get('description', ''),
                        category=template_data.get('category', category_dir.name),
                        tags=template_data.get('tags', []),
                        edition='community',  # Force Community edition
                        is_public=True,
                        is_system=True,
                        version=int(template_data.get('version', '1.0.0').split('.')[0]),
                        definition_path=definition_path,
                        complexity=template_data.get('complexity', 'moderate'),
                        estimated_duration=template_data.get('estimatedDuration'),
                        required_adapters=template_data.get('requiredAdapters', []),
                        required_capabilities=template_data.get('requiredCapabilities', []),
                        usage_count=0
                    )
                    
                    try:
                        async with db.begin_nested():
                            db.add(template)
                            await db.flush()
                        count += 1
                        logger.info(f"Initialized Community template: {template.name}")
                    except IntegrityError:
                        logger.debug(f"Template already exists (constraint): {template_data.get('name')}")

                except json.JSONDecodeError as e:
                    error_msg = f"JSON syntax error in {template_file}: Line {e.lineno}, Col {e.colno}: {e.msg}"
                    logger.error(error_msg)
                    errors.append(error_msg)
                except Exception as e:
                    error_msg = f"Error loading template {template_file}: {type(e).__name__}: {str(e)}"
                    logger.error(error_msg)
                    errors.append(error_msg)
        
        await db.commit()
        
        # Summary logging
        logger.info("Community template initialization complete:")
        logger.info(f"  - Loaded: {count} templates")
        logger.info(f"  - Skipped (already exist): {skipped} templates")
        logger.info(f"  - Edition label corrected: {relabelled} templates")
        if errors:
            logger.warning(f"  - Errors: {len(errors)} templates failed to load")
            for error in errors[:5]:  # Show first 5 errors
                logger.warning(f"    • {error}")
            if len(errors) > 5:
                logger.warning(f"    ... and {len(errors) - 5} more errors")
        
        return count
    
    async def get_templates_by_category(self, category: str) -> List[Dict[str, Any]]:
        """Get templates by category for legacy compatibility."""
        from schemas.workflow_templates import TemplateListRequest
        
        # Create a request to list templates by category
        request = TemplateListRequest(
            category=category,
            include_system=True,
            include_public=True,
            include_private=False,
            limit=100
        )
        
        # Use existing list_templates method but need a db session
        # For compatibility, we'll create a simple sync wrapper
        import asyncio
        from core.database import get_session_maker

        async def _get_templates():
            async with get_session_maker()() as db:
                templates, _ = await self.list_templates(db, "system", request)
                return [template.model_dump() for template in templates]
        
        # Run async method
        if asyncio.get_event_loop().is_running():
            # We're already in an async context
            raise RuntimeError("get_templates_by_category should be called from async context. Use async version.")
        else:
            return asyncio.run(_get_templates())
    
    async def get_templates_by_category_async(self, db: AsyncSession, category: str) -> List[Dict[str, Any]]:
        """Get templates by category (async version)."""
        from schemas.workflow_templates import TemplateListRequest
        
        request = TemplateListRequest(
            category=category,
            include_system=True,
            include_public=True,
            include_private=False,
            limit=100
        )
        
        templates, _ = await self.list_templates(db, "system", request)
        return [template.model_dump() for template in templates]
    
    async def generate_workflow_for_template(self, template: Dict[str, Any]) -> Dict[str, Any]:
        """Generate workflow configuration from template for legacy compatibility."""
        import traceback
        template_keys = template.keys() if isinstance(template, dict) else type(template)
        logger.info(f"[TEMPLATE_DEBUG] generate_workflow_for_template called with template keys: {template_keys}")
        # Log stack trace to find caller when called with nodes/edges only
        if isinstance(template, dict) and 'nodes' in template and 'edges' in template and 'id' not in template:
            stack = ''.join(traceback.format_stack()[-6:-1])
            logger.warning(f"[TEMPLATE_DEBUG] Called with workflow (nodes/edges) instead of template! Stack:\n{stack}")

        # If template is already a dict, extract workflow definition from it
        if isinstance(template, dict):
            template_id = template.get('id')
            logger.info(f"[TEMPLATE_DEBUG] template_id={template_id}, is truthy={bool(template_id)}")
            if template_id:
                try:
                    import uuid
                    from core.database import get_session_maker

                    template_uuid = uuid.UUID(template_id) if isinstance(template_id, str) else template_id
                    logger.info(f"[TEMPLATE_DEBUG] Looking up template UUID: {template_uuid}")
                    async with get_session_maker()() as db:
                        template_detail = await self.get_template(db, template_uuid, "system", load_definition=True)
                        logger.info(f"[TEMPLATE_DEBUG] template_detail found: {template_detail is not None}, workflow_definition: {template_detail.workflow_definition is not None if template_detail else 'N/A'}")
                        if template_detail and template_detail.workflow_definition:
                            logger.info(f"[TEMPLATE_DEBUG] Returning workflow with {len(template_detail.workflow_definition.get('nodes', []))} nodes")
                            return template_detail.workflow_definition
                        else:
                            logger.warning(f"[TEMPLATE_DEBUG] No workflow_definition found for template {template_id}")
                except Exception as e:
                    logger.error(f"Failed to load template {template_id} from DB: {type(e).__name__}: {e}")
                    import traceback
                    logger.error(f"Traceback: {traceback.format_exc()}")
            
            # Fallback: if template has workflow_definition or workflow directly
            # Templates can use either key - check both for compatibility
            if 'workflow_definition' in template:
                return template['workflow_definition']
            if 'workflow' in template:
                return template['workflow']

            # Generate basic workflow structure from template metadata
            return self._generate_basic_workflow_from_template(template)
        
        # If template is a Pydantic model, get its workflow definition
        # Check both workflow_definition and workflow attributes for compatibility
        if hasattr(template, 'workflow_definition') and template.workflow_definition:
            return template.workflow_definition
        if hasattr(template, 'workflow') and template.workflow:
            return template.workflow

        # Generate basic workflow from template data
        template_dict = template.model_dump() if hasattr(template, 'model_dump') else dict(template)

        # Before falling back to basic, check if the dict conversion has workflow
        if 'workflow' in template_dict:
            return template_dict['workflow']
        if 'workflow_definition' in template_dict:
            return template_dict['workflow_definition']

        return self._generate_basic_workflow_from_template(template_dict)
    
    def _generate_basic_workflow_from_template(self, template: Dict[str, Any]) -> Dict[str, Any]:
        """Generate a basic workflow structure from template metadata."""
        category = template.get('category', 'general')
        name = template.get('name', 'Workflow')
        
        # Create basic workflow structure based on category
        nodes = [
            {
                "id": "start",
                "type": "start", 
                "name": "Start",
                "position": {"x": 100, "y": 100}
            }
        ]
        
        edges = []
        x_pos = 300
        prev_node = "start"
        
        # Add category-specific nodes
        if category == "ai":
            node_id = "ai_process"
            nodes.append({
                "id": node_id,
                "type": "aiProcess",
                "name": "AI Processing",
                "position": {"x": x_pos, "y": 100},  
                "data": {"capability": "ai_processing", "description": f"AI processing for {name}"}
            })
            edges.append({"from": prev_node, "to": node_id})
            prev_node = node_id
            x_pos += 200
            
        elif category == "business":
            node_id = "approval"
            nodes.append({
                "id": node_id,
                "type": "approval",
                "name": "Approval",
                "position": {"x": x_pos, "y": 100},
                "data": {"capability": "approval_workflow", "description": f"Approval step for {name}"}
            })
            edges.append({"from": prev_node, "to": node_id})
            prev_node = node_id
            x_pos += 200
            
        elif category == "communication":
            node_id = "notify"
            nodes.append({
                "id": node_id,
                "type": "adapter",
                "name": "Send Notification", 
                "position": {"x": x_pos, "y": 100},
                "data": {"capability": "notification", "description": f"Notification for {name}"}
            })
            edges.append({"from": prev_node, "to": node_id})
            prev_node = node_id
            x_pos += 200
            
        else:
            # Default process node
            node_id = "process"
            nodes.append({
                "id": node_id,
                "type": "process",
                "name": "Process",
                "position": {"x": x_pos, "y": 100},
                "data": {"description": f"Process step for {name}"}
            })
            edges.append({"from": prev_node, "to": node_id})
            prev_node = node_id
            x_pos += 200
        
        # Add end node
        nodes.append({
            "id": "end",
            "type": "end",
            "name": "End", 
            "position": {"x": x_pos, "y": 100}
        })
        edges.append({"from": prev_node, "to": "end"})
        
        return {
            "nodes": nodes,
            "edges": edges,
            "metadata": {
                "template_id": template.get('id'),
                "template_name": template.get('name'),
                "generated_from": "template"
            }
        }


_service_cache: Dict[str, 'WorkflowTemplateService'] = {}


def reset_workflow_template_service_cache() -> None:
    """Drop memoised services so a later call re-reads the template directories."""
    _service_cache.clear()


def create_workflow_template_service() -> 'WorkflowTemplateService':
    """Factory function to create the appropriate WorkflowTemplateService based on edition.

    This enables the accretive model where Business and Enterprise editions extend Community.

    The instance is memoised per edition. Construction walks the template trees
    (~380 filesystem syscalls across the Community/Business/Enterprise __init__
    chain); doing that per request put workers in unkillable D-state whenever the
    VirtioFS mount stalled. Services are stateless after __init__ — every method
    takes its db session as an argument — so one instance per process is safe.
    Editions warm this at lifespan startup, where sync I/O is acceptable.
    """
    edition = os.getenv('AICTRLNET_EDITION', 'community').lower()

    cached = _service_cache.get(edition)
    if cached is not None:
        return cached

    service = _construct_workflow_template_service(edition)
    _service_cache[edition] = service
    return service


def _construct_workflow_template_service(edition: str) -> 'WorkflowTemplateService':
    if edition == 'business':
        try:
            # Import Business service that extends Community
            from aictrlnet_business.services.workflow_template_service import WorkflowTemplateService as BusinessService
            logger.info("Using Business WorkflowTemplateService")
            return BusinessService()
        except ImportError:
            logger.warning("Business WorkflowTemplateService not found, falling back to Community")
            return WorkflowTemplateService()
    
    elif edition == 'enterprise':
        try:
            # Import Enterprise service that extends Business (which extends Community)
            from aictrlnet_enterprise.services.workflow_template_service import WorkflowTemplateService as EnterpriseService
            logger.info("Using Enterprise WorkflowTemplateService")
            return EnterpriseService()
        except ImportError:
            logger.warning("Enterprise WorkflowTemplateService not found, falling back to Community")
            return WorkflowTemplateService()
    
    else:
        logger.info("Using Community WorkflowTemplateService")
        return WorkflowTemplateService()