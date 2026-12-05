"""Workflow template models for Community Edition."""

from sqlalchemy import Column, String, Text, JSON, Boolean, DateTime, ForeignKey, Index, Integer, DECIMAL, Enum
from sqlalchemy.dialects.postgresql import UUID, ARRAY, JSONB
from sqlalchemy.orm import relationship
from datetime import datetime
import uuid

# CRITICAL: Use the correct Base class with relative import like all other models!
from .base import Base


class WorkflowTemplate(Base):
    """Workflow template definition.
    
    Owned by Community Edition - stores workflow template metadata and 
    references to template definition files.
    """
    __tablename__ = "workflow_templates"
    
    # Primary key
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    
    # Basic information
    name = Column(String(255), nullable=False)
    description = Column(Text)
    category = Column(String(50))
    tags = Column(ARRAY(Text), default=list)  # Array of tags
    edition = Column(String(20), default='community')
    
    # Ownership and permissions
    owner_id = Column(String(36), ForeignKey('users.id', ondelete='SET NULL'))
    is_public = Column(Boolean, default=False)
    is_system = Column(Boolean, default=False)
    
    # Template relationships
    parent_template_id = Column(UUID(as_uuid=True), ForeignKey('workflow_templates.id', ondelete='SET NULL'))
    version = Column(Integer, default=1)
    
    # File storage
    definition_path = Column(String(500), nullable=False)
    # A user template's definition. System templates leave it NULL and are read
    # from their file in the image (definition_path).
    definition = Column(JSONB)
    thumbnail_path = Column(String(500))
    
    # Template metadata
    complexity = Column(Enum('simple', 'moderate', 'complex', 'advanced', name='workflow_complexity'), default='moderate', nullable=False)
    estimated_duration = Column(String(50))
    required_adapters = Column(ARRAY(Text), default=list)
    required_capabilities = Column(ARRAY(Text), default=list)
    
    # Usage tracking
    usage_count = Column(Integer, default=0)
    rating = Column(DECIMAL(3, 2))
    
    # Timestamps
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)
    published_at = Column(DateTime)
    
    # Status
    is_active = Column(Boolean, default=True)

    # Soft delete
    is_deleted = Column(Boolean, default=False)
    deleted_at = Column(DateTime)
    
    # Relationships
    owner = relationship("User", foreign_keys=[owner_id])
    parent_template = relationship("WorkflowTemplate", remote_side=[id])
    permissions = relationship("WorkflowTemplatePermission", back_populates="template", cascade="all, delete-orphan")
    usage_history = relationship("WorkflowTemplateUsage", back_populates="template")
    reviews = relationship("WorkflowTemplateReview", back_populates="template", cascade="all, delete-orphan")

    @classmethod
    def visible_to(cls, user_id):
        """The templates a user may open: public and system ones, their own, and those shared with them
        (the same rule as WorkflowTemplateService._can_access_template). With no user, public and system
        ones only."""
        from sqlalchemy import or_, select

        shared_or_public = [cls.is_public == True, cls.is_system == True]  # noqa: E712
        if not user_id:
            return or_(*shared_or_public)
        shared = select(WorkflowTemplatePermission.template_id).where(
            WorkflowTemplatePermission.user_id == str(user_id),
            WorkflowTemplatePermission.permission.in_(["view", "use", "edit", "delete"]),
        )
        return or_(*shared_or_public, cls.owner_id == str(user_id), cls.id.in_(shared))

    @classmethod
    def visible_in_tenant(cls, tenant_id):
        """For a reader that knows the caller's tenant but not the user (discovery): public and system
        templates, and those owned by a user of that tenant. With no tenant, public and system ones only.
        Never another tenant's private ones."""
        from sqlalchemy import or_, select
        from models.user import User

        shared = [cls.is_public == True, cls.is_system == True]  # noqa: E712
        if not tenant_id:
            return or_(*shared)
        own_owners = select(User.id).where(User.tenant_id == tenant_id)
        return or_(*shared, cls.owner_id.in_(own_owners))

    @classmethod
    def visible_in_session(cls, session):
        """visible_in_tenant for the tenant bound to the session or request, if any."""
        from core.tenant_context import WriterTenantUnbound, writer_tenant

        try:
            tenant_id = writer_tenant(session)
        except WriterTenantUnbound:
            tenant_id = None
        return cls.visible_in_tenant(tenant_id)
    
    # Indexes
    __table_args__ = (
        Index('idx_workflow_templates_category', 'category'),
        Index('idx_workflow_templates_owner', 'owner_id'),
        Index('idx_workflow_templates_public', 'is_public'),
        Index('idx_workflow_templates_system', 'is_system'),
        # Unique constraint for system templates
        Index('unique_system_template_name', 'name', unique=True, postgresql_where=Column('is_system') == True),
    )


class WorkflowTemplatePermission(Base):
    """Permissions for workflow templates.
    
    Owned by Community Edition - manages access control for templates.
    """
    __tablename__ = "workflow_template_permissions"
    
    # Primary key
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    
    # References
    template_id = Column(UUID(as_uuid=True), ForeignKey('workflow_templates.id', ondelete='CASCADE'), nullable=False)
    user_id = Column(String(36), ForeignKey('users.id', ondelete='CASCADE'))
    
    # Permission details
    permission = Column(String(20), nullable=False)  # view, use, edit, delete
    granted_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    granted_by = Column(String(36), ForeignKey('users.id', ondelete='SET NULL'))
    
    # Relationships
    template = relationship("WorkflowTemplate", back_populates="permissions")
    user = relationship("User", foreign_keys=[user_id])
    grantor = relationship("User", foreign_keys=[granted_by])
    
    # Indexes and constraints
    __table_args__ = (
        Index('idx_template_permissions_template', 'template_id'),
        Index('idx_template_permissions_user', 'user_id'),
        Index('unique_user_template_permission', 'template_id', 'user_id', 'permission', 
              unique=True, postgresql_where=Column('user_id').isnot(None)),
    )


class WorkflowTemplateUsage(Base):
    """Usage history for workflow templates.
    
    Owned by Community Edition - tracks template instantiation.
    """
    __tablename__ = "workflow_template_usage"
    
    # Primary key
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    
    # References
    template_id = Column(UUID(as_uuid=True), ForeignKey('workflow_templates.id', ondelete='CASCADE'), nullable=False)
    user_id = Column(String(36), ForeignKey('users.id', ondelete='CASCADE'), nullable=False)
    workflow_id = Column(String(36), nullable=True)  # Reference to workflow_instances.id if created
    
    # Usage details
    instantiated_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    customization_level = Column(String(20))  # none, minor, major
    
    # Relationships
    template = relationship("WorkflowTemplate", back_populates="usage_history")
    user = relationship("User")

    @classmethod
    def in_session_tenant(cls, session):
        """Uses by the tenant bound to the session or request: rows whose user is in that tenant. With no
        tenant, none. A shared template's use by other tenants is theirs to count, not the caller's."""
        from sqlalchemy import false, select
        from core.tenant_context import WriterTenantUnbound, writer_tenant
        from models.user import User

        try:
            tenant_id = writer_tenant(session)
        except WriterTenantUnbound:
            return false()
        return cls.user_id.in_(select(User.id).where(User.tenant_id == tenant_id))
    # workflow relationship removed - no foreign key constraint
    
    # Indexes
    __table_args__ = (
        Index('idx_template_usage_template', 'template_id'),
        Index('idx_template_usage_user', 'user_id'),
        Index('idx_template_usage_date', 'instantiated_at'),
    )


class WorkflowTemplateReview(Base):
    """Reviews and ratings for workflow templates.
    
    Owned by Community Edition - allows users to rate and review templates.
    """
    __tablename__ = "workflow_template_reviews"
    
    # Primary key
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    
    # References
    template_id = Column(UUID(as_uuid=True), ForeignKey('workflow_templates.id', ondelete='CASCADE'), nullable=False)
    user_id = Column(String(36), ForeignKey('users.id', ondelete='CASCADE'), nullable=False)
    
    # Review details
    rating = Column(Integer, nullable=False)  # CheckConstraint added in migration
    review = Column(Text)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    
    # Relationships
    template = relationship("WorkflowTemplate", back_populates="reviews")
    user = relationship("User")
    
    # Indexes and constraints
    __table_args__ = (
        Index('idx_template_reviews_template', 'template_id'),
        Index('idx_template_reviews_user', 'user_id'),
        Index('unique_user_template_review', 'template_id', 'user_id', unique=True),
    )