"""Run-as owner hand-over: a pending offer on each workflow, and a record of every change.

``workflow_definitions`` gets the open offer (``run_as_pending_user_id``, who made it and when):
only the offered user can accept it, because owning a workflow binds their accounts to its
unattended runs. ``workflow_owner_events`` records every request, acceptance, decline,
cancellation and clearing, with who did it and, for a solution-wide action, the batch it belongs
to; Community and Business have no audit trail of their own. It is a tenant table with forced
row-level security, like the others.

Revision ID: hb1ow2nr3ev4
Revises: ac1ch2al3ng4
Create Date: 2026-11-28
"""
import sqlalchemy as sa
from alembic import op

revision = "hb1ow2nr3ev4"
down_revision = "ac1ch2al3ng4"
branch_labels = None
depends_on = None

FK_PENDING = "fk_workflow_definitions_run_as_pending_user_id"
EVENTS = "workflow_owner_events"


def upgrade():
    inspector = sa.inspect(op.get_bind())
    columns = {c["name"] for c in inspector.get_columns("workflow_definitions")}
    if "run_as_pending_user_id" not in columns:
        op.add_column("workflow_definitions", sa.Column("run_as_pending_user_id", sa.String(36), nullable=True))
        op.create_foreign_key(FK_PENDING, "workflow_definitions", "users", ["run_as_pending_user_id"], ["id"],
                              ondelete="SET NULL")
    if "run_as_requested_by" not in columns:
        op.add_column("workflow_definitions", sa.Column("run_as_requested_by", sa.String(36), nullable=True))
    if "run_as_requested_at" not in columns:
        op.add_column("workflow_definitions", sa.Column("run_as_requested_at", sa.DateTime(), nullable=True))
    if "run_as_batch_id" not in columns:
        op.add_column("workflow_definitions", sa.Column("run_as_batch_id", sa.String(36), nullable=True))

    if EVENTS not in inspector.get_table_names():
        op.create_table(
            EVENTS,
            sa.Column("id", sa.String(36), primary_key=True),
            sa.Column("tenant_id", sa.String(36), nullable=False,
                      server_default=sa.text("'default-tenant'")),
            sa.Column("workflow_id", sa.String(36), nullable=False),
            sa.Column("action", sa.String(16), nullable=False),
            sa.Column("from_user_id", sa.String(36), nullable=True),
            sa.Column("to_user_id", sa.String(36), nullable=True),
            sa.Column("actor_id", sa.String(36), nullable=True),
            sa.Column("batch_id", sa.String(36), nullable=True),
            sa.Column("solution_id", sa.String(64), nullable=True),
            sa.Column("created_at", sa.DateTime(), nullable=False, server_default=sa.text("now()")),
        )
        op.create_index("ix_workflow_owner_events_tenant_id", EVENTS, ["tenant_id"])
        op.create_index("ix_workflow_owner_events_workflow_id", EVENTS, ["workflow_id"])
        op.create_index("ix_workflow_owner_events_batch_id", EVENTS, ["batch_id"])

    op.execute(f"ALTER TABLE {EVENTS} ENABLE ROW LEVEL SECURITY")
    op.execute(f"ALTER TABLE {EVENTS} FORCE ROW LEVEL SECURITY")
    op.execute(f"DROP POLICY IF EXISTS tenant_isolation_{EVENTS} ON {EVENTS}")
    op.execute(f"""
        CREATE POLICY tenant_isolation_{EVENTS} ON {EVENTS}
        FOR ALL
        USING (tenant_id::text = current_setting('app.current_tenant_id', true))
        WITH CHECK (tenant_id::text = current_setting('app.current_tenant_id', true))
    """)
    op.execute(f"DROP POLICY IF EXISTS admin_bypass_{EVENTS} ON {EVENTS}")
    op.execute(f"""
        CREATE POLICY admin_bypass_{EVENTS} ON {EVENTS}
        FOR ALL
        USING (coalesce(nullif(current_setting('app.is_admin', true), ''), 'false')::boolean)
    """)


def downgrade():
    inspector = sa.inspect(op.get_bind())
    if EVENTS in inspector.get_table_names():
        op.drop_table(EVENTS)
    columns = {c["name"] for c in inspector.get_columns("workflow_definitions")}
    for column in ("run_as_batch_id", "run_as_requested_at", "run_as_requested_by"):
        if column in columns:
            op.drop_column("workflow_definitions", column)
    if "run_as_pending_user_id" in columns:
        op.drop_constraint(FK_PENDING, "workflow_definitions", type_="foreignkey")
        op.drop_column("workflow_definitions", "run_as_pending_user_id")
