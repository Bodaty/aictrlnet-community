"""Platform integration tables: a tenant on every row, and forced row-level security.

platform_credentials, platform_executions, platform_webhooks and platform_webhook_deliveries
had no tenant column, so isolation rested on each reader filtering by user. Each gets the
usual policies (the tenant's own rows, or an admin session), with FORCE because hosted
connects as the tables' owner. Inbound platform events get their own table,
platform_webhook_events, with a tenant and the same policies from creation.

Backfill; a row none of the rules trace is deleted, counted:
- platform_credentials: the owning user's tenant (an untraceable credential's executions go
  with it; a FHIR connection pointing at it is set to NULL by its foreign key);
- platform_executions: their credential's tenant, copied by a trigger from now on. One with
  no credential takes the session's tenant when written; an existing one is untraceable;
- platform_webhooks: the owning user's tenant (an untraceable webhook's deliveries go with
  it). "incoming" rows, inbound events stored without an owner, are deleted;
- platform_webhook_deliveries and platform_webhook_events: their webhook's tenant, copied by
  a trigger.

A FHIR connection keeps its client secret and tokens in platform_credentials and reads them
as the connection's tenant. If any connection's credential belongs to a user of another
tenant, the migration stops rather than leave that practice's EHR unable to refresh.

Revision ID: pl1rl2fo3rc4
Revises: bu1dg2al3rt4
"""

import sqlalchemy as sa
from alembic import op

revision = "pl1rl2fo3rc4"
down_revision = "bu1dg2al3rt4"
branch_labels = None
depends_on = None

ROOTS = ["platform_credentials", "platform_webhooks"]
# child -> (parent column, parent table, trigger function)
CHILDREN = {
    "platform_executions": ("credential_id", "platform_credentials", "platform_execution_tenant_from_credential"),
    "platform_webhook_deliveries": ("webhook_id", "platform_webhooks", "platform_delivery_tenant_from_webhook"),
    "platform_webhook_events": ("webhook_id", "platform_webhooks", "platform_event_tenant_from_webhook"),
}
TABLES = [*ROOTS, *CHILDREN]
SESSION_TENANT = "current_setting('app.current_tenant_id', true)"


def _policies(table: str) -> None:
    op.execute(f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY")
    op.execute(f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY")
    op.execute(f"DROP POLICY IF EXISTS tenant_isolation_{table} ON {table}")
    op.execute(f"""
        CREATE POLICY tenant_isolation_{table} ON {table}
        FOR ALL
        USING (tenant_id::text = current_setting('app.current_tenant_id', true))
        WITH CHECK (tenant_id::text = current_setting('app.current_tenant_id', true))
    """)
    op.execute(f"DROP POLICY IF EXISTS admin_bypass_{table} ON {table}")
    op.execute(f"""
        CREATE POLICY admin_bypass_{table} ON {table}
        FOR ALL
        USING (coalesce(nullif(current_setting('app.is_admin', true), ''), 'false')::boolean)
    """)


def _index(bind, table: str) -> None:
    index = f"idx_{table}_tenant"
    if index not in {ix["name"] for ix in sa.inspect(bind).get_indexes(table)}:
        op.create_index(index, table, ["tenant_id"])


def _add_tenant_column(bind, table: str) -> None:
    if "tenant_id" not in {c["name"] for c in sa.inspect(bind).get_columns(table)}:
        op.add_column(table, sa.Column("tenant_id", sa.String(), nullable=True))


def _delete(bind, statement: str, label: str) -> None:
    gone = bind.execute(sa.text(statement)).rowcount
    print(f"pl1rl2fo3rc4: {label}: deleted {gone} row(s)")


def fhir_credential_mismatches(bind) -> int:
    """FHIR connections whose credential's user is in another tenant than the connection."""
    return bind.execute(sa.text(
        "SELECT count(*) FROM fhir_connections f "
        "JOIN platform_credentials c ON c.id = f.credential_id "
        "LEFT JOIN users u ON u.id::text = c.user_id::text "
        "WHERE u.tenant_id IS DISTINCT FROM f.tenant_id")).scalar()


def upgrade():
    bind = op.get_bind()
    existing = set(sa.inspect(bind).get_table_names())

    # Every tenant's rows: an admin setting for this transaction only, switched off again
    # before the policies are created.
    op.execute("SELECT set_config('app.is_admin', 'true', true)")

    if {"fhir_connections", "platform_credentials", "users"} <= existing:
        mismatched = fhir_credential_mismatches(bind)
        if mismatched:
            raise RuntimeError(
                f"pl1rl2fo3rc4: {mismatched} FHIR connection(s) use a credential whose user is in "
                "another tenant; after this migration the connection could not read it. Fix the "
                "connection (reconnect it from its own tenant) and run the migration again.")

    if "platform_credentials" in existing:
        _add_tenant_column(bind, "platform_credentials")
        bind.execute(sa.text(
            "UPDATE platform_credentials c SET tenant_id = u.tenant_id FROM users u "
            "WHERE u.id::text = c.user_id::text AND c.tenant_id IS NULL AND u.tenant_id IS NOT NULL"))
        if "platform_executions" in existing:
            _delete(bind, "DELETE FROM platform_executions WHERE credential_id IN "
                          "(SELECT id FROM platform_credentials WHERE tenant_id IS NULL)",
                    "platform_executions of untraceable credentials")
        _delete(bind, "DELETE FROM platform_credentials WHERE tenant_id IS NULL",
                "platform_credentials no tenant could be traced for")

    if "platform_webhooks" in existing:
        _add_tenant_column(bind, "platform_webhooks")
        bind.execute(sa.text(
            "UPDATE platform_webhooks w SET tenant_id = u.tenant_id FROM users u "
            "WHERE u.id::text = w.user_id::text AND w.tenant_id IS NULL AND u.tenant_id IS NOT NULL"))
        if "platform_webhook_deliveries" in existing:
            _delete(bind, "DELETE FROM platform_webhook_deliveries WHERE webhook_id IN "
                          "(SELECT id FROM platform_webhooks WHERE tenant_id IS NULL)",
                    "platform_webhook_deliveries of untraceable webhooks")
        _delete(bind, "DELETE FROM platform_webhooks WHERE tenant_id IS NULL",
                "platform_webhooks no tenant could be traced for (incoming event rows included)")

    for table in ROOTS:
        if table in existing:
            op.alter_column(table, "tenant_id", nullable=False, server_default=sa.text(SESSION_TENANT))
            _index(bind, table)

    if "platform_webhooks" in existing and "platform_webhook_events" not in existing:
        op.create_table(
            "platform_webhook_events",
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column("tenant_id", sa.String(), nullable=False),
            sa.Column("webhook_id", sa.Integer(),
                      sa.ForeignKey("platform_webhooks.id", ondelete="CASCADE"), nullable=False),
            sa.Column("platform", sa.String(50), nullable=False),
            sa.Column("event_type", sa.String(50), nullable=False),
            sa.Column("event_data", sa.JSON(), nullable=False),
            sa.Column("received_at", sa.DateTime(), nullable=False, server_default=sa.text("now()")),
        )
        op.create_index("ix_platform_webhook_events_webhook", "platform_webhook_events",
                        ["webhook_id", "received_at"])
        existing.add("platform_webhook_events")

    for child, (column, parent, function) in CHILDREN.items():
        if child not in existing or parent not in existing:
            continue
        _add_tenant_column(bind, child)
        op.execute(f"""
            UPDATE {child} c SET tenant_id = p.tenant_id
            FROM {parent} p WHERE p.id = c.{column} AND c.tenant_id IS DISTINCT FROM p.tenant_id
        """)
        _delete(bind, f"DELETE FROM {child} WHERE tenant_id IS NULL", f"{child} no tenant could be traced for")
        # The parent is read under the writer's policies: a parent another tenant owns reads
        # as NULL and the row fails NOT NULL. An execution without a credential keeps the
        # tenant it was written with (the session's, by default).
        op.execute(f"""
            CREATE OR REPLACE FUNCTION {function}() RETURNS trigger AS $$
            BEGIN
                IF NEW.{column} IS NOT NULL THEN
                    NEW.tenant_id := (SELECT tenant_id FROM {parent} WHERE id = NEW.{column});
                END IF;
                RETURN NEW;
            END;
            $$ LANGUAGE plpgsql
        """)
        op.execute(f"DROP TRIGGER IF EXISTS {child}_tenant ON {child}")
        op.execute(f"""
            CREATE TRIGGER {child}_tenant BEFORE INSERT OR UPDATE OF {column}, tenant_id ON {child}
            FOR EACH ROW EXECUTE FUNCTION {function}()
        """)
        op.alter_column(child, "tenant_id", nullable=False, server_default=sa.text(SESSION_TENANT))
        _index(bind, child)

    op.execute("SELECT set_config('app.is_admin', 'false', true)")

    for table in TABLES:
        if table in existing:
            _policies(table)


def downgrade():
    # Deleted rows are not restored; inbound events stored since go with their table.
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    existing = set(inspector.get_table_names())
    if "platform_webhook_events" in existing:
        op.drop_table("platform_webhook_events")
    op.execute(f"DROP FUNCTION IF EXISTS {CHILDREN['platform_webhook_events'][2]}()")
    for table in [*ROOTS, "platform_executions", "platform_webhook_deliveries"]:
        if table not in existing:
            continue
        op.execute(f"DROP POLICY IF EXISTS admin_bypass_{table} ON {table}")
        op.execute(f"DROP POLICY IF EXISTS tenant_isolation_{table} ON {table}")
        op.execute(f"ALTER TABLE {table} NO FORCE ROW LEVEL SECURITY")
        op.execute(f"ALTER TABLE {table} DISABLE ROW LEVEL SECURITY")
        if table in CHILDREN:
            op.execute(f"DROP TRIGGER IF EXISTS {table}_tenant ON {table}")
            op.execute(f"DROP FUNCTION IF EXISTS {CHILDREN[table][2]}()")
        if "tenant_id" in {c["name"] for c in inspector.get_columns(table)}:
            op.drop_index(f"idx_{table}_tenant", table_name=table)
            op.drop_column(table, "tenant_id")
