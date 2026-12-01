"""Channel links and linking codes: their user's tenant on every row, and forced row-level security.

channel_links (which map a Telegram, WhatsApp or other sender to an account) and
channel_link_codes had no tenant column, so isolation rested on each reader filtering by user.
Each now carries its user's tenant, copied by a trigger on every insert and on a change of
user, and gets the usual policies (the tenant's own rows, or an admin session), with FORCE
because hosted connects as the tables' owner. A row whose user is gone, or has no tenant, is
deleted and counted.

The channel webhook starts with no tenant; it now finds the code or the link on an admin
session and runs the rest of the request as that user's tenant.

Revision ID: cl1rl2fo3rc4
Revises: ok1ky2en3cr4
"""

import sqlalchemy as sa
from alembic import op

revision = "cl1rl2fo3rc4"
down_revision = "ok1ky2en3cr4"
branch_labels = None
depends_on = None

TABLES = ["channel_links", "channel_link_codes"]
FUNCTION = "channel_link_tenant_from_user"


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


def upgrade():
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    existing = set(inspector.get_table_names())

    # Every tenant's rows: an admin setting for this transaction only, switched off again
    # before the policies are created.
    op.execute("SELECT set_config('app.is_admin', 'true', true)")

    op.execute(f"""
        CREATE OR REPLACE FUNCTION {FUNCTION}() RETURNS trigger AS $$
        BEGIN
            NEW.tenant_id := (SELECT tenant_id FROM users WHERE id::text = NEW.user_id::text);
            RETURN NEW;
        END;
        $$ LANGUAGE plpgsql
    """)
    for table in TABLES:
        if table not in existing:
            continue
        if "tenant_id" not in {c["name"] for c in inspector.get_columns(table)}:
            op.add_column(table, sa.Column("tenant_id", sa.String(), nullable=True))
        bind.execute(sa.text(
            f"UPDATE {table} t SET tenant_id = u.tenant_id FROM users u "
            f"WHERE u.id::text = t.user_id::text AND t.tenant_id IS DISTINCT FROM u.tenant_id"))
        deleted = bind.execute(sa.text(f"DELETE FROM {table} WHERE tenant_id IS NULL")).rowcount
        print(f"cl1rl2fo3rc4: {table}: deleted {deleted} row(s) whose user is gone or has no tenant")
        op.execute(f"DROP TRIGGER IF EXISTS {table}_tenant ON {table}")
        op.execute(f"""
            CREATE TRIGGER {table}_tenant BEFORE INSERT OR UPDATE OF user_id, tenant_id ON {table}
            FOR EACH ROW EXECUTE FUNCTION {FUNCTION}()
        """)
        op.alter_column(table, "tenant_id", nullable=False)
        index = f"idx_{table}_tenant"
        if index not in {ix["name"] for ix in inspector.get_indexes(table)}:
            op.create_index(index, table, ["tenant_id"])

    op.execute("SELECT set_config('app.is_admin', 'false', true)")

    for table in TABLES:
        if table in existing:
            _policies(table)


def downgrade():
    # Deleted rows are not restored.
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    existing = set(inspector.get_table_names())
    for table in TABLES:
        if table not in existing:
            continue
        op.execute(f"DROP POLICY IF EXISTS admin_bypass_{table} ON {table}")
        op.execute(f"DROP POLICY IF EXISTS tenant_isolation_{table} ON {table}")
        op.execute(f"ALTER TABLE {table} NO FORCE ROW LEVEL SECURITY")
        op.execute(f"ALTER TABLE {table} DISABLE ROW LEVEL SECURITY")
        op.execute(f"DROP TRIGGER IF EXISTS {table}_tenant ON {table}")
        if "tenant_id" in {c["name"] for c in inspector.get_columns(table)}:
            op.drop_index(f"idx_{table}_tenant", table_name=table)
            op.drop_column(table, "tenant_id")
    op.execute(f"DROP FUNCTION IF EXISTS {FUNCTION}()")
