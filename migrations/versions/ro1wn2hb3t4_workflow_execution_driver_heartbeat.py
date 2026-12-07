"""workflow_executions records the process driving each run and its heartbeat.

The stranded-run sweep (services.workflow_execution.end_stranded_runs) ended any PENDING or
RUNNING run with no write for 2 h, so a starting worker could end a run another live worker was
still driving (fix-queue row of 7 Dec 2026). A run now records the process that drives it
(``driven_by``) and that process's latest heartbeat (``heartbeat_at``, naive UTC); the sweep ends
it only when the heartbeat has lapsed. Both are nullable: rows written before this keep the old
inactivity rule.

Idempotent: each column is added only when missing.

Revision ID: ro1wn2hb3t4
Revises: ac1tn2rl3s4
"""
import sqlalchemy as sa
from alembic import op

revision = "ro1wn2hb3t4"
down_revision = "ac1tn2rl3s4"
branch_labels = None
depends_on = None

COLUMNS = (
    ("driven_by", sa.String(128)),
    ("heartbeat_at", sa.DateTime()),
)


def _existing():
    return {c["name"] for c in sa.inspect(op.get_bind()).get_columns("workflow_executions")}


def upgrade():
    existing = _existing()
    for name, type_ in COLUMNS:
        if name not in existing:
            op.add_column("workflow_executions", sa.Column(name, type_, nullable=True))


def downgrade():
    existing = _existing()
    for name, _ in reversed(COLUMNS):
        if name in existing:
            op.drop_column("workflow_executions", name)
