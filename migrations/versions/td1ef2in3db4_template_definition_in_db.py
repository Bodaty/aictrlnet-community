"""workflow_templates.definition holds a user template's definition.

A template a user created, forked, imported or promoted was a JSON file in the
container (personal/org dirs under the template root, which on Business and
Enterprise falls back to the home directory), and the row held only its path.
No install keeps that directory on a volume, and hosted has no disk, so the
definition was lost whenever the container was recreated. The definition now
lives in this column; the read path prefers it and falls back to the file
(system templates stay files in the image).

Backfill: for each user template (is_system false) with no definition yet, read
its file if this container can see it, under a template root or as the absolute
path the service stored. A row whose file this container can't see is left
NULL; the service fills it the first time it reads the file in its own
container. Counts are printed, never contents.

Revision ID: td1ef2in3db4
Revises: wh1se2cr3t4
"""
import json
import os

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "td1ef2in3db4"
down_revision = "wh1se2cr3t4"
branch_labels = None
depends_on = None

ROOTS = ("/app", "/workspace/editions/community", "/workspace/editions/business",
         "/workspace/editions/enterprise")


def _template_file(path):
    """The readable file a stored definition_path names, or None."""
    if not path or not path.endswith(".json"):
        return None
    if os.path.isabs(path):
        real = os.path.realpath(path)
        # Only a file the service itself wrote: one under a workflow-templates tree.
        if "/workflow-templates/" in real and os.path.isfile(real):
            return real
        return None
    for root in ROOTS:
        real_root = os.path.realpath(root)
        candidate = os.path.realpath(os.path.join(real_root, path))
        if os.path.commonpath([candidate, real_root]) == real_root and os.path.isfile(candidate):
            return candidate
    return None


def upgrade():
    bind = op.get_bind()
    columns = {c["name"] for c in sa.inspect(bind).get_columns("workflow_templates")}
    if "definition" not in columns:
        op.add_column("workflow_templates",
                      sa.Column("definition", postgresql.JSONB(astext_type=sa.Text()), nullable=True))

    # Reads and changes existing rows: as admin, so row-level security can't hide any
    # (tests/integration/regressions/test_data_migrations_set_admin.py).
    bind.execute(sa.text("SELECT set_config('app.is_admin', 'true', true)"))
    rows = bind.execute(sa.text(
        "SELECT id, definition_path FROM workflow_templates "
        "WHERE NOT COALESCE(is_system, false) AND definition IS NULL"
    )).fetchall()
    filled = unseen = unreadable = 0
    for template_id, path in rows:
        found = _template_file(path)
        if found is None:
            unseen += 1
            continue
        try:
            with open(found) as f:
                content = json.load(f)
        except (OSError, ValueError):
            unreadable += 1
            continue
        bind.execute(
            sa.text("UPDATE workflow_templates SET definition = CAST(:d AS jsonb) WHERE id = :id"),
            {"d": json.dumps(content), "id": template_id},
        )
        filled += 1
    print(f"[td1ef2in3db4] user templates without a definition: {len(rows)}; "
          f"filled from file {filled}; file not visible here {unseen}; unreadable {unreadable}")


def downgrade():
    # The column may hold the only copy of a user's template; dropping it would
    # delete them. Leave it.
    pass
