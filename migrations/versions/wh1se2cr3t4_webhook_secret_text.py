"""webhooks.secret holds an encrypted token, so it becomes Text.

The HMAC signing secret was stored in clear in a String(255). Since PQ-2
(.claude/plans/post-quantum-readiness-plan.md) the service stores it encrypted with
core.crypto.encrypt_data, which is longer than the secret itself, so a long secret
would overflow 255. This migration only widens the column. Encrypting the secrets
already stored is done by editions/business/scripts/rotate_encryption_keys.py,
which runs with the service's keys.

Idempotent: it changes the column only when it is still a bounded varchar.
Downgrade narrows it back only when every value fits, and refuses otherwise rather
than truncate a secret.

Revision ID: wh1se2cr3t4
Revises: pl1rl2fo3rc4
"""
import sqlalchemy as sa
from alembic import op

revision = "wh1se2cr3t4"
down_revision = "pl1rl2fo3rc4"
branch_labels = None
depends_on = None


def _secret_length():
    columns = {c["name"]: c for c in sa.inspect(op.get_bind()).get_columns("webhooks")}
    column = columns.get("secret")
    if column is None:
        return None
    return getattr(column["type"], "length", None) or 0


def upgrade():
    length = _secret_length()
    if length:  # a bounded varchar; 0 means already unbounded text
        op.alter_column("webhooks", "secret", type_=sa.Text(), existing_nullable=True)


def downgrade():
    length = _secret_length()
    if length is None or length:
        return
    longest = op.get_bind().execute(sa.text("select coalesce(max(length(secret)), 0) from webhooks")).scalar()
    if longest > 255:
        raise RuntimeError(
            f"webhooks.secret holds a value of {longest} characters; narrowing to 255 would truncate it. "
            "Decrypt the secrets first.")
    op.alter_column("webhooks", "secret", type_=sa.String(255), existing_nullable=True)
