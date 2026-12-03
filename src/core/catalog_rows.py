"""Get or create a row of a platform-wide catalog table, safely under concurrency.

A catalog table holds rows every tenant shares, keyed by a unique key with no tenant in it:
RBAC permissions (resource, action), subscription plans (name). Two writers that each check
for the row and then insert it race on that key, and one fails with a unique violation; tests
running in parallel hit exactly that. This inserts with ON CONFLICT DO NOTHING and then reads
the row by its key, so every caller gets the one row.

A catalog row is shared: callers attach to it and never delete it.
"""

from typing import Any, Dict, Type

from sqlalchemy import and_, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession


async def get_or_create_catalog_row(
    session: AsyncSession, model: Type[Any], key: Dict[str, Any], **values: Any
) -> Any:
    """The ``model`` row whose columns equal ``key``; created with ``values`` if absent.

    ``key`` must be a unique key of the table. ``values`` are used only when this call creates
    the row; an existing row is returned unchanged.
    """
    await session.execute(insert(model).values(**key, **values).on_conflict_do_nothing())
    row = (await session.execute(
        select(model).where(and_(*(getattr(model, column) == value for column, value in key.items())))
    )).scalar_one_or_none()
    if row is None:
        raise LookupError(
            f"{model.__tablename__}: no row for {key}, and the insert conflicted on another unique key"
        )
    return row
