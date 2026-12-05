"""Can a cross-tenant maintenance run see every row it must?

Used by the scripts that read or change every tenant's rows in one transaction
(editions/business/scripts/rotate_encryption_keys.py,
editions/enterprise/scripts/remove_demo_seed_rows.py). The run sets app.is_admin for
its own transaction, which each table's admin_bypass policy honours. This checks,
per table, that nothing can still hide rows from it:

- row-level security still applies to the role and no app.is_admin policy covers the
  command the run needs;
- fewer rows are visible than the planner's estimate allows (short);
- there is no estimate to check against: -1, never analyzed, or 0 while rows are
  visible, stale statistics (unverified). Hosted's 3 Dec rotation dry run passed
  three such tables without a word (fix-queue).

A change (--apply) or a check (--verify) refuses on any of them. An unverified table
can be accepted by name (--accept-unverified TABLE) once its count has been compared
with a rehearsal copy; a short count or a filtering policy never can.
"""
from typing import Iterable, Optional, Sequence


def short_of_estimate(visible: int, estimate: int) -> bool:
    """Fewer rows visible than the estimate allows: rows may be hidden. An estimate of
    0 or less proves nothing either way: see no_estimate."""
    return estimate > 0 and visible < 0.9 * estimate


def no_estimate(visible: int, estimate: int) -> bool:
    """The planner has no estimate to check the visible rows against: the table was
    never analyzed (-1), or its statistics say empty while rows are visible (stale).
    Hidden rows could not be detected, so the table is unverified."""
    return estimate < 0 or (estimate == 0 and visible > 0)


def hidden_rows(visible: int, estimate: int) -> Optional[str]:
    """'unverified', 'short', or None when the count checks out."""
    if no_estimate(visible, estimate):
        return "unverified"
    if short_of_estimate(visible, estimate):
        return "short"
    return None


async def planner_estimate(db, table: str) -> int:
    from sqlalchemy import text

    estimate = (await db.execute(text(
        "select reltuples from pg_class where oid = cast(:t as regclass)"), {"t": table})).scalar()
    return int(estimate)  # -1: never analyzed


async def check_visibility(db, tables: Iterable[str], role, mode: str, accept_unverified=frozenset(),
                           estimate=planner_estimate, commands: Sequence[str] = ("ALL", "UPDATE")) -> bool:
    """Print what this run sees of each table; False when --apply or --verify must refuse.

    ``role`` is (current_user, superuser or BYPASSRLS). ``commands`` are the policy
    commands whose app.is_admin policy admits every row for what the run does.
    Call it after app.is_admin is set for the run's transaction.
    """
    from sqlalchemy import text

    tables = sorted(set(tables))
    # A role sees every row of a table when RLS is off for it, when it owns the
    # table and RLS is not forced, when it bypasses RLS, or when the table has
    # the app.is_admin bypass policy.
    filtered = []
    for table in tables:
        enabled, forced, owner = (await db.execute(text(
            "select relrowsecurity, relforcerowsecurity, pg_get_userbyid(relowner) "
            "from pg_class where oid = cast(:t as regclass)"
        ), {"t": table})).one()
        if not enabled or role[1] or (owner == role[0] and not forced):
            continue
        admin_policy = (await db.execute(text(
            "select count(*) from pg_policies where tablename = :t and permissive = 'PERMISSIVE' "
            "and cmd = any(:c) and qual like '%app.is_admin%'"
        ), {"t": table, "c": list(commands)})).scalar()
        if not admin_policy:
            filtered.append(table)

    # Confirm under the setting: the rows this run sees against the planner's
    # estimate. A count well short of the estimate means rows are hidden (or the
    # estimate is stale: ANALYZE the table and run again).
    short, unverified = [], []
    for table in tables:
        visible = (await db.execute(text(f"select count(*) from {table}"))).scalar()
        expected = await estimate(db, table)
        problem = hidden_rows(visible, expected)
        print(f"{table}: {visible} rows visible, estimate {expected}" + (": unverified" if problem == "unverified" else ""))
        if problem == "unverified":
            unverified.append(table)
        elif problem == "short":
            short.append(table)
    accepted = [t for t in unverified if t in accept_unverified]
    unverified = [t for t in unverified if t not in accept_unverified]

    if filtered:
        print(f"row-level security applies to this role on: {', '.join(filtered)}")
    if short:
        print(f"fewer rows visible than estimated on: {', '.join(short)} (if the estimate is stale, ANALYZE and rerun)")
    if accepted:
        print(f"accepted as unverified by --accept-unverified: {', '.join(accepted)}")
    if unverified:
        print(f"unverified (no planner estimate): {', '.join(unverified)} "
              "(ANALYZE each and rerun, or compare its count with a copy and pass "
              + " ".join(f"--accept-unverified {t}" for t in unverified) + ")")
    if (filtered or short or unverified) and mode in ("apply", "verify"):
        print(f"REFUSING --{mode}: it would miss rows hidden by row-level security, "
              "or could not check for them.")
        return False
    return True
