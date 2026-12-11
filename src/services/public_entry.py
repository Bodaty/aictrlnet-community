"""A workflow's public entry point: anonymous web and email intake (G105).

A workflow declares a public front door in its metadata (``public_entry``):

    {"slug": "ask", "channels": ["web", "email"], "email_to": "ask@example.com",
     "per_sender_daily": 10, "global_daily_checks": 1500,
     "max_text_chars": 8000, "max_image_bytes": 5242880, "captcha": "turnstile"}

and the platform binds the slug to the one tenant that may serve it, in the
``PUBLIC_ENTRY_SLUGS`` environment variable (``ask=public-scam-check``). A tenant's
own settings neither grant a slug nor block one: another tenant declaring the same
slug or address on a workflow of its own is not an entry. Exactly one active
workflow of the bound tenant may declare a slug or an address; more than one
refuses intake.

Each accepted submission starts one run of that workflow. Every limit fails
closed and counts in Postgres (``core.daily_counters``), never Redis: the
sender's daily count first, then the tenant's daily total
(``Tenant.settings["public_entry_daily_checks"]``, else the declaration's
``global_daily_checks``), then the tenant's AI budget. Over any of them, or
when a count cannot be read, the person gets ``busy`` and no run starts. A
tenant with no AI budget set has no dollar cap, so its entries refuse intake.

A deterministic check (G172) declares more: ``inputs`` (typed fields the platform validates:
``name``, ``email``, ``hostname``, ``text``), which replace the text and image; ``input_limits``
(a daily cap per value of a field, e.g. one email address or one checked domain, counted under the
salted per-sender keys); ``ai: false``, which skips the AI-budget gate only when the bound workflow
is proven to have no AI step (``no_ai_problem``), and refuses intake otherwise; ``result_fields``
(the enumerated values ``record_values`` stores as the result); and ``go`` (option -> https URL,
the counted redirect behind ``GET /public/{slug}/go/{option}``).

The submission row keeps no content. The text, image and reply address go into
the run's input only; ``purge_public_content`` clears them, the run's and its
steps' inputs and outputs, the staged image and whatever registered hooks own
(Business: the swarm decision's message and evidence), 23 h after submission
(the hourly purge then clears it within 24 h) unless the person opted to share.
The verdict stays.
"""

import copy
import hashlib
import ipaddress
import logging
import os
import re
import secrets
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from email.utils import getaddresses
from typing import Any, AsyncIterator, Awaitable, Callable, Dict, List, Optional

from sqlalchemy import JSON, Text, and_, cast, delete, literal, not_, null, or_, select, update
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.exc import IntegrityError

from core import ai_budget, daily_counters
from core.captcha import is_deploy_env
from models.public_submission import PublicSubmission

logger = logging.getLogger(__name__)

# 23 h, so the hourly purge clears content within the promised 24 h.
CONTENT_TTL = timedelta(hours=23)
DEFAULT_MAX_TEXT_CHARS = 8000
DEFAULT_MAX_IMAGE_BYTES = 5 * 1024 * 1024
ALLOWED_IMAGE_TYPES = ("image/png", "image/jpeg", "image/webp")
PLATFORM_SLUGS_ENV = "PUBLIC_ENTRY_SLUGS"
TENANT_DAILY_CHECKS_SETTING = "public_entry_daily_checks"
TENANT_SERVICE_USER_SETTING = "public_entry_service_user_id"
TENANT_SHARE_RETENTION_SETTING = "public_entry_share_retention_days"
_MAX_SRC_CHARS = 32

_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,49}$")
_RESERVED_SLUGS = {"result"}
_FIELD_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
# Each typed input and its default length cap.
_INPUT_TYPES = {"name": 100, "email": 254, "hostname": 253, "text": 2000}
_HOST_LABEL_RE = re.compile(r"^(?!-)[a-z0-9-]{1,63}(?<!-)$")
# Node types a no-AI workflow may hold; anything else (and any AI adapter) fails no_ai_problem.
NO_AI_NODE_TYPES = frozenset({"start", "end", "decision", "conditionNode", "transform", "adapter",
                              "publicReply", "marketingLedger"})
_AI_ADAPTER_CATEGORIES = frozenset({"ai", "ai_agent"})
_EMAIL_RE = re.compile(r"^[^@\s,;<>\"()\[\]\\]+@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)+$")
_DKIM_RESULT_RE = re.compile(r"@?([A-Za-z0-9][A-Za-z0-9.-]*)\s*:\s*([A-Za-z]+)")
# secrets.token_urlsafe(32): 43 urlsafe base64 characters. Nothing else reaches the database.
_TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]{43}$")
_MAX_REASONS, _MAX_REASON_CHARS = 5, 300
_PURGE_BATCH = 200
_MAX_HEADLINE_CHARS = 200
_SAFE_WORD = re.compile(r"\bsafe\b", re.IGNORECASE)
# The same personal-data rules as the swarm's vote reasons (swarm_member_vote.scrub_reasons).
_REASON_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(\.[\w-]+)+")
_REASON_URL = re.compile(r"(https?://|www\.)\S+|\b[\w-]+(\.[\w-]+)*\.(com|net|org|io|co|ly|info|biz|xyz|me|us|uk)\b",
                         re.IGNORECASE)
_REASON_LONG_DIGITS = re.compile(r"\d(?:[\s-]*\d){6,}")

BUSY_REPLY = (
    "The swarm is busy right now. We cap free checks each day so the service stays free.\n"
    "\n"
    "While you wait, a few rules that catch most scams:\n"
    "- Don't click links or call numbers in the message.\n"
    "- Don't pay anyone with gift cards, wire transfers or crypto.\n"
    "- If it claims to be your bank, a company or a relative, contact them on a number you already have.\n"
    "\n"
    "Please try again tomorrow."
)


class UnknownEntry(Exception):
    """No public entry answers to this slug or address (or not on this channel)."""


class EntryUnavailable(Exception):
    """The entry exists but cannot take submissions now (ambiguous or misconfigured)."""


class UnknownToken(Exception):
    """The result token is unknown, or its submission's content has been purged."""


class PublicInputRejected(Exception):
    """The submission itself is refused; ``status`` and ``body`` are the HTTP reply."""

    def __init__(self, status: int, body: Dict[str, Any]):
        super().__init__(body.get("error"))
        self.status = status
        self.body = body


@dataclass
class UploadedImage:
    filename: str
    content_type: Optional[str]
    data: bytes


@dataclass
class SubmitResult:
    token: Optional[str]
    status: str
    reason: Optional[str] = None


@dataclass
class PublicResult:
    status: str
    result: Optional[Dict[str, Any]] = None


@dataclass
class PublicEntry:
    slug: str
    tenant_id: str
    workflow_id: str
    declaration: Dict[str, Any]
    tenant_settings: Dict[str, Any] = field(default_factory=dict)
    # Set when the entry is read: the bound workflow was proven to have no AI step (no_ai_problem).
    no_ai: bool = False

    @property
    def inputs(self) -> List[Dict[str, Any]]:
        """The declared typed fields, each ``{name, type, required, max_chars}``; malformed ones dropped."""
        raw = self.declaration.get("inputs")
        out = []
        for f in raw if isinstance(raw, list) else []:
            if (isinstance(f, dict) and isinstance(f.get("name"), str) and _FIELD_NAME_RE.match(f["name"])
                    and f.get("type") in _INPUT_TYPES):
                out.append({"name": f["name"], "type": f["type"], "required": f.get("required") is not False,
                            "max_chars": _limit(f.get("max_chars")) or _INPUT_TYPES[f["type"]]})
        return out

    @property
    def input_limits(self) -> Dict[str, int]:
        raw = self.declaration.get("input_limits")
        names = {f["name"] for f in self.inputs}
        if not isinstance(raw, dict):
            return {}
        return {k: v for k, v in ((k, _limit(v)) for k, v in raw.items()) if k in names and v is not None}

    @property
    def per_email_domain_daily(self) -> Optional[int]:
        """A daily cap per recipient domain (the email field's domain), when declared and the entry has an
        email input."""
        if not any(f["type"] == "email" for f in self.inputs):
            return None
        return _limit(self.declaration.get("per_email_domain_daily"))

    @property
    def per_email_domain_exempt(self) -> set:
        """Recipient domains the per-domain cap skips (big consumer mail providers: the cap protects one
        company's domain from being flooded). They still count toward the daily checks cap."""
        raw = self.declaration.get("per_email_domain_exempt")
        if not isinstance(raw, list):
            return set()
        return {normalized_email("x@" + d.strip()).rpartition("@")[2] for d in raw if isinstance(d, str) and d.strip()}

    @property
    def captcha_action(self) -> Optional[str]:
        """The Turnstile widget's data-action this entry's page sets; siteverify must answer with it."""
        value = self.declaration.get("captcha_action")
        return value if isinstance(value, str) and _CAPTCHA_ACTION_RE.fullmatch(value) else None

    @property
    def wants_no_ai(self) -> bool:
        return self.declaration.get("ai") is False

    @property
    def result_fields(self) -> Dict[str, List[Any]]:
        raw = self.declaration.get("result_fields")
        if not isinstance(raw, dict):
            return {}
        return {k: list(v) for k, v in raw.items()
                if isinstance(k, str) and _FIELD_NAME_RE.match(k) and isinstance(v, list) and v
                and all(isinstance(x, (str, bool)) for x in v)}

    @property
    def go_targets(self) -> Dict[str, str]:
        """option -> URL, https only."""
        raw = self.declaration.get("go")
        if not isinstance(raw, dict):
            return {}
        return {k: v for k, v in raw.items() if isinstance(k, str) and _FIELD_NAME_RE.match(k)
                and isinstance(v, str) and v.startswith("https://") and len(v) <= 500}

    @property
    def channels(self) -> List[str]:
        channels = self.declaration.get("channels")
        return [c for c in channels if isinstance(c, str)] if isinstance(channels, list) else []

    @property
    def email_to(self) -> Optional[str]:
        value = self.declaration.get("email_to")
        return value.strip().lower() if isinstance(value, str) and value.strip() else None

    @property
    def per_sender_daily(self) -> Optional[int]:
        return _limit(self.declaration.get("per_sender_daily"))

    @property
    def daily_checks(self) -> Optional[int]:
        """The tenant's setting, else the declaration's; None (refuse) when neither is valid."""
        tenant_value = self.tenant_settings.get(TENANT_DAILY_CHECKS_SETTING)
        if tenant_value is not None:
            return _limit(tenant_value)
        return _limit(self.declaration.get("global_daily_checks"))

    @property
    def src_tags(self) -> List[str]:
        tags = self.declaration.get("src_tags")
        if not isinstance(tags, list):
            return []
        return [t.strip().lower() for t in tags
                if isinstance(t, str) and t.strip() and len(t.strip()) <= _MAX_SRC_CHARS]

    @property
    def share_retention_days(self) -> Optional[int]:
        """The tenant's setting, else the declaration's; a whole number of days from 1 to 365, else None."""
        tenant_value = self.tenant_settings.get(TENANT_SHARE_RETENTION_SETTING)
        raw = tenant_value if tenant_value is not None else self.declaration.get("share_retention_days")
        if isinstance(raw, bool) or not isinstance(raw, int):
            return None
        return raw if 1 <= raw <= 365 else None

    @property
    def max_text_chars(self) -> int:
        return _limit(self.declaration.get("max_text_chars")) or DEFAULT_MAX_TEXT_CHARS

    @property
    def max_image_bytes(self) -> int:
        return _limit(self.declaration.get("max_image_bytes")) or DEFAULT_MAX_IMAGE_BYTES


def _limit(raw: Any) -> Optional[int]:
    """A non-negative whole number, or None for anything else (bools included)."""
    if isinstance(raw, bool) or raw is None:
        return None
    if isinstance(raw, int):
        return raw if raw >= 0 else None
    if isinstance(raw, str) and raw.strip().isdigit():
        return int(raw.strip())
    if isinstance(raw, float) and raw.is_integer() and raw >= 0:
        return int(raw)
    return None


def src_bucket(entry: PublicEntry, channel: str, raw: Any) -> str:
    """The referral bucket a submission counts under: email, direct (no tag), an allowlisted tag, or other."""
    if channel == "email":
        return "email"
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return "direct"
    if not isinstance(raw, str):
        return "other"
    tag = raw.strip().lower()
    return tag if len(tag) <= _MAX_SRC_CHARS and tag in entry.src_tags else "other"


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def hash_token(token: str) -> str:
    return _sha256(token)


_CAPTCHA_ACTION_RE = re.compile(r"[A-Za-z0-9_-]{1,32}")
_GMAIL_DOMAINS = {"gmail.com", "googlemail.com"}
CAP_ALERT = "public entry reached 80% of its daily checks cap"


def normalized_email(email: str) -> str:
    """One address per mailbox, for counting: lower case, the +tag dropped, and for Gmail the dots dropped
    and googlemail.com read as gmail.com."""
    local, _, domain = (email or "").strip().lower().rpartition("@")
    local = local.split("+", 1)[0]
    if domain in _GMAIL_DOMAINS:
        local, domain = local.replace(".", ""), "gmail.com"
    return f"{local}@{domain}"


def sender_hash(sender_key: str) -> str:
    """sha256(PUBLIC_ENTRY_SALT + sender). A deploy environment without a salt refuses
    intake: an unsalted hash of an email address is a lookup away from the address."""
    salt = os.getenv("PUBLIC_ENTRY_SALT", "")
    if not salt and is_deploy_env():
        raise EntryUnavailable("PUBLIC_ENTRY_SALT is not set in a deploy environment")
    return _sha256(salt + (sender_key or "").strip().lower())


def content_key(value: str) -> str:
    """sha256(PUBLIC_ENTRY_SALT + "content:" + value): the key a repeated message is found
    by. Salted like the sender hash, and refused without a salt in a deploy environment."""
    salt = os.getenv("PUBLIC_ENTRY_SALT", "")
    if not salt and is_deploy_env():
        raise EntryUnavailable("PUBLIC_ENTRY_SALT is not set in a deploy environment")
    return _sha256(salt + "content:" + (value or ""))


@asynccontextmanager
async def _admin_session() -> AsyncIterator[Any]:
    """Cross-tenant session (row-level security admin bypass) for the anonymous routes:
    they have no tenant until the entry or token is found."""
    from core.database import get_session_maker

    async with get_session_maker()() as db:
        db.info["is_admin"] = True
        yield db


def platform_slug_bindings() -> Dict[str, str]:
    """slug -> the tenant the platform lets serve it, from ``PUBLIC_ENTRY_SLUGS``
    (``slug=tenant[,slug=tenant...]``). A malformed or reserved part is ignored, and a slug
    bound twice is bound to neither, each logged."""
    bindings: Dict[str, str] = {}
    twice = set()
    for part in os.getenv(PLATFORM_SLUGS_ENV, "").split(","):
        if not part.strip():
            continue
        slug, sep, tenant = (x.strip() for x in part.partition("="))
        if not sep or not tenant or not _SLUG_RE.match(slug) or slug in _RESERVED_SLUGS:
            logger.error("%s: ignoring %r (want slug=tenant)", PLATFORM_SLUGS_ENV, part.strip())
            continue
        if slug in bindings:
            twice.add(slug)
        bindings[slug] = tenant
    for slug in twice:
        logger.error("%s binds %r more than once; it serves no tenant", PLATFORM_SLUGS_ENV, slug)
        del bindings[slug]
    return bindings


def _declaration(workflow_metadata: Any, definition: Any) -> Optional[Dict[str, Any]]:
    sources = [workflow_metadata]
    if isinstance(definition, dict):
        sources.append(definition.get("metadata"))
    for source in sources:
        if isinstance(source, dict) and isinstance(source.get("public_entry"), dict):
            return source["public_entry"]
    return None


_DECLARED_TTL_S = 60.0
_declared_cache: Dict[str, Any] = {}


def _reset_declared_cache() -> None:
    _declared_cache.clear()


async def _declared_entries() -> List[PublicEntry]:
    """Every active workflow that declares a public entry whose slug the platform binds to its tenant.

    Cached in this process for 60 s: anonymous submissions and inbound mail look
    entries up before any captcha, so they must not each scan workflow_definitions.
    A failed read raises and leaves the cache as it was."""
    cached = _declared_cache.get("entries")
    if cached is not None and time.monotonic() - cached[0] < _DECLARED_TTL_S:
        return list(cached[1])
    entries = await _read_declared_entries()
    _declared_cache["entries"] = (time.monotonic(), entries)
    return list(entries)


async def _read_declared_entries() -> List[PublicEntry]:
    from models.community_complete import WorkflowDefinition
    from models.tenant import Tenant

    async with _admin_session() as db:
        rows = (await db.execute(
            select(WorkflowDefinition.id, WorkflowDefinition.tenant_id,
                   WorkflowDefinition.workflow_metadata, WorkflowDefinition.definition)
            .where(WorkflowDefinition.active.is_(True))
            .where(or_(
                WorkflowDefinition.workflow_metadata[("public_entry", "slug")].as_string().isnot(None),
                WorkflowDefinition.definition[("metadata", "public_entry", "slug")].as_string().isnot(None),
            ))
        )).all()
        adapter_categories: Dict[str, str] = {}
        if any((_declaration(r.workflow_metadata, r.definition) or {}).get("ai") is False for r in rows):
            from models.community_complete import Adapter

            for meta, category in (await db.execute(select(Adapter.adapter_metadata, Adapter.category))).all():
                adapter_type = meta.get("adapter_type") if isinstance(meta, dict) else None
                if isinstance(adapter_type, str) and isinstance(category, str):
                    # A type listed twice under different categories counts as AI if either says so.
                    if adapter_categories.get(adapter_type) not in _AI_ADAPTER_CATEGORIES:
                        adapter_categories[adapter_type] = category
        tenant_ids = {r.tenant_id for r in rows}
        settings_by_tenant: Dict[str, Dict[str, Any]] = {}
        if tenant_ids:
            for tenant_id, settings in (await db.execute(
                select(Tenant.id, Tenant.settings).where(Tenant.id.in_(tenant_ids))
            )).all():
                settings_by_tenant[tenant_id] = settings if isinstance(settings, dict) else {}

    bindings = platform_slug_bindings()
    entries = []
    for row in rows:
        decl = _declaration(row.workflow_metadata, row.definition)
        slug = decl.get("slug") if decl else None
        if not isinstance(slug, str) or not _SLUG_RE.match(slug) or slug in _RESERVED_SLUGS:
            continue
        if bindings.get(slug) != row.tenant_id:
            logger.warning("Workflow %s (tenant %s) declares public entry %r, which the platform "
                           "does not bind to that tenant (%s); not an entry",
                           row.id, row.tenant_id, slug, PLATFORM_SLUGS_ENV)
            continue
        settings = settings_by_tenant.get(row.tenant_id, {})
        no_ai = False
        if decl.get("ai") is False:
            problem = no_ai_problem(row.definition, adapter_categories)
            no_ai = problem is None
            if problem:
                logger.error("Public entry %r declares ai: false, but %s; it refuses intake", slug, problem)
        entries.append(PublicEntry(slug=slug, tenant_id=row.tenant_id, workflow_id=str(row.id),
                                   declaration=decl, tenant_settings=settings, no_ai=no_ai))
    return entries


def _single(matches: List[PublicEntry], what: str) -> PublicEntry:
    if not matches:
        raise UnknownEntry(what)
    if len(matches) > 1:
        logger.error("Public entry %s is declared by %d workflows (%s); refusing intake", what, len(matches),
                     ", ".join(f"{m.tenant_id}/{m.workflow_id}" for m in matches))
        raise EntryUnavailable(f"{what} is ambiguous")
    return matches[0]


async def find_entry(slug: str) -> PublicEntry:
    if not isinstance(slug, str) or not _SLUG_RE.match(slug) or slug in _RESERVED_SLUGS:
        raise UnknownEntry(slug)
    return _single([e for e in await _declared_entries() if e.slug == slug], f"slug {slug!r}")


async def find_entry_for_addresses(addresses: List[str]) -> Optional[PublicEntry]:
    """The entry whose ``email_to`` is one of ``addresses``, or None when none is."""
    wanted = {a.strip().lower() for a in addresses if a and a.strip()}
    if not wanted:
        return None
    matches = [e for e in await _declared_entries() if e.email_to and e.email_to in wanted]
    if not matches:
        return None
    return _single(matches, f"address {matches[0].email_to!r}")


def _sniff_image(data: bytes) -> Optional[str]:
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def validate_submission(entry: PublicEntry, channel: str, text: str,
                        image: Optional[UploadedImage]) -> Optional[UploadedImage]:
    """Refuse plainly (413/415/400) rather than truncate; returns the image with the
    type its bytes show, which is the one it is staged as."""
    if channel not in entry.channels:
        raise UnknownEntry(f"{entry.slug} does not take {channel}")
    text = text or ""
    if len(text) > entry.max_text_chars:
        raise PublicInputRejected(413, {"error": "too_long", "limit": entry.max_text_chars})
    if image is not None:
        if len(image.data) > entry.max_image_bytes:
            raise PublicInputRejected(413, {"error": "image_too_large", "limit": entry.max_image_bytes})
        detected = _sniff_image(image.data)
        if detected is None:
            raise PublicInputRejected(415, {"error": "unsupported_image", "allowed": list(ALLOWED_IMAGE_TYPES)})
        image = UploadedImage(filename=f"submission.{detected.split('/')[1]}", content_type=detected, data=image.data)
    if not text.strip() and image is None:
        raise PublicInputRejected(400, {"error": "empty"})
    return image


def _clean_input(kind: str, value: str, max_chars: int) -> Optional[str]:
    value = (value or "").strip()
    if not value or len(value) > max_chars or re.search(r"[\x00-\x1f\x7f]", value):
        return None
    if kind == "email":
        return value.lower() if _EMAIL_RE.match(value) else None
    if kind == "hostname":
        host = value.lower().rstrip(".")
        labels = host.split(".")
        if len(labels) < 2 or not all(_HOST_LABEL_RE.match(l) for l in labels) or labels[-1].isdigit():
            return None
        return host
    return value


def validate_inputs(entry: PublicEntry, fields: Dict[str, Any]) -> Dict[str, str]:
    """The declared fields, cleaned (email and hostname lower-cased); undeclared fields are dropped.
    A missing required field or a bad value is refused: 400 ``{"error": "bad_input", "field": name}``."""
    out: Dict[str, str] = {}
    for f in entry.inputs:
        raw = fields.get(f["name"]) if isinstance(fields, dict) else None
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            if f["required"]:
                raise PublicInputRejected(400, {"error": "bad_input", "field": f["name"]})
            continue
        cleaned = _clean_input(f["type"], raw, f["max_chars"]) if isinstance(raw, str) else None
        if cleaned is None:
            raise PublicInputRejected(400, {"error": "bad_input", "field": f["name"]})
        out[f["name"]] = cleaned
    return out


def no_ai_problem(definition: Any, adapter_categories: Dict[str, str]) -> Optional[str]:
    """None when the workflow provably has no AI step; otherwise why not. Every node must be one of
    NO_AI_NODE_TYPES, and every adapter node must name its adapter outright (no ``adapter_id_from``,
    no fallback) and that adapter must be in the catalog (``adapter_categories``: type -> category)
    under a category that is not AI."""
    from services.workflow_execution import node_config_from_definition

    nodes = definition.get("nodes") if isinstance(definition, dict) else None
    if not isinstance(nodes, list) or not nodes:
        return "the workflow has no nodes to check"
    for n in nodes:
        node_type = n.get("type") if isinstance(n, dict) else None
        if node_type not in NO_AI_NODE_TYPES:
            return f"node type {node_type!r} is not on the no-AI list"
        if node_type != "adapter":
            continue
        # Read the node exactly as the engine will run it: parameters, else config, else data, with a
        # nested config flattened in. The adapter node runs the resolved parameters' adapter_id.
        try:
            params = node_config_from_definition(copy.deepcopy(n)).parameters
        except ValueError as e:
            return f"an adapter node the engine can't build: {e}"
        if params.get("adapter_id_from") or params.get("fallback_adapter_id"):
            return "an adapter node chooses its adapter at run time"
        adapter = params.get("adapter_id")
        # Every adapter key anywhere on the node must agree with the one the engine runs, so no
        # source the engine might read instead (now or after a change to its fallbacks) names another.
        for where in _adapter_key_sources(n):
            if where.get("adapter_id_from") or where.get("fallback_adapter_id"):
                return "an adapter node chooses its adapter at run time"
            if "adapter_id" in where and where["adapter_id"] != adapter:
                return "an adapter node names more than one adapter"
        category = adapter_categories.get(adapter) if isinstance(adapter, str) else None
        if category is None:
            return f"adapter {adapter!r} is not in the catalog"
        if category in _AI_ADAPTER_CATEGORIES:
            return f"adapter {adapter!r} is an AI adapter"
    return None


def _adapter_key_sources(n: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Every dict on an adapter node the engine reads adapter keys from: the node itself, its
    parameters, config and data, and a config nested in any of those."""
    out = [n]
    for key in ("parameters", "config", "data"):
        d = n.get(key)
        if isinstance(d, dict):
            out.append(d)
            if isinstance(d.get("config"), dict):
                out.append(d["config"])
    return out


def build_values(entry: PublicEntry, values: Any) -> Dict[str, Any]:
    """``{"values": {...}}``: exactly the declared result fields, each one of its declared values."""
    declared = entry.result_fields
    if not declared or not isinstance(values, dict) or set(values) != set(declared):
        raise ValueError("the result must hold exactly the declared result fields")
    for k, v in values.items():
        if not any(v is x if isinstance(x, bool) else (not isinstance(v, bool) and v == x) for x in declared[k]):
            raise ValueError(f"result field {k!r} has an undeclared value")
    return {"values": dict(values)}


async def _insert_submission(entry: PublicEntry, submission_id: uuid.UUID, channel: str, s_hash: str,
                             token_hash: str, share_opt_in: bool, source_hash: Optional[str]) -> bool:
    """False when an email with this source id was already taken (the dedupe key)."""
    now = datetime.now(timezone.utc)
    async with daily_counters.tenant_session(entry.tenant_id) as db:
        db.add(PublicSubmission(
            id=submission_id, tenant_id=entry.tenant_id, entry_slug=entry.slug, workflow_id=entry.workflow_id,
            channel=channel, sender_hash=s_hash, result_token_hash=token_hash, status="pending",
            share_opt_in=bool(share_opt_in), created_at=now, content_expires_at=now + CONTENT_TTL,
            source_message_hash=source_hash,
        ))
        try:
            await db.commit()
        except IntegrityError:
            await db.rollback()
            if source_hash:
                return False
            raise
    return True


async def _set_submission(tenant_id: str, submission_id: uuid.UUID, **values: Any) -> None:
    async with daily_counters.tenant_session(tenant_id) as db:
        await db.execute(update(PublicSubmission).where(PublicSubmission.id == submission_id).values(**values))
        await db.commit()


async def _admit(entry: PublicEntry, s_hash: str, fields: Optional[Dict[str, str]] = None) -> Optional[str]:
    """None when the submission may run; otherwise why it is busy. Fails closed."""
    per_sender = entry.per_sender_daily
    if per_sender is None:
        logger.error("Public entry %r has no valid per_sender_daily; refusing", entry.slug)
        return "config"
    if entry.wants_no_ai and not entry.no_ai:
        logger.error("Public entry %r declares ai: false but its workflow is not proven to have no AI step; "
                     "refusing", entry.slug)
        return "config"
    if not entry.wants_no_ai:
        try:
            budget = await ai_budget.daily_budget_usd(entry.tenant_id)
        except Exception as e:
            logger.warning("Public entry %r busy: AI budget not read: %s", entry.slug, e)
            return "budget"
        if budget is None:
            logger.error("Public entry %r tenant %s has no %s; refusing", entry.slug, entry.tenant_id,
                         ai_budget.SETTING_KEY)
            return "config"
    try:
        ok, _ = await daily_counters.bump_if_under(
            entry.tenant_id, f"public:{entry.slug}:sender:{s_hash}", Decimal(1), Decimal(per_sender))
        if not ok:
            return "sender_limit"
        types = {f["name"]: f["type"] for f in entry.inputs}
        for name, limit in entry.input_limits.items():
            value = (fields or {}).get(name)
            if value is None:
                continue
            if types.get(name) == "email":
                value = normalized_email(value)
            # Under the per-sender keys, so _prune_sender_counts clears them after two days.
            ok, _ = await daily_counters.bump_if_under(
                entry.tenant_id, f"public:{entry.slug}:sender:in:{name}:{sender_hash(name + ':' + value)}",
                Decimal(1), Decimal(limit))
            if not ok:
                return "input_limit"
        domain_cap = entry.per_email_domain_daily
        email_name = next((f["name"] for f in entry.inputs if f["type"] == "email"), None)
        if domain_cap is not None and (fields or {}).get(email_name):
            domain = normalized_email(fields[email_name]).rpartition("@")[2]
            ok = domain in entry.per_email_domain_exempt or (await daily_counters.bump_if_under(
                entry.tenant_id, f"public:{entry.slug}:sender:in:email_domain:{sender_hash('email_domain:' + domain)}",
                Decimal(1), Decimal(domain_cap)))[0]
            if not ok:
                return "input_limit"
        cap = entry.daily_checks
        if cap is None:
            logger.error("Public entry %r has no valid daily checks cap (tenant setting %s or "
                         "global_daily_checks); refusing", entry.slug, TENANT_DAILY_CHECKS_SETTING)
            return "config"
        ok, used = await daily_counters.bump_if_under(
            entry.tenant_id, f"public:{entry.slug}:checks", Decimal(1), Decimal(cap))
        if not ok:
            return "checks_cap"
        threshold = Decimal(cap) * Decimal("0.8")
        if used >= threshold > used - 1:   # once a day, on the check that crosses it
            logger.warning("%s: %r at %s of %s", CAP_ALERT, entry.slug, used, cap)
    except Exception as e:
        logger.error("Public entry %r limit not checked; refusing: %s", entry.slug, e)
        return "counter_unavailable"
    if entry.wants_no_ai:
        return None
    try:
        await ai_budget.check_budget(entry.tenant_id)
    except Exception as e:
        logger.warning("Public entry %r busy: %s", entry.slug, e)
        return "budget"
    return None


async def _count(tenant_id: str, key: str) -> None:
    """One best-effort tick of a daily trend counter; a failure is logged and changes nothing."""
    try:
        await daily_counters.bump(tenant_id, key, Decimal(1))
    except Exception as e:
        logger.warning("Public entry trend counter %r not bumped: %s", key, e)


async def _stage_image(entry: PublicEntry, image: UploadedImage) -> Optional[str]:
    """The staged file id, or None when images cannot be taken (no service user)."""
    from services.file_staging import stage_upload

    service_user = entry.tenant_settings.get(TENANT_SERVICE_USER_SETTING)
    if not isinstance(service_user, str) or not service_user:
        logger.error("Tenant %s has no %s; image submissions are refused",
                     entry.tenant_id, TENANT_SERVICE_USER_SETTING)
        return None
    async with daily_counters.tenant_session(entry.tenant_id) as db:
        staged = await stage_upload(db, service_user, image.filename, image.content_type, image.data,
                                    source="public_entry")
    return str(staged["file_id"])


async def _start_run(entry: PublicEntry, submission_id: uuid.UUID, input_data: Dict[str, Any],
                     staged_file_id: Optional[str]) -> uuid.UUID:
    from services.workflow_execution import WorkflowExecutionService

    async with daily_counters.tenant_session(entry.tenant_id) as db:
        service = WorkflowExecutionService(db)
        execution = await service.create_execution(
            workflow_id=entry.workflow_id,
            input_data=input_data,
            triggered_by="public_entry",
            trigger_metadata={"submission_id": str(submission_id), "entry_slug": entry.slug,
                              "channel": input_data["channel"]},
            tenant_id=entry.tenant_id,
        )
        await db.execute(update(PublicSubmission).where(PublicSubmission.id == submission_id)
                         .values(execution_id=execution.id, staged_file_id=staged_file_id))
        await db.commit()
        await service.start_execution(execution.id)
    return execution.id


async def submit(slug: str, *, channel: str, text: str, image: Optional[UploadedImage], sender_key: str,
                 share_opt_in: bool, source_message_id: Optional[str] = None, subject: Optional[str] = None,
                 entry: Optional[PublicEntry] = None, src: Optional[str] = None,
                 fields: Optional[Dict[str, Any]] = None) -> SubmitResult:
    """Take one submission. Raises UnknownEntry / PublicInputRejected for the caller to
    answer; every limit, budget or availability problem is a ``busy`` result instead.

    ``source_message_id`` (email) with the sender is the dedupe key: a second
    submission with the same pair returns status ``duplicate`` and starts nothing.
    The sender is part of the key so that one sender cannot use another's
    Message-ID to suppress that person's check."""
    entry = entry or await find_entry(slug)
    cleaned: Optional[Dict[str, str]] = None
    if entry.inputs:
        if channel not in entry.channels:
            raise UnknownEntry(f"{entry.slug} does not take {channel}")
        cleaned, image = validate_inputs(entry, fields or {}), None
    else:
        image = validate_submission(entry, channel, text, image)
    try:
        s_hash = sender_hash(sender_key)
    except EntryUnavailable as e:
        logger.error("Public entry %r refused: %s", entry.slug, e)
        return SubmitResult(None, "busy", "config")

    token = secrets.token_urlsafe(32)
    submission_id = uuid.uuid4()
    source_hash = (_sha256(f"{(sender_key or '').strip().lower()}\n{source_message_id}")
                   if source_message_id else None)
    if not await _insert_submission(entry, submission_id, channel, s_hash, hash_token(token),
                                    share_opt_in, source_hash):
        logger.info("Public entry %r: duplicate %s message ignored", entry.slug, channel)
        return SubmitResult(None, "duplicate")

    reason = await _admit(entry, s_hash, cleaned)
    if reason is not None:
        await _count(entry.tenant_id, f"public:{entry.slug}:busy:{reason}")
    staged_file_id = None
    if reason is None and image is not None:
        try:
            staged_file_id = await _stage_image(entry, image)
        except Exception as e:
            logger.error("Public entry %r image not staged: %s", entry.slug, e)
            staged_file_id = None
        if staged_file_id is None:
            reason = "image_unavailable"
    if reason is not None:
        await _set_submission(entry.tenant_id, submission_id, status="busy")
        return SubmitResult(token, "busy", reason)
    await _count(entry.tenant_id, f"public:{entry.slug}:src:{src_bucket(entry, channel, src)}")

    input_data: Dict[str, Any] = {
        "submission_id": str(submission_id),
        "entry_slug": entry.slug,
        "channel": channel,
        "share_opt_in": bool(share_opt_in),
    }
    if cleaned is not None:
        input_data["fields"] = cleaned
        # Off a deploy environment the run is a test: its lead is marked test_mode and never counted.
        input_data["test_mode"] = not is_deploy_env()
    else:
        input_data["text"] = text or ""
        input_data["image"] = ({"file_id": staged_file_id, "content_type": image.content_type}
                               if staged_file_id else None)
    if channel == "email":
        input_data["reply_to"] = sender_key
        input_data["subject"] = _one_line(subject or "")
    try:
        await _start_run(entry, submission_id, input_data, staged_file_id)
    except Exception as e:
        logger.error("Public entry %r run not started for submission %s: %s", entry.slug, submission_id, e,
                     exc_info=True)
        await _set_submission(entry.tenant_id, submission_id, status="failed", staged_file_id=staged_file_id)
        return SubmitResult(token, "failed")
    return SubmitResult(token, "pending")


def _one_line(value: str, limit: int = 200) -> str:
    return re.sub(r"[\r\n\x00-\x1f\x7f]+", " ", value).strip()[:limit]


def build_result(verdict: str, consensus: Optional[float], what_to_do: str, votes: Dict[str, Any],
                 decision_option: Optional[str] = None, extra_reasons: Optional[List[str]] = None, *,
                 headline: str) -> Dict[str, Any]:
    """The only shape ``result`` holds: verdict, consensus, reasons, what to do, and
    each vote's option and confidence. Every reason, vote or extra (narration and
    evidence), is dropped if it says "safe" or holds an email address, a URL or bare
    domain, or a run of 7+ digits: the result is kept after the content is purged."""
    if not isinstance(verdict, str) or not verdict.strip():
        raise ValueError("a result needs a verdict")
    if not isinstance(headline, str) or not headline.strip():
        raise ValueError("a result needs a headline")
    headline = headline.strip()[:_MAX_HEADLINE_CHARS]
    if _SAFE_WORD.search(headline):
        raise ValueError('verdict copy never says "safe"')
    what_to_do = what_to_do if isinstance(what_to_do, str) else ""
    if _SAFE_WORD.search(verdict) or _SAFE_WORD.search(what_to_do):
        raise ValueError('verdict copy never says "safe"')
    votes = votes if isinstance(votes, dict) else {}

    def keep(r: str) -> bool:
        return not (_SAFE_WORD.search(r) or _REASON_EMAIL.search(r) or _REASON_URL.search(r)
                    or _REASON_LONG_DIGITS.search(r))

    summary: Dict[str, Dict[str, Any]] = {}
    reasons: List[str] = []
    backing: List[str] = []
    for member, vote in votes.items():
        vote = vote if isinstance(vote, dict) else {}
        option = vote.get("option") if isinstance(vote.get("option"), str) else None
        confidence = vote.get("confidence")
        confidence = float(confidence) if isinstance(confidence, (int, float)) and not isinstance(confidence, bool) else None
        summary[str(member)] = {"option": option, "confidence": confidence}
        vote_reasons = [r.strip()[:_MAX_REASON_CHARS] for r in vote.get("reasons") or []
                        if isinstance(r, str) and r.strip() and keep(r.strip()[:_MAX_REASON_CHARS])]
        (backing if decision_option is not None and option == decision_option else reasons).extend(vote_reasons)
    ordered: List[str] = []
    extra = [r.strip()[:_MAX_REASON_CHARS] for r in (extra_reasons or [])
             if isinstance(r, str) and r.strip() and keep(r.strip()[:_MAX_REASON_CHARS])]
    for r in backing + extra + reasons:
        if r not in ordered:
            ordered.append(r)
    return {
        "verdict": verdict.strip(),
        "headline": headline,
        "consensus": float(consensus) if isinstance(consensus, (int, float)) and not isinstance(consensus, bool) else None,
        "reasons": ordered[:_MAX_REASONS],
        "what_to_do": what_to_do.strip(),
        "votes": summary,
    }


async def record_result(tenant_id: str, submission_id: str, *, verdict: str, consensus: Optional[float],
                        what_to_do: str, votes: Dict[str, Any], decision_option: Optional[str] = None,
                        extra_reasons: Optional[List[str]] = None, headline: str,
                        reused: bool = False) -> Optional[Dict[str, Any]]:
    """Store the verdict on a pending submission and mark it done; returns the stored
    result. None when there is no such pending submission (already done, failed or purged)."""
    result = build_result(verdict, consensus, what_to_do, votes, decision_option, extra_reasons, headline=headline)
    async with daily_counters.tenant_session(tenant_id) as db:
        recorded = (await db.execute(
            update(PublicSubmission)
            .where(PublicSubmission.id == uuid.UUID(str(submission_id)), PublicSubmission.status == "pending")
            .values(status="done", result=result, verdict_reused=bool(reused))
            .returning(PublicSubmission.entry_slug))).first()
        await db.commit()
    if recorded is None:
        return None
    if reused:
        await _count(tenant_id, f"public:{recorded.entry_slug}:reused")
    return result


async def _store_result(tenant_id: str, submission_id: str, result: Dict[str, Any]) -> bool:
    """Store ``result`` on a pending submission and mark it done; False when there is no such pending one."""
    async with daily_counters.tenant_session(tenant_id) as db:
        recorded = (await db.execute(
            update(PublicSubmission)
            .where(PublicSubmission.id == uuid.UUID(str(submission_id)), PublicSubmission.status == "pending")
            .values(status="done", result=result)
            .returning(PublicSubmission.id))).first()
        await db.commit()
    return recorded is not None


async def record_values(entry: PublicEntry, tenant_id: str, submission_id: str,
                        values: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Store a deterministic check's declared result values (``build_values``) and mark the submission
    done; returns the stored result, or None when there is no such pending submission. Raises
    ValueError for values the entry doesn't declare."""
    result = build_values(entry, values)
    return result if await _store_result(tenant_id, submission_id, result) else None


async def count_go(slug: str, option: str) -> Optional[str]:
    """The declared https URL behind ``option``, after counting the click (best effort); None when the
    entry or the option is unknown."""
    try:
        entry = await find_entry(slug)
    except (UnknownEntry, EntryUnavailable):
        return None
    url = entry.go_targets.get(option) if isinstance(option, str) else None
    if url is None:
        return None
    await _count(entry.tenant_id, f"public:{entry.slug}:go:{option}")
    return url


async def set_content_key(tenant_id: str, submission_id: str, key: str) -> None:
    async with daily_counters.tenant_session(tenant_id) as db:
        await db.execute(
            update(PublicSubmission)
            .where(PublicSubmission.id == uuid.UUID(str(submission_id)), PublicSubmission.status == "pending")
            .values(content_key=key))
        await db.commit()


async def recent_results_for_key(tenant_id: str, key: str, *, since: datetime,
                                 exclude_id: Any) -> List[Dict[str, Any]]:
    """The stored results of up to 10 newest finished submissions with this key, created
    at or after ``since``, other than ``exclude_id``. Only original pod votes: a reused
    result is never itself reused, so one vote cannot outlive the window."""
    async with daily_counters.tenant_session(tenant_id) as db:
        rows = (await db.execute(
            select(PublicSubmission.result)
            .where(PublicSubmission.tenant_id == tenant_id,
                   PublicSubmission.content_key == key,
                   PublicSubmission.status == "done",
                   PublicSubmission.verdict_reused.is_(False),
                   PublicSubmission.created_at >= since,
                   PublicSubmission.id != uuid.UUID(str(exclude_id)))
            .order_by(PublicSubmission.created_at.desc())
            .limit(10)
        )).scalars().all()
    return [r for r in rows if isinstance(r, dict)]


async def record_busy(tenant_id: str, submission_id: str, reason: str) -> bool:
    """A pending submission whose run could not finish its check for a busy reason (the AI
    budget ran out after it was admitted) reads busy, stores no result, and gives the
    sender's daily check back. False when it was not pending (done, failed, busy, purged)."""
    async with daily_counters.tenant_session(tenant_id) as db:
        row = (await db.execute(
            update(PublicSubmission)
            .where(PublicSubmission.id == uuid.UUID(str(submission_id)), PublicSubmission.status == "pending")
            .values(status="busy")
            .returning(PublicSubmission.entry_slug, PublicSubmission.sender_hash))).first()
        await db.commit()
    if row is None:
        return False
    try:
        await daily_counters.bump(tenant_id, f"public:{row.entry_slug}:sender:{row.sender_hash}", Decimal(-1))
    except Exception as e:
        logger.warning("Public submission %s busy, but its sender's check was not given back: %s", submission_id, e)
    await _count(tenant_id, f"public:{row.entry_slug}:busy:{reason}")
    return True


async def mark_failed(tenant_id: str, submission_id: str) -> bool:
    async with daily_counters.tenant_session(tenant_id) as db:
        res = await db.execute(
            update(PublicSubmission)
            .where(PublicSubmission.id == uuid.UUID(str(submission_id)), PublicSubmission.status == "pending")
            .values(status="failed"))
        await db.commit()
    return res.rowcount == 1


def _token_shape_ok(token: Any) -> bool:
    return isinstance(token, str) and bool(_TOKEN_RE.match(token))


def sender_network(ip: str) -> str:
    """The sender a client address counts as: an IPv4 address itself, an IPv6 address its
    /64 (one subscriber holds a whole /64, so a single address would be 2^64 senders), an
    IPv4-mapped IPv6 address its IPv4 address. Anything unparseable is returned as given."""
    try:
        addr = ipaddress.ip_address((ip or "").strip())
    except ValueError:
        return ip
    if addr.version == 6:
        if addr.ipv4_mapped is not None:
            return str(addr.ipv4_mapped)
        return str(ipaddress.ip_network(f"{addr}/64", strict=False))
    return str(addr)


async def get_result(token: str) -> PublicResult:
    """A pending submission whose run ended (failed, cancelled, or completed without
    recording a verdict) is marked failed here: no step of that run will ever record
    one, and the page would poll forever."""
    if not _token_shape_ok(token):
        raise UnknownToken()
    from models.workflow_execution import WorkflowExecution

    async with _admin_session() as db:
        row = (await db.execute(
            select(PublicSubmission.id, PublicSubmission.status, PublicSubmission.result,
                   PublicSubmission.execution_id)
            .where(PublicSubmission.result_token_hash == hash_token(token))
        )).first()
        if row is None or row.status == "purged":
            raise UnknownToken()
        status = row.status
        if status == "pending" and row.execution_id is not None:
            run_status = (await db.execute(
                select(WorkflowExecution.status).where(WorkflowExecution.id == row.execution_id)
            )).scalar_one_or_none()
            # A run that ended (completed included) without its reply step recording a
            # verdict never will.
            if str(getattr(run_status, "value", run_status)) in ("failed", "cancelled", "completed"):
                marked = await db.execute(update(PublicSubmission)
                                          .where(PublicSubmission.id == row.id, PublicSubmission.status == "pending")
                                          .values(status="failed"))
                await db.commit()
                if marked.rowcount:
                    status = "failed"
                else:
                    # The reply step recorded the verdict between the two reads (then the run
                    # completed): return what the row holds now, not failed.
                    row = (await db.execute(
                        select(PublicSubmission.status, PublicSubmission.result)
                        .where(PublicSubmission.id == row.id)
                    )).first()
                    if row is None or row.status == "purged":
                        raise UnknownToken()
                    status = row.status
    return PublicResult(status=status, result=row.result if status == "done" else None)


async def record_feedback(token: str, was_scam: Optional[bool], note: str) -> None:
    if not _token_shape_ok(token):
        raise UnknownToken()
    feedback = {
        "was_scam": was_scam if isinstance(was_scam, bool) else None,
        "note": re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", note or "").strip()[:1000],
        "at": datetime.now(timezone.utc).isoformat(),
    }
    async with _admin_session() as db:
        res = await db.execute(
            update(PublicSubmission)
            .where(PublicSubmission.result_token_hash == hash_token(token), PublicSubmission.status != "purged")
            .values(feedback=feedback))
        await db.commit()
    if res.rowcount != 1:
        raise UnknownToken()


# ---------------------------------------------------------------- weekly review

REVIEW_WINDOW = timedelta(days=7)
REVIEW_SAMPLE_SIZE = 20


def contradicts(verdict: Any, was_scam: Any, scam_verdicts: List[str], not_scam_verdicts: List[str]) -> bool:
    """The person's "was it a scam?" answer says the verdict was wrong."""
    if not isinstance(verdict, str) or not isinstance(was_scam, bool):
        return False
    return (was_scam and verdict in not_scam_verdicts) or (not was_scam and verdict in scam_verdicts)


def _review_row(row: Any) -> Dict[str, Any]:
    return {"id": str(row.id), "verdict": row.verdict, "was_scam": row.was_scam}


async def review_sample(tenant_id: str, *, scam_verdicts: List[str], not_scam_verdicts: List[str],
                        now: Optional[datetime] = None, sample_size: int = REVIEW_SAMPLE_SIZE) -> Dict[str, Any]:
    """The weekly review's rows, ids and verdicts only (never content): a random sample
    of the past week's verdicts, and every verdict from that week the person's
    feedback contradicts."""
    from sqlalchemy import text

    since = (now or datetime.now(timezone.utc)) - REVIEW_WINDOW
    async with daily_counters.tenant_session(tenant_id) as db:
        rows = (await db.execute(text(
            "SELECT id, CAST(result AS jsonb)->>'verdict' AS verdict, "
            "CAST(CAST(feedback AS jsonb)->>'was_scam' AS boolean) AS was_scam FROM public_submissions "
            "WHERE tenant_id = :t AND created_at >= :since AND result IS NOT NULL "
            "AND CAST(result AS jsonb)->>'verdict' IS NOT NULL ORDER BY created_at"),
            {"t": tenant_id, "since": since})).all()
    import random

    sample = random.sample(list(rows), min(sample_size, len(rows)))
    contradicted = [r for r in rows if contradicts(r.verdict, r.was_scam, scam_verdicts, not_scam_verdicts)]
    return {
        "since": since.isoformat(),
        "checked": len(rows),
        "sample": [_review_row(r) for r in sample],
        "contradicted": [_review_row(r) for r in contradicted],
    }


# ---------------------------------------------------------------- purge

PurgeHook = Callable[[str], Awaitable[None]]
_purge_hooks: List[PurgeHook] = []
_hook_owners: set = set()
# Editions that keep run content of their own, and the module whose register()
# installs their hook. The purge refuses to mark anything purged while an
# installed edition's hook is missing.
_EDITION_HOOKS = {"business": "aictrlnet_business.services.public_entry_purge"}


def register_public_content_purge_hook(fn: PurgeHook, owner: Optional[str] = None) -> None:
    """Higher editions register what they keep of a run's content; the hook gets the
    execution id and must raise if it could not clear it (the purge retries)."""
    if fn not in _purge_hooks:
        _purge_hooks.append(fn)
    if owner:
        _hook_owners.add(owner)


def _required_hook_owners() -> set:
    """The editions installed in this process that must have registered a hook."""
    import importlib.util

    from core.config import get_settings

    edition = (getattr(get_settings(), "EDITION", "") or "").strip().lower()
    try:
        business_installed = importlib.util.find_spec("aictrlnet_business") is not None
    except (ImportError, ValueError):
        business_installed = False
    return {"business"} if edition in ("business", "enterprise") or business_installed else set()


def _ensure_edition_hooks() -> bool:
    """Register any installed edition's missing hook now; False when one is still missing."""
    import importlib

    ok = True
    for owner in _required_hook_owners():
        if owner in _hook_owners:
            continue
        try:
            importlib.import_module(_EDITION_HOOKS[owner]).register()
        except Exception as e:
            logger.error("Public entry purge hook for %s could not be registered: %s", owner, e)
        if owner not in _hook_owners:
            logger.error("No %s public entry purge hook is registered; nothing is marked purged "
                         "until it is (submissions stay for the next purge)", owner)
            ok = False
    return ok


async def _clear_run_content(execution_id: uuid.UUID) -> List[str]:
    """Null the run's, its steps' and its checkpoints' content (inputs, outputs, errors,
    run context and metadata, step context, checkpoint state, variables and description);
    returns staged file ids the run's input names."""
    from models.community_complete import WorkflowInstance, WorkflowStep
    from models.workflow_execution import NodeExecution, WorkflowCheckpoint, WorkflowExecution

    async with _admin_session() as db:
        row = (await db.execute(
            select(WorkflowExecution.input_data, WorkflowExecution.instance_id)
            .where(WorkflowExecution.id == execution_id))).first()
        file_ids: List[str] = []
        if row is not None:
            image = (row.input_data or {}).get("image") if isinstance(row.input_data, dict) else None
            if isinstance(image, dict) and image.get("file_id"):
                file_ids.append(str(image["file_id"]))
        await db.execute(update(WorkflowExecution).where(WorkflowExecution.id == execution_id)
                         .values(input_data=null(), output_data=null(), error_details=null(), context={},
                                 execution_metadata=null()))
        await db.execute(update(NodeExecution).where(NodeExecution.execution_id == execution_id)
                         .values(inputs=null(), outputs=null(), error_details=null(), execution_context=null()))
        await db.execute(update(WorkflowCheckpoint).where(WorkflowCheckpoint.execution_id == execution_id)
                         .values(state_data={}, workflow_variables={}, description=None))
        if row is not None and row.instance_id:
            await db.execute(update(WorkflowInstance).where(WorkflowInstance.id == row.instance_id)
                             .values(input_data=null(), output_data=null()))
            await db.execute(update(WorkflowStep).where(WorkflowStep.workflow_instance_id == row.instance_id)
                             .values(input_data=null(), output_data=null()))
        await db.commit()
    return file_ids


async def _submission_runs(row: Any) -> List[uuid.UUID]:
    """The submission's run, plus any run started for it that it was never linked to (the
    process died between creating the run and recording its id on the submission)."""
    from models.workflow_execution import WorkflowExecution

    async with _admin_session() as db:
        found = (await db.execute(
            select(WorkflowExecution.id)
            .where(WorkflowExecution.triggered_by == "public_entry",
                   WorkflowExecution.trigger_metadata["submission_id"].astext == str(row.id))
        )).scalars().all()
    runs = [row.execution_id] if row.execution_id else []
    return runs + [r for r in found if r not in runs]


async def _stop_runs(runs: List[uuid.UUID]) -> bool:
    """Cancel each of the runs that has not finished, so its final write, which lands only on an
    unfinished run (services.workflow_execution.final_status_update_statement), is refused after
    the purge and its executor starts no further step. True when one was running: a step it has
    in flight can still save its output (nodes.executor._persist_node_execution_status). A
    cancelled pending run never starts (start_execution refuses a run that is not pending)."""
    from models.workflow_execution import (NodeExecution, NodeExecutionStatus, WorkflowExecution,
                                           WorkflowExecutionStatus)
    from services.workflow_execution import FINISHED_EXECUTION_STATUSES

    if not runs:
        return False
    async with _admin_session() as db:
        running = (await db.execute(
            select(WorkflowExecution.id)
            .where(WorkflowExecution.id.in_(runs),
                   WorkflowExecution.status.in_([WorkflowExecutionStatus.RUNNING, WorkflowExecutionStatus.RESUMING]))
        )).scalars().all()
        stopped = (await db.execute(
            update(WorkflowExecution)
            .where(WorkflowExecution.id.in_(runs), WorkflowExecution.status.notin_(FINISHED_EXECUTION_STATUSES))
            .values(status=WorkflowExecutionStatus.CANCELLED, completed_at=datetime.utcnow())
            .returning(WorkflowExecution.id)
        )).scalars().all()
        if stopped:
            await db.execute(
                update(NodeExecution)
                .where(NodeExecution.execution_id.in_(stopped),
                       NodeExecution.status.in_([NodeExecutionStatus.PENDING, NodeExecutionStatus.RUNNING]))
                .values(status=NodeExecutionStatus.CANCELLED, completed_at=datetime.utcnow()))
        await db.commit()
    return bool(running)


async def _purge_one(row: Any) -> bool:
    """Purge one submission; False when it stays due. A run still running is stopped and cleared,
    but a step it had in flight may save its output afterwards, so the submission is marked purged
    only by a later purge that clears the run again once nothing can write to it."""
    from services.file_staging import delete_staged_file

    runs = await _submission_runs(row)
    was_running = await _stop_runs(runs)
    file_ids = {str(row.staged_file_id)} if row.staged_file_id else set()
    for execution_id in runs:
        file_ids.update(await _clear_run_content(execution_id))
    for file_id in sorted(file_ids):
        await delete_staged_file(file_id)
    for execution_id in runs:
        for hook in list(_purge_hooks):
            await hook(str(execution_id))
    kept = {"was_scam": row.feedback.get("was_scam")} if isinstance(row.feedback, dict) else None
    async with _admin_session() as db:
        # Nothing on the row ties it to a sender after purge: the salted sender hash goes, and so
        # does the email dedupe key (the sender's address with the Message-ID). The kept result
        # loses what the person was told to do and the reasons, which a workflow or a model wrote
        # from the message: the verdict, headline, consensus and each vote's option and confidence stay.
        # All of it goes now; only the status waits while a stopped run may still be writing.
        values = dict(feedback=kept if kept is not None else null(), staged_file_id=None,
                      content_key=None, sender_hash="", source_message_hash=None,
                      result=cast(cast(PublicSubmission.result, JSONB)
                                  .op("-")(literal("what_to_do", Text))
                                  .op("-")(literal("reasons", Text)), JSON))
        if not was_running:
            values["status"] = "purged"
        await db.execute(
            update(PublicSubmission)
            .where(PublicSubmission.id == row.id, PublicSubmission.status != "purged")
            .values(**values))
        await db.commit()
    return not was_running


SENDER_COUNTS_KEPT_DAYS = 2


async def _prune_sender_counts(today: date) -> int:
    """Delete per-sender daily counts (``public:<slug>:sender:<hash>``) older than yesterday:
    the sender limit reads only today's, so a salted sender hash is kept at most two UTC days.
    Aggregate counts are not per sender and stay."""
    from models.daily_counter import DailyCounter

    async with _admin_session() as db:
        res = await db.execute(
            delete(DailyCounter)
            .where(DailyCounter.counter_key.like("public:%:sender:%"),
                   DailyCounter.day <= today - timedelta(days=SENDER_COUNTS_KEPT_DAYS)))
        await db.commit()
    return res.rowcount or 0


async def _share_retention() -> Dict[tuple, int]:
    """(tenant, slug) -> days an opted-in submission is kept; empty when the entries cannot be read."""
    try:
        entries = await _read_declared_entries()
    except Exception:
        logger.exception("[public-entry] declared entries unreadable at purge; opted-in submissions purge "
                         "at content_expires_at")
        return {}
    return {(e.tenant_id, e.slug): e.share_retention_days for e in entries if e.share_retention_days}


async def purge_public_content(now: Optional[datetime] = None) -> int:
    """Purge the content of submissions past ``content_expires_at`` that did not opt to
    share, and of opted-in ones older than their entry's share retention (or past
    ``content_expires_at`` when the entry has none); returns how many were purged. A
    submission any step of whose purge fails stays un-purged (logged) and is retried
    by the next purge. A submission whose run was still running is cleared and its run
    stopped, but it is marked purged only by the next purge, which clears what the run
    wrote after this one (see _purge_one)."""
    if not _ensure_edition_hooks():
        return 0
    cutoff = now or datetime.now(timezone.utc)
    if cutoff.tzinfo is None:
        cutoff = cutoff.replace(tzinfo=timezone.utc)
    retention = await _share_retention()
    opted_in_due = and_(PublicSubmission.share_opt_in.is_(True), or_(
        *[and_(PublicSubmission.tenant_id == t, PublicSubmission.entry_slug == slug,
               PublicSubmission.created_at < cutoff - timedelta(days=days))
          for (t, slug), days in retention.items()],
        and_(PublicSubmission.content_expires_at < cutoff,
             *[not_(and_(PublicSubmission.tenant_id == t, PublicSubmission.entry_slug == slug))
               for (t, slug) in retention]),
    ))
    due = or_(and_(PublicSubmission.share_opt_in.is_(False), PublicSubmission.content_expires_at < cutoff),
              opted_in_due)
    purged = 0
    failed: List[uuid.UUID] = []
    deferred: List[uuid.UUID] = []
    while True:
        stmt = (
            select(PublicSubmission.id, PublicSubmission.execution_id, PublicSubmission.staged_file_id,
                   PublicSubmission.feedback)
            .where(due, PublicSubmission.status != "purged")
            .order_by(PublicSubmission.content_expires_at)
            .limit(_PURGE_BATCH)
        )
        if failed or deferred:
            stmt = stmt.where(PublicSubmission.id.notin_(failed + deferred))
        async with _admin_session() as db:
            rows = (await db.execute(stmt)).all()
        if not rows:
            break
        for row in rows:
            try:
                done = await _purge_one(row)
            except Exception:
                logger.exception("Public submission %s not purged; the next purge retries it", row.id)
                failed.append(row.id)
                continue
            if not done:
                deferred.append(row.id)
                continue
            purged += 1
    if purged or failed or deferred:
        logger.info("[public-entry] purged %d submissions' content; %d left for retry; %d stopped while running, "
                    "finished by the next purge", purged, len(failed), len(deferred))
    try:
        pruned = await _prune_sender_counts(daily_counters.utc_today())
        if pruned:
            logger.info("[public-entry] deleted %d per-sender daily counts past %d days",
                        pruned, SENDER_COUNTS_KEPT_DAYS)
    except Exception:
        logger.exception("[public-entry] per-sender daily counts not pruned; the next purge retries")
    return purged


# ---------------------------------------------------------------- email intake

def _addresses(*values: Any) -> List[str]:
    raw = []
    for v in values:
        if isinstance(v, (list, tuple)):
            raw.extend(str(x) for x in v)
        elif v:
            raw.append(str(v))
    return [addr for _, addr in getaddresses(raw) if addr]


def single_address(sender: str) -> bool:
    """One plain address: a reply must go to exactly one recipient."""
    return (isinstance(sender, str) and len(sender) <= 254 and not re.search(r"[,;\s]", sender)
            and bool(_EMAIL_RE.match(sender)))


def _aligned(sender_domain: str, other: str) -> bool:
    other = other.strip().lower().rstrip(".")
    return bool(other) and (other == sender_domain or sender_domain.endswith("." + other)
                            or other.endswith("." + sender_domain))


def email_authenticated(sender: str, meta: Dict[str, Any]) -> bool:
    """SPF pass for an envelope sender in the From address's domain, or a DKIM pass for
    a signing domain aligned with it. A pass for some other domain does not count:
    the reply goes to the From address, so it must be one the sender controls."""
    domain = sender.rsplit("@", 1)[1].lower()
    if str(meta.get("SPF") or "").strip().lower() == "pass":
        envelope_from = meta.get("envelope_from") or ""
        if "@" in envelope_from and _aligned(domain, envelope_from.rsplit("@", 1)[1]):
            return True
    for signer, result in _DKIM_RESULT_RE.findall(str(meta.get("dkim") or "")):
        if result.lower() == "pass" and _aligned(domain, signer):
            return True
    return False


async def _reply(sender: str, subject: str, text: str) -> None:
    from services import channel_outbound

    delivery = await channel_outbound.send_text("email", sender, text, {"subject": subject})
    if not delivery.delivered:
        logger.warning("Public entry email reply not sent: %s", delivery.reason)


async def handle_inbound_email(message: Any) -> Optional[str]:
    """Route an inbound email addressed to a public entry. None when it is not
    addressed to one (the webhook carries on as before); otherwise what happened."""
    meta = message.platform_metadata or {}
    entry = None
    try:
        entry = await find_entry_for_addresses(_addresses(meta.get("to"), meta.get("cc"), meta.get("envelope_to")))
    except EntryUnavailable:
        return "unavailable"
    if entry is None:
        return None
    sender = (message.sender_id or "").strip()
    if not single_address(sender):
        logger.warning("Public entry %r: sender is not a single address; dropped", entry.slug)
        return "rejected"
    if not email_authenticated(sender, meta):
        logger.info("Public entry %r: email without an aligned SPF or DKIM pass; dropped", entry.slug)
        return "unauthenticated"
    subject = _one_line(str(meta.get("subject") or ""))
    try:
        result = await submit(entry.slug, channel="email", text=message.message_text or "", image=None,
                              sender_key=sender, share_opt_in=False,
                              source_message_id=message.external_message_id or None, subject=subject,
                              entry=entry)
    except UnknownEntry:
        return "rejected"
    except PublicInputRejected as e:
        if e.body.get("error") == "too_long" and await _sender_may_get_reply(entry, sender):
            await _reply(sender, subject, f"That message is too long to check here (the limit is "
                                          f"{e.body['limit']} characters). Please send just the suspicious part.")
        return "rejected"
    if result.status == "busy" and result.reason in ("checks_cap", "budget"):
        await _reply(sender, subject, BUSY_REPLY)
    return result.status


async def _sender_may_get_reply(entry: PublicEntry, sender: str) -> bool:
    """A refusal reply counts against the sender's daily limit, so a sender cannot
    turn the entry into an unlimited mailer."""
    per_sender = entry.per_sender_daily
    if per_sender is None:
        return False
    try:
        ok, _ = await daily_counters.bump_if_under(
            entry.tenant_id, f"public:{entry.slug}:sender:{sender_hash(sender)}", Decimal(1), Decimal(per_sender))
        return ok
    except Exception:
        return False
