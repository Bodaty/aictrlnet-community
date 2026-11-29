"""publicReply: record the verdict a public entry's page polls and, for email, send it once."""

import logging
from typing import Any, Dict, Optional

from ..base_node import BaseNode

logger = logging.getLogger(__name__)

EMAIL_SUBJECT = "Your Ask the Swarm result"
DISCLAIMER = "We can miss things. If something still feels wrong, check with the sender through a number or site you already trust."


def render_email_text(verdict: Dict[str, Any]) -> str:
    lines = [verdict["headline"], ""]
    reasons = [r.strip() for r in verdict.get("reasons") or [] if isinstance(r, str) and r.strip()]
    lines.extend(f"- {r}" for r in reasons)
    if reasons:
        lines.append("")
    what_to_do = verdict.get("what_to_do")
    if isinstance(what_to_do, str) and what_to_do.strip():
        lines.extend([what_to_do.strip(), ""])
    votes = [v for v in (verdict.get("votes") or {}).values() if isinstance(v, dict)]
    agree = sum(1 for v in votes if v.get("option") == verdict.get("verdict"))
    # An undecided result (no vote chose the verdict, e.g. "verify first" from a split
    # pod, or a stored consensus of 0.0) gets no agreement line: "0 of 4" misleads.
    if votes and agree and verdict.get("consensus") != 0.0:
        lines.extend([f"{agree} of {len(votes)} agents agree.", ""])
    lines.append(DISCLAIMER)
    return "\n".join(lines)


class PublicReplyNode(BaseNode):
    """Records the verdict, then emails it for email submissions. Email delivery is
    at-most-once: the result is recorded first, a retry finds it recorded and sends
    nothing, and a failed send is logged and reported as delivered:false. The web
    result token stays the source of truth."""

    async def execute(self, input_data: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
        from services import public_entry
        from services.channel_outbound import send_text

        tenant_id = context.get("tenant_id")
        submission_id = input_data.get("submission_id")
        if not tenant_id or not submission_id:
            raise ValueError("publicReply needs a tenant and a submission_id in the run input")
        result_key = self.config.parameters.get("result_key")
        verdict = input_data.get(result_key) if isinstance(result_key, str) else None
        valid = isinstance(verdict, dict) and isinstance(verdict.get("verdict"), str) and verdict["verdict"].strip() \
            and isinstance(verdict.get("headline"), str) and verdict["headline"].strip()
        recorded = None
        stored: Optional[Dict[str, Any]] = None
        if valid:
            try:
                stored = await public_entry.record_result(
                    tenant_id, submission_id,
                    verdict=verdict["verdict"], consensus=verdict.get("consensus"),
                    what_to_do=verdict.get("what_to_do") or "", headline=verdict["headline"],
                    votes=verdict.get("votes") or {}, decision_option=verdict.get("decision_option"),
                    extra_reasons=verdict.get("reasons") or [],
                    reused=bool(verdict.get("reused")))
                recorded = stored is not None
            except ValueError as e:
                logger.error("publicReply: verdict for submission %s rejected: %s", submission_id, e)
        if recorded is None:
            await public_entry.mark_failed(tenant_id, submission_id)
            raise ValueError("publicReply: no valid verdict under %r; submission marked failed" % (result_key,))

        out: Dict[str, Any] = {"recorded": recorded, "channel": input_data.get("channel"), "delivered": False}
        if not recorded:
            out["skipped"] = "already_recorded"
            return out
        if input_data.get("channel") == "email":
            reply_to = input_data.get("reply_to")
            if not isinstance(reply_to, str) or not reply_to:
                logger.error("publicReply: email submission %s has no reply_to", submission_id)
                return out
            try:
                delivery = await send_text("email", reply_to, render_email_text(stored), {"subject": EMAIL_SUBJECT})
            except Exception as e:
                logger.error("publicReply: email for submission %s raised: %s", submission_id, e, exc_info=True)
                out["delivery_reason"] = "exception"
                return out
            out["delivered"] = bool(delivery.delivered)
            if not delivery.delivered:
                logger.warning("publicReply: email for submission %s not delivered: %s", submission_id, delivery.reason)
                out["delivery_reason"] = delivery.reason
        return out
