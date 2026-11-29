"""publicEntryReviewSample: the weekly review's rows from a public entry, ids and verdicts only.

Parameters: ``scam_verdicts`` and ``not_scam_verdicts`` (the verdict values a
"yes, it was a scam" or "no, it wasn't" answer contradicts) and ``sample_size``
(default 20). Output ``review``: ``sample``, ``contradicted``, ``checked`` and
``since``; no submission content, sender or reply address.
"""

from typing import Any, Dict

from ..base_node import BaseNode


def _names(value: Any) -> list:
    return [v for v in value if isinstance(v, str) and v] if isinstance(value, list) else []


class PublicEntryReviewSampleNode(BaseNode):
    async def execute(self, input_data: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
        from services.public_entry import REVIEW_SAMPLE_SIZE, review_sample

        tenant_id = context.get("tenant_id")
        if not tenant_id:
            raise ValueError("publicEntryReviewSample needs the run's tenant")
        params = self.config.parameters
        size = params.get("sample_size", REVIEW_SAMPLE_SIZE)
        size = size if isinstance(size, int) and not isinstance(size, bool) and 0 < size <= 200 else REVIEW_SAMPLE_SIZE
        review = await review_sample(tenant_id, scam_verdicts=_names(params.get("scam_verdicts")),
                                     not_scam_verdicts=_names(params.get("not_scam_verdicts")), sample_size=size)
        return {"review": review}
