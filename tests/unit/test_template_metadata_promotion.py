"""A workflow made from a template keeps the template's public entry declaration in
its own metadata column.

Instantiation read ``template.metadata``, but the template there is a response
model with no such attribute, so nothing from the template file's metadata
reached ``workflow_definitions.metadata``.
"""

import inspect

from services import workflow_template_service
from services.workflow_template_service import promoted_template_metadata

DECLARATION = {"slug": "ask", "channels": ["web"], "per_sender_daily": 10}


def test_public_entry_is_promoted_as_a_copy():
    definition = {"nodes": [], "metadata": {"public_entry": DECLARATION, "notes": ["x"], "templateId": "t"}}
    promoted = promoted_template_metadata(definition)
    assert promoted == {"public_entry": DECLARATION}
    promoted["public_entry"]["slug"] = "changed"
    assert definition["metadata"]["public_entry"]["slug"] == "ask"


def test_nothing_to_promote():
    assert promoted_template_metadata({"nodes": []}) == {}
    assert promoted_template_metadata({"metadata": {"public_entry": "ask"}}) == {}
    assert promoted_template_metadata({"metadata": None}) == {}
    assert promoted_template_metadata(None) == {}


def test_both_editions_instantiate_with_the_promoted_metadata():
    community = inspect.getsource(workflow_template_service.WorkflowTemplateService.instantiate_template)
    assert "promoted_template_metadata(template.workflow_definition)" in community
    assert "template.metadata" not in community
