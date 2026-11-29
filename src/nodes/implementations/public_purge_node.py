"""publicEntryPurge: the scheduled retention step for public entries."""

from typing import Any, Dict

from ..base_node import BaseNode


class PublicEntryPurgeNode(BaseNode):
    async def execute(self, input_data: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
        from services.file_staging import purge_expired_staged_files
        from services.public_entry import purge_public_content

        purged = await purge_public_content()
        files = await purge_expired_staged_files()
        return {"purged": purged, "files": files}
