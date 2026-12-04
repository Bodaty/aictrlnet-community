"""Register every Community adapter class (not instances) with the registry, for discovery.

The app calls this at startup (core/app.py). A process that never runs the app's startup (a script
that drives the scheduler or node executor through `docker exec`, a worker started on its own)
gets it from adapters.registry.ensure_adapter_classes on the registry's first read, so an AI step
never meets an empty registry partway through a run ("No AI adapters available").
"""
import logging

logger = logging.getLogger(__name__)


def register_community_adapter_classes() -> None:
    from adapters.factory import AdapterFactory
    from adapters.models import AdapterCategory
    from adapters.registry import adapter_registry

    available_mappings = AdapterFactory.get_available_adapters()
    logger.info(f"Found {len(available_mappings)} adapter mappings in factory")
    registered_count = 0
    failed_count = 0
    for adapter_type, class_path in available_mappings.items():
        try:
            adapter_class = AdapterFactory._load_adapter_class(class_path)
            category = AdapterFactory._determine_category(adapter_type, {})
            adapter_registry.register_adapter_class(
                adapter_type, adapter_class, category, description=f"{adapter_type} adapter")
            registered_count += 1
            logger.debug(f"Registered adapter class: {adapter_type}")
        except Exception as e:
            failed_count += 1
            logger.warning("Failed to register adapter class %s (%s)", adapter_type, type(e).__name__)
    logger.info(f"Adapter class registration complete: {registered_count} succeeded, {failed_count} failed")

    # The MCP client adapter is not in the database but the MCP protocol needs it.
    try:
        from adapters.implementations.ai.mcp_client_adapter import MCPClientAdapter
        adapter_registry.register_adapter_class(
            "mcp-client", MCPClientAdapter, AdapterCategory.AI, description="MCP Protocol Client Adapter")
        logger.info("Registered MCP client adapter class")
    except Exception as e:
        logger.warning("Failed to register MCP adapter (%s)", type(e).__name__)
