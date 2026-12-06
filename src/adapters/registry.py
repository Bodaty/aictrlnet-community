"""Adapter registry for managing adapter instances."""

import asyncio
import logging
from typing import Dict, List, Optional, Type, Any
from datetime import datetime

from .base_adapter import BaseAdapter
from .models import AdapterInfo, AdapterCategory, AdapterStatus, AdapterConfig
from events.event_bus import event_bus
from core.error_refs import log_failure


logger = logging.getLogger(__name__)


class AdapterRegistry:
    """Registry for managing adapter instances."""
    
    def __init__(self):
        # Registered adapter classes
        self._adapter_classes: Dict[str, Type[BaseAdapter]] = {}
        self._classes_ensured = False
        
        # Active adapter instances: the platform's own, which every caller may use
        self._adapters: Dict[str, BaseAdapter] = {}

        # Instances built from a tenant's own adapter configuration (its decrypted credentials),
        # by tenant, then by configuration id. They never enter the shared pool above: a reader
        # sees them only for its own tenant (the 'system' tenant's platform keys serve everyone).
        self._tenant_adapters: Dict[str, Dict[str, BaseAdapter]] = {}
        
        # Adapter metadata
        self._adapter_info: Dict[str, AdapterInfo] = {}
        
        # Lock for thread safety
        self._lock = asyncio.Lock()
        
        # Background tasks
        self._health_check_task: Optional[asyncio.Task] = None
    
    def register_adapter_class(
        self,
        name: str,
        adapter_class: Type[BaseAdapter],
        category: AdapterCategory,
        description: Optional[str] = None
    ):
        """Register an adapter class that can be instantiated."""
        if not issubclass(adapter_class, BaseAdapter):
            raise ValueError(f"{adapter_class} must be a subclass of BaseAdapter")
        
        self._adapter_classes[name] = adapter_class
        logger.info(f"Registered adapter class: {name}")
    
    def ensure_adapter_classes(self) -> None:
        """Load the edition's adapter classes once, if nothing has registered any.

        The app registers them at startup. A process that never runs the app's startup (a script
        driving the scheduler or node executor through `docker exec`, a worker started on its own)
        reached an empty registry, so an AI step failed partway through its run with "No AI adapters
        available" (Beast, run 01e6d41b, 4 Dec 2026). Every read goes through here, so those
        processes get the same classes as the app. A registry that already holds classes (the app
        registered them, or a test registered its own) is left as it is.
        """
        if self._classes_ensured:
            return
        self._classes_ensured = True
        if self._adapter_classes:
            return
        try:
            from business_adapters.business_factory import register_adapter_classes
        except ImportError:  # Community: no Business adapters on the path
            from adapters.registration import register_community_adapter_classes as register_adapter_classes
        register_adapter_classes()

    def get_adapter_class(self, name: str) -> Optional[Type[BaseAdapter]]:
        """Get a registered adapter class by name."""
        self.ensure_adapter_classes()
        return self._adapter_classes.get(name)
    
    async def create_adapter(
        self,
        name: str,
        config: AdapterConfig,
        *,
        tenant_id: Optional[str] = None,
        instance_id: Optional[str] = None,
    ) -> BaseAdapter:
        """Create and start an adapter instance.

        With ``tenant_id`` the instance is that tenant's, held under ``instance_id`` (its
        configuration's id) outside the shared pool; without it, a platform instance under
        ``<name>-<version>``."""
        if tenant_id is not None:
            return await self._create_tenant_adapter(name, config, tenant_id, instance_id)
        async with self._lock:
            # Check if adapter class exists
            self.ensure_adapter_classes()
            if name not in self._adapter_classes:
                raise ValueError(f"Unknown adapter class: {name}")
            
            # Check if already instantiated
            adapter_id = f"{config.name}-{config.version}"
            if adapter_id in self._adapters:
                raise ValueError(f"Adapter {adapter_id} already exists")
            
            # Create instance
            adapter_class = self._adapter_classes[name]
            adapter = adapter_class(config)
            
            # Start adapter
            try:
                await adapter.start()
                
                # Store adapter
                self._adapters[adapter_id] = adapter
                self._adapter_info[adapter_id] = adapter.get_info()
                
                # Publish creation event
                await event_bus.publish(
                    "adapter.created",
                    {
                        "adapter_id": adapter_id,
                        "name": config.name,
                        "category": config.category.value,
                        "source_id": "adapter_registry",
                        "source_type": "system"
                    }
                )
                
                return adapter
                
            except Exception as e:
                log_failure(logger, f"create adapter {adapter_id}", e)
                raise
    
    async def _create_tenant_adapter(
        self, name: str, config: AdapterConfig, tenant_id: str, instance_id: Optional[str]
    ) -> BaseAdapter:
        if not instance_id:
            raise ValueError("a tenant's adapter instance needs its configuration id")
        async with self._lock:
            self.ensure_adapter_classes()
            if name not in self._adapter_classes:
                raise ValueError(f"Unknown adapter class: {name}")
            owned = self._tenant_adapters.setdefault(tenant_id, {})
            if instance_id in owned:
                raise ValueError(f"Adapter {instance_id} already exists for this tenant")
            adapter = self._adapter_classes[name](config)
            try:
                await adapter.start()
            except Exception as e:
                log_failure(logger, f"create adapter {instance_id}", e)
                raise
            owned[instance_id] = adapter
            return adapter

    def has_adapter(self, adapter_id: str, *, tenant_id: Optional[str] = None) -> bool:
        """Whether an instance is held: a platform one, or with ``tenant_id`` that tenant's."""
        if tenant_id is not None:
            return adapter_id in self._tenant_adapters.get(tenant_id, {})
        return adapter_id in self._adapters

    def _visible_to(self, tenant_id: Optional[str]) -> List[BaseAdapter]:
        """The platform's instances, platform keys, and the caller's own tenant's; never another tenant's."""
        from core.platform_shared_rows import SYSTEM_TENANT

        visible = list(self._adapters.values())
        visible.extend(self._tenant_adapters.get(SYSTEM_TENANT, {}).values())
        if tenant_id and tenant_id != SYSTEM_TENANT:
            visible.extend(self._tenant_adapters.get(tenant_id, {}).values())
        return visible

    async def get_adapter(self, adapter_id: str) -> Optional[BaseAdapter]:
        """Get an adapter instance by ID."""
        return self._adapters.get(adapter_id)
    
    async def get_adapters_by_category(
        self,
        category: AdapterCategory,
        status: Optional[AdapterStatus] = None
    ) -> List[BaseAdapter]:
        """Get all adapters in a category."""
        adapters = []
        
        for adapter in self._adapters.values():
            if adapter.config.category == category:
                if status is None or adapter.status == status:
                    adapters.append(adapter)
        
        return adapters
    
    async def get_adapters_by_capability(
        self,
        capability: str,
        edition: Optional[str] = None,
        *,
        tenant_id: Optional[str] = None,
    ) -> List[BaseAdapter]:
        """Get adapters that provide a specific capability: the platform's, and with ``tenant_id``
        that tenant's own (never another tenant's)."""
        adapters = []
        
        for adapter in self._visible_to(tenant_id):
            # Check capabilities
            capabilities = {cap.name for cap in adapter.get_capabilities()}
            if capability in capabilities:
                # Check edition
                if edition:
                    edition_hierarchy = ["community", "business", "enterprise"]
                    if edition in edition_hierarchy:
                        adapter_idx = edition_hierarchy.index(adapter.config.required_edition)
                        required_idx = edition_hierarchy.index(edition)
                        if adapter_idx <= required_idx:
                            adapters.append(adapter)
                else:
                    adapters.append(adapter)
        
        return adapters
    
    async def remove_adapter(self, adapter_id: str, *, tenant_id: Optional[str] = None) -> bool:
        """Remove an adapter instance: a platform one, or with ``tenant_id`` only that tenant's."""
        if tenant_id is not None:
            async with self._lock:
                adapter = self._tenant_adapters.get(tenant_id, {}).pop(adapter_id, None)
            if adapter is None:
                return False
            try:
                await adapter.stop()
            except Exception as e:
                log_failure(logger, f"stopping adapter {adapter_id}", e)
            return True
        async with self._lock:
            adapter = self._adapters.get(adapter_id)
            if not adapter:
                return False
            
            # Stop adapter
            try:
                await adapter.stop()
            except Exception as e:
                log_failure(logger, f"stopping adapter {adapter_id}", e)
            
            # Remove from registry
            del self._adapters[adapter_id]
            del self._adapter_info[adapter_id]
            
            # Publish removal event
            await event_bus.publish(
                "adapter.removed",
                {
                    "adapter_id": adapter_id,
                    "source_id": "adapter_registry",
                    "source_type": "system"
                }
            )
            
            return True
    
    async def start_health_checks(self, interval_seconds: int = 60):
        """Start background health check task."""
        if not self._health_check_task:
            self._health_check_task = asyncio.create_task(
                self._health_check_loop(interval_seconds)
            )
            logger.info("Started adapter health checks")
    
    async def stop_health_checks(self):
        """Stop background health check task."""
        if self._health_check_task:
            self._health_check_task.cancel()
            try:
                await self._health_check_task
            except asyncio.CancelledError:
                pass
            self._health_check_task = None
            logger.info("Stopped adapter health checks")
    
    async def _health_check_loop(self, interval_seconds: int):
        """Background task to perform health checks."""
        while True:
            try:
                await asyncio.sleep(interval_seconds)
                await self._perform_health_checks()
            except asyncio.CancelledError:
                break
            except Exception as e:
                log_failure(logger, "health check loop", e)
    
    async def _perform_health_checks(self):
        """Perform health checks on all adapters."""
        tasks = []
        
        for adapter_id, adapter in self._adapters.items():
            task = asyncio.create_task(self._check_adapter_health(adapter_id, adapter))
            tasks.append(task)
        
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
    
    async def _check_adapter_health(self, adapter_id: str, adapter: BaseAdapter):
        """Check health of a single adapter."""
        try:
            health_data = await adapter.health_check()
            
            # Update adapter info
            self._adapter_info[adapter_id] = adapter.get_info()
            self._adapter_info[adapter_id].last_health_check = datetime.utcnow()
            
            # Publish health event if status changed
            if health_data.get("status") == "error":
                await event_bus.publish(
                    "adapter.health_check_failed",
                    {
                        "adapter_id": adapter_id,
                        "error": health_data.get("error")
                    },
                    source_id="adapter_registry",
                    source_type="system"
                )
                
        except Exception as e:
            log_failure(logger, f"Health check for adapter {adapter_id}", e)
    
    async def get_adapter_info(self, adapter_id: str) -> Optional[AdapterInfo]:
        """Get adapter information."""
        adapter = self._adapters.get(adapter_id)
        if adapter:
            return adapter.get_info()
        return self._adapter_info.get(adapter_id)
    
    async def list_adapters(
        self,
        category: Optional[AdapterCategory] = None,
        status: Optional[AdapterStatus] = None,
        edition: Optional[str] = None
    ) -> List[AdapterInfo]:
        """List all registered adapters with filtering."""
        adapters = []
        
        for adapter in self._adapters.values():
            info = adapter.get_info()
            
            # Apply filters
            if category and info.category != category:
                continue
            
            if status and info.status != status:
                continue
            
            if edition:
                edition_hierarchy = ["community", "business", "enterprise"]
                if edition in edition_hierarchy:
                    adapter_idx = edition_hierarchy.index(info.required_edition)
                    required_idx = edition_hierarchy.index(edition)
                    if adapter_idx > required_idx:
                        continue
            
            adapters.append(info)
        
        return adapters
    
    def get_available_adapter_classes(self) -> Dict[str, Type[BaseAdapter]]:
        """Get all registered adapter classes."""
        self.ensure_adapter_classes()
        return self._adapter_classes.copy()
    
    async def shutdown(self):
        """Shutdown all adapters and cleanup."""
        # Stop health checks
        await self.stop_health_checks()
        
        # Stop all adapters
        tasks = []
        for adapter_id in list(self._adapters.keys()):
            task = asyncio.create_task(self.remove_adapter(adapter_id))
            tasks.append(task)
        for tenant_id, owned in list(self._tenant_adapters.items()):
            for adapter_id in list(owned):
                tasks.append(asyncio.create_task(self.remove_adapter(adapter_id, tenant_id=tenant_id)))
        
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        
        logger.info("Adapter registry shutdown complete")
    
    @property
    def adapter_classes(self) -> Dict[str, Type[BaseAdapter]]:
        """Get registered adapter classes."""
        self.ensure_adapter_classes()
        return self._adapter_classes.copy()


# Global adapter registry
adapter_registry = AdapterRegistry()