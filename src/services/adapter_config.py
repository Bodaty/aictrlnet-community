"""Service layer for adapter configuration management."""

import logging
import asyncio
from typing import List, Optional, Tuple, Dict, Any
from datetime import datetime
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, and_, func
from pydantic import UUID4
import time

from models.adapter_config import UserAdapterConfig
from schemas.adapter_config import (
    AdapterConfigCreate,
    AdapterConfigUpdate,
    AdapterConfigTestResponse,
    AdapterConfigBulkTestResponse,
    TestStatus
)
from adapters.registry import adapter_registry
from adapters.models import AdapterConfig, AdapterCategory
from core.crypto import encrypt_data, decrypt_data
from core.ssrf import SSRFError, check_user_destinations


logger = logging.getLogger(__name__)


class AdapterConfigService:
    """Service for managing adapter configurations."""
    
    def __init__(self, db: AsyncSession):
        self.db = db
    
    async def list_user_configs(
        self,
        user_id: str,
        adapter_type: Optional[str] = None,
        enabled_only: bool = False,
        skip: int = 0,
        limit: int = 100
    ) -> Tuple[List[UserAdapterConfig], int]:
        """List adapter configurations for a user."""
        # Build base query
        query = select(UserAdapterConfig).where(
            UserAdapterConfig.user_id == user_id
        )
        
        # Apply filters
        if adapter_type:
            query = query.where(UserAdapterConfig.adapter_type == adapter_type)
        
        if enabled_only:
            query = query.where(UserAdapterConfig.enabled == True)
        
        # Get total count
        count_query = select(func.count()).select_from(query.subquery())
        total = await self.db.scalar(count_query)
        
        # Apply pagination and ordering
        query = query.order_by(UserAdapterConfig.created_at.desc())
        query = query.offset(skip).limit(limit)
        
        # Execute query
        result = await self.db.execute(query)
        configs = result.scalars().all()
        
        return configs, total
    
    async def get_config(
        self,
        config_id: UUID4,
        user_id: str
    ) -> Optional[UserAdapterConfig]:
        """Get a specific adapter configuration."""
        query = select(UserAdapterConfig).where(
            and_(
                UserAdapterConfig.id == config_id,
                UserAdapterConfig.user_id == user_id
            )
        )
        
        result = await self.db.execute(query)
        return result.scalar_one_or_none()
    
    async def create_config(
        self,
        user_id: str,
        config_data: AdapterConfigCreate,
        tenant_id: Optional[str] = None,
    ) -> UserAdapterConfig:
        """Create a new adapter configuration.

        ``tenant_id`` is the tenant the credential belongs to, derived from the
        authenticated user by the endpoint, never client supplied: the caller's
        tenant (default-tenant included), or ``system`` for the platform's shared
        key, which only a superuser saves (the endpoint checks, and writes it on
        an admin session). Under forced row-level security (ac1tn2rl3s4) a row
        with no tenant would be refused.
        """
        # A host the user typed (base_url, instance_url, endpoint, host, ...) must be one
        # the server may reach (core/ssrf.py); raises SSRFError before anything is stored.
        check_user_destinations(config_data.credentials, config_data.settings)

        # Encrypt credentials if provided
        encrypted_credentials = None
        if config_data.credentials:
            encrypted_credentials = encrypt_data(config_data.credentials)

        # Create configuration
        config = UserAdapterConfig(
            user_id=user_id,
            tenant_id=tenant_id,
            adapter_type=config_data.adapter_type,
            name=config_data.name or f"{config_data.adapter_type}_config",
            display_name=config_data.display_name,
            credentials=encrypted_credentials,
            settings=config_data.settings,
            enabled=config_data.enabled,
            test_status="untested"
        )
        
        self.db.add(config)
        await self.db.commit()
        await self.db.refresh(config)
        
        return config
    
    async def update_config(
        self,
        config_id: UUID4,
        user_id: str,
        update_data: AdapterConfigUpdate
    ) -> Optional[UserAdapterConfig]:
        """Update an adapter configuration."""
        # Get existing configuration
        config = await self.get_config(config_id, user_id)
        if not config:
            return None
        
        # Update fields
        if update_data.name is not None:
            config.name = update_data.name
        
        if update_data.display_name is not None:
            config.display_name = update_data.display_name
        
        if update_data.credentials is not None:
            # Merge new credentials with existing ones so partial updates
            # (e.g. only access_token) don't wipe other fields like phone_number_id
            existing_creds = {}
            if config.credentials:
                try:
                    existing_creds = decrypt_data(config.credentials)
                except Exception:
                    pass
            # Only overwrite keys that have non-empty values
            merged = {**existing_creds}
            for key, value in update_data.credentials.items():
                if value not in (None, ""):
                    merged[key] = value
            check_user_destinations(merged, update_data.settings if update_data.settings is not None else config.settings)
            config.credentials = encrypt_data(merged)
            config.test_status = "untested"  # Reset test status
        
        if update_data.settings is not None:
            check_user_destinations(update_data.settings)
            config.settings = update_data.settings
        
        if update_data.enabled is not None:
            config.enabled = update_data.enabled
        
        config.updated_at = datetime.utcnow()
        
        await self.db.commit()
        await self.db.refresh(config)
        
        return config
    
    async def delete_config(
        self,
        config_id: UUID4,
        user_id: str
    ) -> bool:
        """Delete an adapter configuration."""
        config = await self.get_config(config_id, user_id)
        if not config:
            return False
        
        # Deactivate if active
        await self.deactivate_adapter(config)
        
        await self.db.delete(config)
        await self.db.commit()
        
        return True
    
    async def test_config(
        self,
        config: UserAdapterConfig,
        timeout: int = 30
    ) -> AdapterConfigTestResponse:
        """Test an adapter configuration."""
        start_time = time.time()
        
        adapter = None
        try:
            # Decrypt credentials
            credentials = {}
            if config.credentials:
                credentials = decrypt_data(config.credentials)
            # A row saved before hosts were checked is checked before anything is dialled.
            check_user_destinations(credentials, config.settings)

            # Create test adapter instance
            adapter_config = AdapterConfig(
                name=f"test_{config.adapter_type}",
                category=AdapterCategory.AI,  # Will be overridden by adapter
                credentials=credentials,
                custom_config=config.settings or {},
                timeout_seconds=timeout
            )

            # Remove stale test adapter if one exists from a previous failed cleanup
            stale_id = f"test_{config.adapter_type}-{adapter_config.version}"
            await adapter_registry.remove_adapter(stale_id)

            # Try to create and initialize adapter
            adapter = await adapter_registry.create_adapter(
                config.adapter_type,
                adapter_config
            )

            if adapter:
                # Test basic functionality
                if hasattr(adapter, 'health_check'):
                    health = await asyncio.wait_for(
                        adapter.health_check(),
                        timeout=timeout
                    )

                    if health.get('status') in ('healthy', 'ready'):
                        status = TestStatus.SUCCESS
                        message = "Adapter configuration is valid and operational"
                    else:
                        status = TestStatus.FAILED
                        message = f"Health check failed: {health.get('error', 'Unknown error')}"
                else:
                    status = TestStatus.SUCCESS
                    message = "Adapter created successfully"
            else:
                status = TestStatus.FAILED
                message = "Failed to create adapter instance"

        except SSRFError as e:
            status = TestStatus.FAILED
            message = f"Destination not allowed: {e}"
        except asyncio.TimeoutError:
            status = TestStatus.FAILED
            message = f"Test timed out after {timeout} seconds"
        except Exception as e:
            status = TestStatus.FAILED
            message = f"Test failed: {str(e)}"
        finally:
            # Always clean up the test adapter
            if adapter:
                try:
                    await adapter_registry.remove_adapter(adapter.id)
                except Exception:
                    pass
        
        # Update configuration test status
        config.test_status = status.value
        config.test_message = message
        config.last_tested_at = datetime.utcnow()
        await self.db.commit()
        
        duration_ms = int((time.time() - start_time) * 1000)
        
        return AdapterConfigTestResponse(
            status=status,
            message=message,
            tested_at=config.last_tested_at,
            duration_ms=duration_ms
        )
    
    async def test_configs_bulk(
        self,
        configs: List[UserAdapterConfig],
        parallel: bool = True,
        timeout: int = 30
    ) -> AdapterConfigBulkTestResponse:
        """Test multiple adapter configurations."""
        start_time = time.time()
        results = {}
        
        if parallel:
            # Test in parallel
            tasks = []
            for config in configs:
                task = asyncio.create_task(
                    self.test_config(config, timeout)
                )
                tasks.append((str(config.id), task))
            
            for config_id, task in tasks:
                try:
                    result = await task
                    results[config_id] = result
                except Exception as e:
                    results[config_id] = AdapterConfigTestResponse(
                        status=TestStatus.FAILED,
                        message=f"Test failed: {str(e)}",
                        tested_at=datetime.utcnow()
                    )
        else:
            # Test sequentially
            for config in configs:
                try:
                    result = await self.test_config(config, timeout)
                    results[str(config.id)] = result
                except Exception as e:
                    results[str(config.id)] = AdapterConfigTestResponse(
                        status=TestStatus.FAILED,
                        message=f"Test failed: {str(e)}",
                        tested_at=datetime.utcnow()
                    )
        
        # Calculate statistics
        successful = sum(1 for r in results.values() if r.status == TestStatus.SUCCESS)
        failed = sum(1 for r in results.values() if r.status == TestStatus.FAILED)
        duration_ms = int((time.time() - start_time) * 1000)
        
        return AdapterConfigBulkTestResponse(
            results=results,
            total_tested=len(results),
            successful=successful,
            failed=failed,
            duration_ms=duration_ms
        )
    
    async def activate_adapter(
        self,
        config: UserAdapterConfig
    ) -> bool:
        """Activate an adapter by creating a runtime instance."""
        try:
            # Decrypt credentials
            credentials = {}
            if config.credentials:
                credentials = decrypt_data(config.credentials)
            
            # Create adapter configuration
            adapter_config = AdapterConfig(
                name=config.name or config.adapter_type,
                category=AdapterCategory.AI,  # Will be overridden
                credentials=credentials,
                custom_config=config.settings or {}
            )
            
            # Create and initialize adapter: the tenant's own instance, under this configuration's
            # id (a re-activation replaces it, so changed credentials take effect)
            instance_id = str(config.id)
            await adapter_registry.remove_adapter(instance_id, tenant_id=config.tenant_id)
            adapter = await adapter_registry.create_adapter(
                config.adapter_type,
                adapter_config,
                tenant_id=config.tenant_id,
                instance_id=instance_id,
            )
            
            if adapter:
                config.enabled = True
                await self.db.commit()
                return True
            
            return False
            
        except Exception as e:
            logger.error(f"Failed to activate adapter: {e}")
            return False
    
    async def deactivate_adapter(
        self,
        config: UserAdapterConfig
    ) -> bool:
        """Deactivate an adapter by removing its runtime instance."""
        try:
            # Shut down the instance activate_adapter made, if there is one (the tenant's own only)
            await adapter_registry.remove_adapter(str(config.id), tenant_id=config.tenant_id)
            
            config.enabled = False
            await self.db.commit()
            return True
            
        except Exception as e:
            logger.error(f"Failed to deactivate adapter: {e}")
            return False