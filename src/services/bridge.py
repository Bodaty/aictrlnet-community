"""Bridge service for system integration."""

from typing import List, Optional, Dict, Any
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func, and_, text
import time
import json
from datetime import datetime

from core.ssrf import pin_outbound_client, validate_outbound_url
from models.community import BridgeConnection, BridgeSync
from core.exceptions import InvalidRequest


def check_outbound(source_type: str, target_type: str, config: Dict[str, Any]) -> None:
    """Every URL a bridge calls must pass the platform's outbound guard (core/ssrf.py).

    Checked when a connection is made and again before every sync, since a host can resolve
    differently later; the requests themselves are also pinned to a checked address.
    """
    config = config or {}
    for kind, side in ((source_type, "source"), (target_type, "target")):
        url = (config.get(side) or {}).get("url")
        if kind == "api" and url:
            validate_outbound_url(url)


class BridgeService:
    """Service for bridge-related operations."""
    
    def __init__(self, db: AsyncSession):
        self.db = db
    
    # Supported bridge types (only types with implemented connectors)
    SUPPORTED_TYPES = {
        "source": ["api", "webhook"],
        "target": ["api"]
    }
    
    async def list_connections(
        self,
        skip: int = 0,
        limit: int = 100,
        status: Optional[str] = None
    ) -> List[BridgeConnection]:
        """List bridge connections."""
        query = select(BridgeConnection)
        
        if status:
            query = query.where(BridgeConnection.status == status)
        
        query = query.order_by(BridgeConnection.created_at.desc()).offset(skip).limit(limit)
        result = await self.db.execute(query)
        return result.scalars().all()
    
    async def get_connection(self, connection_id: str) -> Optional[BridgeConnection]:
        """Get a specific bridge connection."""
        query = select(BridgeConnection).where(BridgeConnection.id == connection_id)
        result = await self.db.execute(query)
        return result.scalar_one_or_none()
    
    async def create_connection(
        self,
        name: str,
        source_type: str,
        target_type: str,
        config: Dict[str, Any],
        metadata: Optional[Dict[str, Any]] = None
    ) -> BridgeConnection:
        """Create a new bridge connection."""
        # Validate types
        if source_type not in self.SUPPORTED_TYPES["source"]:
            raise InvalidRequest(f"Unsupported source type: {source_type}")
        if target_type not in self.SUPPORTED_TYPES["target"]:
            raise InvalidRequest(f"Unsupported target type: {target_type}")
        check_outbound(source_type, target_type, config)

        connection = BridgeConnection(
            name=name,
            source_type=source_type,
            target_type=target_type,
            config=config,
            bridge_metadata=metadata,
            status="active"
        )
        
        self.db.add(connection)
        await self.db.commit()
        await self.db.refresh(connection)
        
        return connection
    
    async def get_connection_status(self, connection_id: str) -> Optional[Dict[str, Any]]:
        """Get bridge connection status."""
        # Get connection
        connection = await self.get_connection(connection_id)
        if not connection:
            return None
        
        # Get latest sync
        sync_query = select(BridgeSync).where(
            BridgeSync.connection_id == connection_id
        ).order_by(BridgeSync.created_at.desc()).limit(1)
        
        sync_result = await self.db.execute(sync_query)
        latest_sync = sync_result.scalar_one_or_none()
        
        # Get sync statistics
        stats_query = select(
            func.count(BridgeSync.id).label("sync_count"),
            func.count(BridgeSync.id).filter(BridgeSync.status == "error").label("error_count")
        ).where(BridgeSync.connection_id == connection_id)
        
        stats_result = await self.db.execute(stats_query)
        stats = stats_result.first()
        
        return {
            "connection_id": connection_id,
            "status": connection.status,
            "last_sync": latest_sync.created_at.isoformat() if latest_sync else None,
            "sync_count": stats.sync_count if stats else 0,
            "error_count": stats.error_count if stats else 0,
            "last_error": latest_sync.error_message if latest_sync and latest_sync.status == "error" else None
        }
    
    async def sync_connection(
        self,
        connection_id: str,
        force: bool = False,
        options: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Synchronize a bridge connection."""
        connection = await self.get_connection(connection_id)
        if not connection:
            raise InvalidRequest(f"Bridge connection '{connection_id}' not found")
        
        if connection.status != "active" and not force:
            raise InvalidRequest(f"Connection is not active (status: {connection.status})")
        check_outbound(connection.source_type, connection.target_type, connection.config)

        start_time = time.time()
        
        # Create sync record
        sync_record = BridgeSync(
            connection_id=connection_id,
            status="running",
            sync_options=options or {},
            started_at=datetime.utcnow()
        )
        
        self.db.add(sync_record)
        await self.db.commit()
        await self.db.refresh(sync_record)
        
        try:
            # Perform the actual sync
            result = await self._perform_sync(connection, options or {})
            
            # Update sync record with success
            sync_record.status = "completed"
            sync_record.completed_at = datetime.utcnow()
            sync_record.items_processed = result["items_processed"]
            sync_record.items_created = result["items_created"]
            sync_record.items_updated = result["items_updated"]
            sync_record.items_failed = result["items_failed"]
            
            await self.db.commit()
            
            duration_ms = int((time.time() - start_time) * 1000)
            
            return {
                "success": True,
                "message": "Sync completed successfully",
                "sync_id": sync_record.id,
                "items_processed": result["items_processed"],
                "items_created": result["items_created"],
                "items_updated": result["items_updated"],
                "items_failed": result["items_failed"],
                "duration_ms": duration_ms
            }
            
        except Exception as e:
            # Update sync record with error
            sync_record.status = "error"
            sync_record.completed_at = datetime.utcnow()
            sync_record.error_message = str(e)
            
            await self.db.commit()
            
            duration_ms = int((time.time() - start_time) * 1000)
            
            return {
                "success": False,
                "message": f"Sync failed: {str(e)}",
                "sync_id": sync_record.id,
                "items_processed": 0,
                "items_created": 0,
                "items_updated": 0,
                "items_failed": 0,
                "duration_ms": duration_ms
            }
    
    async def _perform_sync(
        self,
        connection: BridgeConnection,
        options: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Perform synchronization: read from source, write to target."""
        import httpx

        config = connection.config or {}
        source_config = config.get("source", {})
        target_config = config.get("target", {})

        source_data = await self._read_from_source(
            connection.source_type, source_config, options
        )

        if not source_data:
            return {"items_processed": 0, "items_created": 0, "items_updated": 0, "items_failed": 0}

        return await self._write_to_target(
            connection.target_type, target_config, source_data, options
        )

    async def _read_from_source(
        self, source_type: str, config: Dict[str, Any], options: Dict[str, Any]
    ) -> list:
        """Read data from the source connector."""
        import httpx

        if source_type == "api":
            url = config.get("url")
            if not url:
                raise ValueError("API source requires 'url' in config")
            headers = config.get("headers", {})
            validate_outbound_url(url)
            async with pin_outbound_client(httpx.AsyncClient(timeout=30.0, follow_redirects=False)) as client:
                resp = await client.get(url, headers=headers, params=config.get("params", {}))
                resp.raise_for_status()
                data = resp.json()
                return data if isinstance(data, list) else data.get("items", data.get("data", [data]))

        elif source_type == "webhook":
            return options.get("payload", [])

        else:
            raise ValueError(
                f"Unsupported source type: {source_type}. "
                f"Supported: {', '.join(self.SUPPORTED_TYPES['source'])}"
            )

    async def _write_to_target(
        self, target_type: str, config: Dict[str, Any], data: list, options: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Write data to the target connector."""
        import httpx

        created = 0
        updated = 0
        failed = 0

        if target_type == "api":
            url = config.get("url")
            if not url:
                raise ValueError("API target requires 'url' in config")
            headers = config.get("headers", {})
            validate_outbound_url(url)
            async with pin_outbound_client(httpx.AsyncClient(timeout=30.0, follow_redirects=False)) as client:
                for item in data:
                    try:
                        resp = await client.post(url, json=item, headers=headers)
                        if resp.status_code in (200, 201):
                            created += 1
                        else:
                            failed += 1
                    except Exception:
                        failed += 1

        else:
            raise ValueError(
                f"Unsupported target type: {target_type}. "
                f"Supported: {', '.join(self.SUPPORTED_TYPES['target'])}"
            )

        return {
            "items_processed": len(data),
            "items_created": created,
            "items_updated": updated,
            "items_failed": failed,
        }
    
    async def get_connection_data(
        self,
        connection_id: str,
        skip: int = 0,
        limit: int = 100
    ) -> Dict[str, Any]:
        """Get sync history data from a bridge connection."""
        connection = await self.get_connection(connection_id)
        if not connection:
            raise InvalidRequest(f"Bridge connection '{connection_id}' not found")

        # Query real BridgeSync records for this connection
        total_query = select(func.count(BridgeSync.id)).where(
            BridgeSync.connection_id == connection_id
        )
        total = await self.db.scalar(total_query) or 0

        syncs_query = select(BridgeSync).where(
            BridgeSync.connection_id == connection_id
        ).order_by(BridgeSync.created_at.desc()).offset(skip).limit(limit)

        result = await self.db.execute(syncs_query)
        syncs = result.scalars().all()

        items = []
        for sync in syncs:
            items.append({
                "id": str(sync.id),
                "status": sync.status,
                "started_at": sync.started_at.isoformat() if sync.started_at else None,
                "completed_at": sync.completed_at.isoformat() if sync.completed_at else None,
                "items_processed": sync.items_processed or 0,
                "items_created": sync.items_created or 0,
                "items_updated": sync.items_updated or 0,
                "items_failed": sync.items_failed or 0,
                "error_message": sync.error_message,
                "sync_options": sync.sync_options,
                "created_at": sync.created_at.isoformat() if sync.created_at else None,
            })

        return {
            "items": items,
            "total": total,
            "page": (skip // limit) + 1,
            "limit": limit,
            "connection_id": connection_id,
        }
    
    async def delete_connection(self, connection_id: str) -> bool:
        """Delete a bridge connection."""
        connection = await self.get_connection(connection_id)
        if not connection:
            return False
        
        # Delete related sync records first
        await self.db.execute(
            text("DELETE FROM bridge_syncs WHERE connection_id = :connection_id"),
            {"connection_id": connection_id}
        )
        
        # Delete the connection
        await self.db.delete(connection)
        await self.db.commit()
        
        return True
    
    async def get_supported_types(self) -> Dict[str, List[str]]:
        """Get supported bridge types."""
        return self.SUPPORTED_TYPES
    
    async def get_connection_logs(
        self,
        connection_id: str,
        skip: int = 0,
        limit: int = 50,
        level: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Get logs for a bridge connection derived from sync history."""
        connection = await self.get_connection(connection_id)
        if not connection:
            raise InvalidRequest(f"Bridge connection '{connection_id}' not found")

        # Derive logs from BridgeSync records
        conditions = [BridgeSync.connection_id == connection_id]
        if level == "error":
            conditions.append(BridgeSync.status == "error")
        elif level == "info":
            conditions.append(BridgeSync.status == "completed")

        query = select(BridgeSync).where(
            and_(*conditions)
        ).order_by(BridgeSync.created_at.desc()).offset(skip).limit(limit)

        result = await self.db.execute(query)
        syncs = result.scalars().all()

        logs = []
        for sync in syncs:
            if sync.status == "error":
                log_level = "error"
                message = f"Sync failed: {sync.error_message or 'unknown error'}"
            elif sync.status == "completed":
                log_level = "info"
                message = (
                    f"Sync completed: {sync.items_processed or 0} processed, "
                    f"{sync.items_created or 0} created, "
                    f"{sync.items_updated or 0} updated, "
                    f"{sync.items_failed or 0} failed"
                )
            elif sync.status == "running":
                log_level = "info"
                message = "Sync in progress"
            else:
                log_level = "warning"
                message = f"Sync status: {sync.status}"

            logs.append({
                "timestamp": sync.created_at.isoformat() if sync.created_at else None,
                "level": log_level,
                "message": message,
                "source": "bridge_sync",
                "connection_id": connection_id,
                "sync_id": str(sync.id),
            })

        return logs
    
    async def get_active_sessions(self) -> List[Dict[str, Any]]:
        """Get active bridge sessions."""
        # Get all active connections
        query = select(BridgeConnection).where(BridgeConnection.status == "active")
        result = await self.db.execute(query)
        connections = result.scalars().all()
        
        sessions = []
        for conn in connections:
            # Get last sync info
            sync_query = select(BridgeSync).where(
                BridgeSync.connection_id == conn.id
            ).order_by(BridgeSync.created_at.desc()).limit(1)
            sync_result = await self.db.execute(sync_query)
            last_sync = sync_result.scalar_one_or_none()
            
            session = {
                "session_id": f"session-{conn.id}",
                "connection_id": conn.id,
                "connection_name": conn.name,
                "status": "active" if last_sync and last_sync.status == "completed" else "idle",
                "started_at": conn.created_at.isoformat(),
                "last_activity": last_sync.created_at.isoformat() if last_sync else None,
                "source_type": conn.source_type,
                "target_type": conn.target_type
            }
            sessions.append(session)
        
        return sessions
    
    async def get_metrics(self) -> Dict[str, Any]:
        """Get bridge system metrics."""
        # Get connection counts
        total_query = select(func.count(BridgeConnection.id))
        total_result = await self.db.execute(total_query)
        total_connections = total_result.scalar() or 0
        
        active_query = select(func.count(BridgeConnection.id)).where(
            BridgeConnection.status == "active"
        )
        active_result = await self.db.execute(active_query)
        active_connections = active_result.scalar() or 0
        
        # Get sync metrics
        sync_query = select(func.count(BridgeSync.id))
        sync_result = await self.db.execute(sync_query)
        total_syncs = sync_result.scalar() or 0
        
        successful_query = select(func.count(BridgeSync.id)).where(
            BridgeSync.status == "completed"
        )
        successful_result = await self.db.execute(successful_query)
        successful_syncs = successful_result.scalar() or 0
        
        failed_query = select(func.count(BridgeSync.id)).where(
            BridgeSync.status == "error"
        )
        failed_result = await self.db.execute(failed_query)
        failed_syncs = failed_result.scalar() or 0
        
        # Get last sync time
        last_sync_query = select(BridgeSync.created_at).order_by(
            BridgeSync.created_at.desc()
        ).limit(1)
        last_sync_result = await self.db.execute(last_sync_query)
        last_sync = last_sync_result.scalar_one_or_none()
        
        # Calculate average sync duration from completed syncs
        avg_duration_query = select(
            func.avg(
                func.extract('epoch', BridgeSync.completed_at) -
                func.extract('epoch', BridgeSync.started_at)
            ) * 1000
        ).where(
            and_(
                BridgeSync.status == "completed",
                BridgeSync.completed_at.isnot(None),
                BridgeSync.started_at.isnot(None),
            )
        )
        avg_duration_ms = await self.db.scalar(avg_duration_query)

        return {
            "total_connections": total_connections,
            "active_connections": active_connections,
            "total_syncs": total_syncs,
            "successful_syncs": successful_syncs,
            "failed_syncs": failed_syncs,
            "last_sync_time": last_sync.isoformat() if last_sync else None,
            "average_sync_duration_ms": round(avg_duration_ms, 1) if avg_duration_ms else None,
        }