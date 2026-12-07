"""Service layer for Internal Agent Messaging (IAM)."""

from typing import List, Optional, Dict, Any
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, and_, or_, func, desc, String, true, false
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import selectinload
from datetime import datetime, timedelta
import uuid
import asyncio
import logging

from core.database import bind_session_tenant
from core.tenant_context import writer_tenant
from core.iam_access import IAMCaller
from models.iam import (
    IAMAgent, IAMMessage, IAMSession, IAMEventLog, IAMMetric,
    IAMMessageType, IAMMessageStatus, IAMAgentStatus
)
from schemas.iam import (
    IAMAgentCreate, IAMAgentUpdate, IAMAgentResponse,
    IAMMessageCreate, IAMMessageResponse, IAMMessageFilter,
    IAMSessionCreate, IAMSessionUpdate, IAMSessionResponse,
    IAMFlowData, IAMSystemMetrics, IAMAgentMetrics,
    IAMCommunicationPatterns, IAMErrorLog
)
from core import background_tasks
from core.utc import as_utc, utc_now
from core.exceptions import InvalidRequest

logger = logging.getLogger(__name__)

# Strong references to fire-and-forget delivery tasks. The event loop holds only
# a weak reference, so an unreferenced task can be garbage-collected mid-flight.
_BACKGROUND_TASKS: set = set()


class IAMAgentNotFound(LookupError):
    """An agent the caller may not see or act as: answered exactly like a missing one."""


class IAMService:
    """Service for managing Internal Agent Messaging.

    Rows belong to the session's tenant (row-level security). With a ``caller``
    the service also applies the owner rules (core/iam_access.py): a member
    sees their own agents and the tenant's system agents and acts only as their
    own. Without one it is internal platform code acting for the tenant, which
    sees and acts as every agent in it.
    """
    
    def __init__(self, db: AsyncSession, caller: Optional[IAMCaller] = None):
        self.db = db
        self.caller = caller

    # Visibility
    @property
    def _restricted(self) -> bool:
        return self.caller is not None and not self.caller.sees_all

    def _agent_visible(self):
        """Which agents the caller sees: everything, or their own plus system agents."""
        if not self._restricted:
            return true()
        if not self.caller.user_id:
            return IAMAgent.owner_user_id.is_(None)
        return or_(IAMAgent.owner_user_id.is_(None), IAMAgent.owner_user_id == self.caller.user_id)

    def _visible_agent_ids(self):
        return select(IAMAgent.id).where(self._agent_visible())

    def _message_visible(self):
        """A member sees a message one of their own agents sent or received.

        Not "any agent they can see": every member sees the tenant's system
        agents, and in the shared default tenant that would show each user every
        other user's messages to those agents.
        """
        if not self._restricted:
            return true()
        if not self.caller.user_id:
            return false()
        own = select(IAMAgent.id).where(IAMAgent.owner_user_id == self.caller.user_id)
        return or_(IAMMessage.sender_id.in_(own), IAMMessage.recipient_id.in_(own))

    def _session_visible(self):
        """A member sees sessions one of their own agents started."""
        if not self._restricted:
            return true()
        if not self.caller.user_id:
            return false()
        own = select(IAMAgent.id).where(IAMAgent.owner_user_id == self.caller.user_id)
        return IAMSession.initiator_id.in_(own)

    def _event_visible(self):
        """A member sees events of their own agents and messages, and system agents'
        own events; never a system agent's event about someone else's message."""
        if not self._restricted:
            return true()
        if not self.caller.user_id:
            return false()
        own = select(IAMAgent.id).where(IAMAgent.owner_user_id == self.caller.user_id)
        system = select(IAMAgent.id).where(IAMAgent.owner_user_id.is_(None))
        visible_messages = select(IAMMessage.id).where(self._message_visible())
        return or_(
            IAMEventLog.message_id.in_(visible_messages),
            and_(IAMEventLog.message_id.is_(None),
                 or_(IAMEventLog.agent_id.in_(own), IAMEventLog.agent_id.in_(system))),
        )

    def can_act_as(self, agent: Any) -> bool:
        """Send, heartbeat and update as ``agent``: its owner, a tenant admin or superuser, or the platform."""
        if not self._restricted:
            return True
        owner = getattr(agent, "owner_user_id", None)
        return owner is not None and owner == self.caller.user_id

    async def _name_taken(self, tenant_id: str, owner: Optional[str], name: str) -> bool:
        """Names are unique per owner in a tenant; system agents' per tenant."""
        same_owner = (IAMAgent.owner_user_id == owner) if owner else IAMAgent.owner_user_id.is_(None)
        return bool(await self.db.scalar(
            select(func.count(IAMAgent.id)).where(
                IAMAgent.tenant_id == tenant_id, same_owner, IAMAgent.name == name)
        ))

    async def _visible_agent(self, agent_id: uuid.UUID) -> Optional[IAMAgent]:
        result = await self.db.execute(
            select(IAMAgent).where(IAMAgent.id == agent_id, self._agent_visible())
        )
        return result.scalar_one_or_none()

    async def _actable_agent(self, agent_id: uuid.UUID) -> Optional[IAMAgent]:
        agent = await self._visible_agent(agent_id)
        return agent if agent is not None and self.can_act_as(agent) else None
    
    # Agent management
    async def create_agent(
        self,
        agent_data: IAMAgentCreate,
        *,
        owner_user_id: Optional[str] = None,
        system: bool = False,
    ) -> IAMAgentResponse:
        """Create an IAM agent in the session's tenant.

        A caller's agents are theirs. Platform code names the owner, or creates
        one of the tenant's system agents (``system=True``, no owner).
        """
        if system:
            owner = None
        elif self.caller is not None:
            owner = self.caller.user_id
        else:
            owner = owner_user_id
        if not system and not owner:
            raise InvalidRequest("An IAM agent needs an owner, or must be created as a system agent")

        tenant_id = writer_tenant(self.db)
        if await self._name_taken(tenant_id, owner, agent_data.name):
            raise InvalidRequest("An IAM agent with this name already exists")

        agent = IAMAgent(id=uuid.uuid4(), tenant_id=tenant_id, owner_user_id=owner,
                         **agent_data.model_dump())
        self.db.add(agent)
        
        # Log agent creation
        await self._log_event(
            event_type="agent_created",
            agent_id=agent.id,
            tenant_id=tenant_id,
            event_data={"name": agent.name, "type": agent.agent_type}
        )
        
        try:
            await self.db.commit()
        except IntegrityError:
            await self.db.rollback()
            raise InvalidRequest("An IAM agent with this name already exists")
        await self.db.refresh(agent)
        return IAMAgentResponse.model_validate(agent)
    
    async def get_agent(self, agent_id: uuid.UUID) -> Optional[IAMAgentResponse]:
        """Get an IAM agent by ID, if the caller may see it."""
        agent = await self._visible_agent(agent_id)
        return IAMAgentResponse.model_validate(agent) if agent else None
    
    async def list_agents(
        self,
        agent_type: Optional[str] = None,
        status: Optional[str] = None,
        skip: int = 0,
        limit: int = 100
    ) -> List[IAMAgentResponse]:
        """List the IAM agents the caller may see, with optional filters."""
        query = select(IAMAgent).where(self._agent_visible())
        
        if agent_type:
            query = query.where(IAMAgent.agent_type == agent_type)
        if status:
            query = query.where(IAMAgent.status == status)
        
        query = query.offset(skip).limit(limit)
        result = await self.db.execute(query)
        agents = result.scalars().all()
        
        return [IAMAgentResponse.model_validate(agent) for agent in agents]
    
    async def update_agent(
        self,
        agent_id: uuid.UUID,
        agent_update: IAMAgentUpdate
    ) -> Optional[IAMAgentResponse]:
        """Update an IAM agent the caller may act as."""
        agent = await self._actable_agent(agent_id)
        
        if not agent:
            return None
        
        update_data = agent_update.model_dump(exclude_unset=True)
        if update_data.get("name") and update_data["name"] != agent.name:
            if await self._name_taken(agent.tenant_id, agent.owner_user_id, update_data["name"]):
                raise InvalidRequest("An IAM agent with this name already exists")
        for field, value in update_data.items():
            setattr(agent, field, value)
        
        agent.updated_at = datetime.utcnow()
        
        await self._log_event(
            event_type="agent_updated",
            agent_id=agent_id,
            tenant_id=agent.tenant_id,
            event_data=update_data
        )
        
        await self.db.commit()
        await self.db.refresh(agent)
        return IAMAgentResponse.model_validate(agent)
    
    async def update_agent_heartbeat(self, agent_id: uuid.UUID) -> bool:
        """Update the heartbeat of an agent the caller may act as."""
        agent = await self._actable_agent(agent_id)
        
        if not agent:
            return False
        
        agent.last_heartbeat = datetime.utcnow()
        agent.status = IAMAgentStatus.ACTIVE
        await self.db.commit()
        return True
    
    # Message handling
    async def send_message(
        self,
        sender_id: uuid.UUID,
        message_data: IAMMessageCreate
    ) -> IAMMessageResponse:
        """Send an IAM message as ``sender_id`` to a recipient the caller may see.

        Raises IAMAgentNotFound when the caller may not send as the sender or
        cannot see the recipient, exactly as for agents that do not exist.
        """
        sender = await self._actable_agent(sender_id)
        if sender is None:
            raise IAMAgentNotFound("IAM agent not found")
        if message_data.recipient_id is not None:
            if await self._visible_agent(message_data.recipient_id) is None:
                raise IAMAgentNotFound("IAM agent not found")
        message = IAMMessage(
            id=uuid.uuid4(),
            tenant_id=sender.tenant_id,
            sender_id=sender_id,
            **message_data.model_dump()
        )
        
        # Set expiration if TTL is specified
        if message.ttl_seconds:
            message.expires_at = datetime.utcnow() + timedelta(seconds=message.ttl_seconds)
        
        self.db.add(message)
        
        # Log message creation
        await self._log_event(
            event_type="message_sent",
            agent_id=sender_id,
            message_id=message.id,
            tenant_id=sender.tenant_id,
            event_data={
                "type": message.message_type,
                "recipient": str(message.recipient_id) if message.recipient_id else "broadcast"
            }
        )
        
        await self.db.commit()
        await self.db.refresh(message)
        
        # Process message delivery asynchronously
        _delivery_task = background_tasks.spawn(
            self._process_message_delivery(message.id, message.tenant_id))
        _BACKGROUND_TASKS.add(_delivery_task)
        _delivery_task.add_done_callback(_BACKGROUND_TASKS.discard)
        
        return IAMMessageResponse.model_validate(message)
    
    async def get_messages(
        self,
        filter_params: IAMMessageFilter
    ) -> Dict[str, Any]:
        """Get messages with filtering."""
        query = select(IAMMessage).options(
            selectinload(IAMMessage.sender),
            selectinload(IAMMessage.recipient)
        )
        
        # Apply filters
        conditions = [self._message_visible()]
        if filter_params.source_id:
            conditions.append(IAMMessage.sender_id == filter_params.source_id)
        if filter_params.destination_id:
            conditions.append(IAMMessage.recipient_id == filter_params.destination_id)
        if filter_params.message_type:
            conditions.append(IAMMessage.message_type == filter_params.message_type)
        if filter_params.status:
            conditions.append(IAMMessage.status == filter_params.status)
        if filter_params.correlation_id:
            conditions.append(IAMMessage.correlation_id == filter_params.correlation_id)
        if filter_params.session_id:
            conditions.append(IAMMessage.session_id == filter_params.session_id)
        if filter_params.start_time:
            conditions.append(IAMMessage.created_at >= filter_params.start_time)
        if filter_params.end_time:
            conditions.append(IAMMessage.created_at <= filter_params.end_time)
        
        if conditions:
            query = query.where(and_(*conditions))
        
        # Get total count
        count_query = select(func.count()).select_from(IAMMessage)
        if conditions:
            count_query = count_query.where(and_(*conditions))
        total_result = await self.db.execute(count_query)
        total = total_result.scalar()
        
        # Apply pagination
        query = query.order_by(desc(IAMMessage.created_at))
        query = query.offset(filter_params.offset).limit(filter_params.limit)
        
        result = await self.db.execute(query)
        messages = result.scalars().all()
        
        return {
            "messages": [IAMMessageResponse.model_validate(msg) for msg in messages],
            "total": total,
            "has_more": (filter_params.offset + filter_params.limit) < total
        }
    
    async def get_message_details(self, message_id: uuid.UUID) -> Optional[Dict[str, Any]]:
        """Get detailed information about a message."""
        result = await self.db.execute(
            select(IAMMessage)
            .options(
                selectinload(IAMMessage.sender),
                selectinload(IAMMessage.recipient),
                selectinload(IAMMessage.session)
            )
            .where(IAMMessage.id == message_id, self._message_visible())
        )
        message = result.scalar_one_or_none()
        
        if not message:
            return None
        
        # Get trace data (delivery attempts, etc.)
        trace_result = await self.db.execute(
            select(IAMEventLog)
            .where(IAMEventLog.message_id == message_id)
            .order_by(IAMEventLog.created_at)
        )
        trace_events = trace_result.scalars().all()
        
        trace_data = {
            "hops": [
                {
                    "agent": event.event_data.get("agent", "system"),
                    "action": event.event_type,
                    "timestamp": event.created_at.isoformat()
                }
                for event in trace_events
            ]
        }
        
        response = IAMMessageResponse.model_validate(message).model_dump()
        response.update({
            "trace_data": trace_data,
            "retries": message.retry_count,
            "delivery_attempts": len([e for e in trace_events if e.event_type == "delivery_attempt"])
        })
        
        return response
    
    # Session management
    async def create_session(
        self,
        initiator_id: uuid.UUID,
        session_data: IAMSessionCreate
    ) -> IAMSessionResponse:
        """Create an IAM session initiated by an agent the caller may act as."""
        initiator = await self._actable_agent(initiator_id)
        if initiator is None:
            raise IAMAgentNotFound("IAM agent not found")
        session = IAMSession(
            id=uuid.uuid4(),
            tenant_id=initiator.tenant_id,
            initiator_id=initiator_id,
            **session_data.model_dump()
        )
        self.db.add(session)
        
        await self._log_event(
            event_type="session_created",
            agent_id=initiator_id,
            session_id=session.id,
            tenant_id=initiator.tenant_id,
            event_data={"type": session.session_type}
        )
        
        await self.db.commit()
        await self.db.refresh(session)
        return IAMSessionResponse.model_validate(session)
    
    async def get_session(self, session_id: uuid.UUID) -> Optional[IAMSessionResponse]:
        """Get a session by ID."""
        result = await self.db.execute(
            select(IAMSession)
            .options(selectinload(IAMSession.initiator))
            .where(IAMSession.id == session_id, self._session_visible())
        )
        session = result.scalar_one_or_none()
        return IAMSessionResponse.model_validate(session) if session else None
    
    async def update_session(
        self,
        session_id: uuid.UUID,
        session_update: IAMSessionUpdate
    ) -> Optional[IAMSessionResponse]:
        """Update a session whose initiator the caller may act as."""
        result = await self.db.execute(
            select(IAMSession).where(IAMSession.id == session_id)
        )
        session = result.scalar_one_or_none()
        
        if not session or await self._actable_agent(session.initiator_id) is None:
            return None
        
        update_data = session_update.model_dump(exclude_unset=True)
        for field, value in update_data.items():
            setattr(session, field, value)
        
        session.updated_at = datetime.utcnow()
        
        if update_data.get("is_active") is False:
            session.ended_at = datetime.utcnow()
        
        await self.db.commit()
        await self.db.refresh(session)
        return IAMSessionResponse.model_validate(session)
    
    # Monitoring and metrics
    async def get_flow_data(
        self,
        time_range: str = "1h",
        agent_ids: Optional[List[uuid.UUID]] = None
    ) -> IAMFlowData:
        """Get flow data for visualization."""
        # Parse time range
        time_delta = self._parse_time_range(time_range)
        start_time = datetime.utcnow() - time_delta
        
        # Build query
        query = select(IAMMessage).where(
            IAMMessage.created_at >= start_time, self._message_visible()
        )
        
        if agent_ids:
            query = query.where(
                or_(
                    IAMMessage.sender_id.in_(agent_ids),
                    IAMMessage.recipient_id.in_(agent_ids)
                )
            )
        
        result = await self.db.execute(query)
        messages = result.scalars().all()
        
        # Build flow data
        nodes = {}
        edges = {}
        
        for msg in messages:
            # Add sender node
            if msg.sender_id not in nodes:
                sender = await self.get_agent(msg.sender_id)
                if sender:
                    nodes[str(msg.sender_id)] = {
                        "id": str(msg.sender_id),
                        "type": sender.agent_type,
                        "name": sender.name,
                        "messages_sent": 0,
                        "messages_received": 0
                    }
            
            if str(msg.sender_id) in nodes:
                nodes[str(msg.sender_id)]["messages_sent"] += 1
            
            # Add recipient node if not broadcast
            if msg.recipient_id:
                if msg.recipient_id not in nodes:
                    recipient = await self.get_agent(msg.recipient_id)
                    if recipient:
                        nodes[str(msg.recipient_id)] = {
                            "id": str(msg.recipient_id),
                            "type": recipient.agent_type,
                            "name": recipient.name,
                            "messages_sent": 0,
                            "messages_received": 0
                        }
                
                if str(msg.recipient_id) in nodes:
                    nodes[str(msg.recipient_id)]["messages_received"] += 1
                
                # Add edge
                edge_key = f"{msg.sender_id}->{msg.recipient_id}"
                if edge_key not in edges:
                    edges[edge_key] = {
                        "source": str(msg.sender_id),
                        "target": str(msg.recipient_id),
                        "message_count": 0,
                        "avg_size_bytes": 0
                    }
                edges[edge_key]["message_count"] += 1
        
        return IAMFlowData(
            nodes=list(nodes.values()),
            edges=list(edges.values()),
            metrics={
                "total_messages": len(messages),
                "unique_agents": len(nodes),
                "time_range": time_range
            }
        )
    
    async def get_system_metrics(self) -> IAMSystemMetrics:
        """Get system-wide metrics."""
        # Get basic counts
        visible = self._message_visible()
        total_messages = (await self.db.scalar(select(func.count(IAMMessage.id)).where(visible))) or 0
        active_agents = (await self.db.scalar(
            select(func.count(IAMAgent.id)).where(
                IAMAgent.status == IAMAgentStatus.ACTIVE, self._agent_visible())
        )) or 0

        # Calculate messages per minute (last hour)
        one_hour_ago = datetime.utcnow() - timedelta(hours=1)
        recent_messages = (await self.db.scalar(
            select(func.count(IAMMessage.id)).where(IAMMessage.created_at >= one_hour_ago, visible)
        )) or 0
        messages_per_minute = recent_messages / 60.0 if recent_messages else 0

        # Calculate error rate
        error_messages = (await self.db.scalar(
            select(func.count(IAMMessage.id)).where(IAMMessage.status == IAMMessageStatus.FAILED, visible)
        )) or 0
        error_rate = error_messages / total_messages if total_messages > 0 else 0
        
        # Calculate average message size from actual content
        avg_size_result = await self.db.scalar(
            select(func.avg(func.length(func.cast(IAMMessage.content, String)))).where(visible)
        )
        avg_message_size = int(avg_size_result) if avg_size_result else 0

        # Calculate average response time: avg(delivered_at - created_at) for delivered messages
        avg_response_result = await self.db.scalar(
            select(func.avg(
                func.extract('epoch', IAMMessage.delivered_at) -
                func.extract('epoch', IAMMessage.created_at)
            )).where(
                IAMMessage.delivered_at.isnot(None),
                IAMMessage.status == IAMMessageStatus.DELIVERED,
                visible
            )
        )
        if avg_response_result and avg_response_result > 0:
            avg_response_ms = int(avg_response_result * 1000)
        else:
            avg_response_ms = 0

        # Calculate uptime from earliest agent registration
        earliest_agent = await self.db.scalar(
            select(func.min(IAMAgent.created_at)).where(self._agent_visible())
        )
        if earliest_agent:
            uptime_seconds = int((datetime.utcnow() - earliest_agent).total_seconds())
        else:
            uptime_seconds = 0

        return IAMSystemMetrics(
            total_messages=total_messages,
            messages_per_minute=messages_per_minute,
            active_agents=active_agents,
            avg_message_size_bytes=avg_message_size,
            avg_response_time_ms=avg_response_ms,
            error_rate=error_rate,
            uptime_seconds=uptime_seconds
        )
    
    async def get_agent_metrics(self, agent_id: uuid.UUID) -> Optional[IAMAgentMetrics]:
        """Get metrics for a specific agent."""
        # Check agent exists
        agent = await self.get_agent(agent_id)
        if not agent:
            return None
        
        # Get message counts: only messages the caller may see, so a system
        # agent's numbers never include other members' traffic.
        visible = self._message_visible()
        sent_count = (await self.db.scalar(
            select(func.count(IAMMessage.id)).where(IAMMessage.sender_id == agent_id, visible)
        )) or 0
        received_count = (await self.db.scalar(
            select(func.count(IAMMessage.id)).where(IAMMessage.recipient_id == agent_id, visible)
        )) or 0

        # Get error rate
        error_count = (await self.db.scalar(
            select(func.count(IAMMessage.id)).where(
                and_(
                    IAMMessage.sender_id == agent_id,
                    IAMMessage.status == IAMMessageStatus.FAILED,
                    visible
                )
            )
        )) or 0
        error_rate = error_count / sent_count if sent_count > 0 else 0
        
        # Get last activity
        last_message_result = await self.db.execute(
            select(IAMMessage.created_at)
            .where(
                or_(
                    IAMMessage.sender_id == agent_id,
                    IAMMessage.recipient_id == agent_id
                ),
                visible
            )
            .order_by(desc(IAMMessage.created_at))
            .limit(1)
        )
        last_activity = last_message_result.scalar() or agent.created_at
        
        # Calculate average response time for this agent's sent messages
        avg_response_result = await self.db.scalar(
            select(func.avg(
                func.extract('epoch', IAMMessage.delivered_at) -
                func.extract('epoch', IAMMessage.created_at)
            )).where(
                IAMMessage.sender_id == agent_id,
                IAMMessage.delivered_at.isnot(None),
                IAMMessage.status == IAMMessageStatus.DELIVERED,
                visible
            )
        )
        avg_response_ms = int(avg_response_result * 1000) if avg_response_result and avg_response_result > 0 else 0

        # Calculate health score
        health_score = 1.0 - error_rate
        if agent.status != IAMAgentStatus.ACTIVE:
            health_score *= 0.5

        return IAMAgentMetrics(
            agent_id=agent_id,
            messages_sent=sent_count,
            messages_received=received_count,
            avg_response_time_ms=avg_response_ms,
            error_rate=error_rate,
            last_activity=last_activity,
            health_score=health_score
        )
    
    async def get_communication_patterns(
        self,
        time_range: str = "24h"
    ) -> IAMCommunicationPatterns:
        """Analyze communication patterns."""
        time_delta = self._parse_time_range(time_range)
        start_time = datetime.utcnow() - time_delta
        
        # Get message type distribution
        type_result = await self.db.execute(
            select(
                IAMMessage.message_type,
                func.count(IAMMessage.id).label("count")
            )
            .where(IAMMessage.created_at >= start_time, self._message_visible())
            .group_by(IAMMessage.message_type)
        )
        type_counts = type_result.all()
        
        total_messages = sum(count for _, count in type_counts)
        patterns = [
            {
                "pattern": msg_type.value,
                "frequency": count,
                "percentage": count / total_messages if total_messages > 0 else 0
            }
            for msg_type, count in type_counts
        ]
        
        # Get busiest routes
        route_result = await self.db.execute(
            select(
                IAMMessage.sender_id,
                IAMMessage.recipient_id,
                func.count(IAMMessage.id).label("count")
            )
            .where(
                and_(
                    IAMMessage.created_at >= start_time,
                    IAMMessage.recipient_id.isnot(None),
                    self._message_visible()
                )
            )
            .group_by(IAMMessage.sender_id, IAMMessage.recipient_id)
            .order_by(desc("count"))
            .limit(10)
        )
        route_counts = route_result.all()
        
        # Get agent names for routes
        routes = []
        for sender_id, recipient_id, count in route_counts:
            sender = await self.get_agent(sender_id)
            recipient = await self.get_agent(recipient_id)
            if sender and recipient:
                routes.append({
                    "from_agent": sender.name,
                    "to_agent": recipient.name,
                    "message_count": count
                })
        
        return IAMCommunicationPatterns(
            most_common_patterns=patterns,
            busiest_routes=routes
        )
    
    async def get_error_logs(
        self,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        limit: int = 100
    ) -> List[IAMErrorLog]:
        """Get error logs."""
        query = select(IAMMessage).where(
            IAMMessage.status == IAMMessageStatus.FAILED, self._message_visible()
        )
        
        if start_time:
            query = query.where(IAMMessage.created_at >= start_time)
        if end_time:
            query = query.where(IAMMessage.created_at <= end_time)
        
        query = query.order_by(desc(IAMMessage.created_at)).limit(limit)
        result = await self.db.execute(query)
        failed_messages = result.scalars().all()
        
        error_logs = []
        for msg in failed_messages:
            sender = await self.get_agent(msg.sender_id)
            recipient = await self.get_agent(msg.recipient_id) if msg.recipient_id else None
            
            error_logs.append(IAMErrorLog(
                id=msg.id,
                timestamp=msg.created_at,
                message_id=msg.id,
                error_type="delivery_failure",
                error_message=msg.error_message or "Message delivery failed",
                source_agent=sender.name if sender else str(msg.sender_id),
                destination_agent=recipient.name if recipient else "broadcast",
                severity="error"
            ))
        
        return error_logs
    
    async def get_active_agents(self) -> List[IAMAgentResponse]:
        """Get currently active agents."""
        result = await self.db.execute(
            select(IAMAgent).where(IAMAgent.status == IAMAgentStatus.ACTIVE, self._agent_visible())
        )
        agents = result.scalars().all()
        return [IAMAgentResponse.model_validate(agent) for agent in agents]
    
    # Private methods
    async def _log_event(
        self,
        event_type: str,
        event_data: Dict[str, Any],
        agent_id: Optional[uuid.UUID] = None,
        message_id: Optional[uuid.UUID] = None,
        session_id: Optional[uuid.UUID] = None,
        tenant_id: Optional[str] = None
    ):
        """Log an IAM event in its agent's tenant (the session's, when it has none)."""
        # The event has no relationship to its agent, message or session, so the
        # unit of work could insert it first; write them before it.
        await self.db.flush()
        event = IAMEventLog(
            tenant_id=tenant_id or writer_tenant(self.db),
            event_type=event_type,
            event_data=event_data,
            agent_id=agent_id,
            message_id=message_id,
            session_id=session_id
        )
        self.db.add(event)
    
    async def _process_message_delivery(self, message_id: uuid.UUID, tenant_id: str):
        """Process message delivery: update status, log, and publish event."""
        try:
            from core.database import get_session_maker
            async with get_session_maker()() as session:
                # A fresh session: bind the message's tenant, or RLS shows nothing.
                bind_session_tenant(session, tenant_id)
                result = await session.execute(
                    select(IAMMessage).where(IAMMessage.id == message_id)
                )
                message = result.scalar_one_or_none()

                if not message:
                    return

                # Check if message has expired
                if message.expires_at and as_utc(message.expires_at) < utc_now():
                    message.status = IAMMessageStatus.EXPIRED
                    await session.commit()
                    return

                # Mark as delivered
                message.status = IAMMessageStatus.DELIVERED
                message.delivered_at = datetime.utcnow()

                # Log the delivery event
                event = IAMEventLog(
                    tenant_id=message.tenant_id,
                    event_type="message_delivered",
                    message_id=message_id,
                    agent_id=message.recipient_id,
                    event_data={
                        "delivered_at": message.delivered_at.isoformat(),
                        "sender_id": str(message.sender_id),
                        "message_type": message.message_type.value if hasattr(message.message_type, 'value') else str(message.message_type)
                    }
                )
                session.add(event)
                await session.commit()

                # Publish delivery event for real-time consumers
                try:
                    from core.events import event_bus
                    await event_bus.publish("iam.message_delivered", {
                        "message_id": str(message_id),
                        "sender_id": str(message.sender_id),
                        "recipient_id": str(message.recipient_id) if message.recipient_id else None,
                        "message_type": message.message_type.value if hasattr(message.message_type, 'value') else str(message.message_type),
                        "delivered_at": message.delivered_at.isoformat()
                    })
                except Exception:
                    pass  # Event publishing is best-effort

        except Exception as e:
            logger.error(f"Message delivery processing failed for {message_id}: {e}")
    
    def _parse_time_range(self, time_range: str) -> timedelta:
        """Parse time range string to timedelta."""
        unit = time_range[-1]
        value = int(time_range[:-1])
        
        if unit == "h":
            return timedelta(hours=value)
        elif unit == "d":
            return timedelta(days=value)
        elif unit == "m":
            return timedelta(minutes=value)
        else:
            return timedelta(hours=1)  # Default to 1 hour
    
    async def get_health_status(self) -> Dict[str, Any]:
        """Get IAM system health status."""
        # Get active agents count
        active_agents_result = await self.db.execute(
            select(func.count(IAMAgent.id)).where(
                IAMAgent.status == IAMAgentStatus.ACTIVE, self._agent_visible())
        )
        active_agents = active_agents_result.scalar() or 0
        
        # Get recent message stats
        one_hour_ago = datetime.utcnow() - timedelta(hours=1)
        recent_messages_result = await self.db.execute(
            select(func.count(IAMMessage.id)).where(
                IAMMessage.created_at >= one_hour_ago, self._message_visible())
        )
        recent_messages = recent_messages_result.scalar() or 0
        
        # Get failed messages count
        failed_messages_result = await self.db.execute(
            select(func.count(IAMMessage.id)).where(
                and_(
                    IAMMessage.created_at >= one_hour_ago,
                    IAMMessage.status == IAMMessageStatus.FAILED,
                    self._message_visible()
                )
            )
        )
        failed_messages = failed_messages_result.scalar() or 0
        
        # Calculate error rate
        error_rate = (failed_messages / recent_messages * 100) if recent_messages > 0 else 0
        
        # Determine overall health
        if active_agents == 0:
            health = "critical"
            status_message = "No active agents"
        elif error_rate > 20:
            health = "warning"
            status_message = f"High error rate: {error_rate:.1f}%"
        else:
            health = "healthy"
            status_message = "System operating normally"
        
        return {
            "status": health,
            "message": status_message,
            "metrics": {
                "active_agents": active_agents,
                "messages_last_hour": recent_messages,
                "failed_messages": failed_messages,
                "error_rate": f"{error_rate:.1f}%"
            },
            "timestamp": datetime.utcnow().isoformat()
        }
    
    async def get_events(
        self,
        event_type: Optional[str] = None,
        agent_id: Optional[str] = None,
        skip: int = 0,
        limit: int = 100
    ) -> List[Dict[str, Any]]:
        """Get IAM events."""
        # Query event logs
        query = select(IAMEventLog).where(self._event_visible())
        
        if event_type:
            query = query.where(IAMEventLog.event_type == event_type)
        
        if agent_id:
            query = query.where(IAMEventLog.agent_id == agent_id)
        
        query = query.order_by(desc(IAMEventLog.created_at)).offset(skip).limit(limit)
        result = await self.db.execute(query)
        events = result.scalars().all()
        
        return [
            {
                "id": str(event.id),
                "event_type": event.event_type,
                "agent_id": str(event.agent_id) if event.agent_id else None,
                "session_id": str(event.session_id) if event.session_id else None,
                "message_id": str(event.message_id) if event.message_id else None,
                "event_data": event.event_data,
                "timestamp": event.created_at.isoformat()
            }
            for event in events
        ]
    
    async def discover_agents(self, capabilities: List[str]) -> List[IAMAgentResponse]:
        """Discover agents by capabilities."""
        # Query agents that have all requested capabilities
        query = select(IAMAgent).where(IAMAgent.status == IAMAgentStatus.ACTIVE, self._agent_visible())
        
        # Filter by capabilities using PostgreSQL array operations
        for capability in capabilities:
            query = query.where(IAMAgent.capabilities.contains([capability]))
        
        result = await self.db.execute(query)
        agents = result.scalars().all()
        
        return [IAMAgentResponse.model_validate(agent) for agent in agents]