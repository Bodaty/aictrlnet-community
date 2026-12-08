"""
Enhanced Conversation Manager Service with Knowledge Grounding

Extends the existing conversation manager with system knowledge capabilities.
This enables the intelligent assistant to provide informed, context-aware responses.
"""

import asyncio
import logging
from datetime import datetime
from typing import Optional, List, Dict, Any
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from services.conversation_manager import ConversationManagerService
from services.knowledge.knowledge_retrieval_service import KnowledgeRetrievalService, KnowledgeItem
from services.knowledge.system_manifest_service import get_manifest_service
from services.action_planner import ActionPlanner
from services.progressive_executor import ProgressiveExecutor
from services.pattern_learning_service import PatternLearningService
from services.proactive_assistant import ProactiveAssistant
from services.system_prompt_assembler import SystemPromptAssembler
from schemas.conversation import ConversationResponse, IntentDetectionResponse

logger = logging.getLogger(__name__)

# Module-level singleton — LLMService is stateless (delegates to _AdapterProvider cache)
_llm_service_singleton = None

def _get_llm_service():
    global _llm_service_singleton
    if _llm_service_singleton is None:
        try:
            from llm.service import LLMService
            _llm_service_singleton = LLMService()
            logger.info("[EnhancedConversation] LLM service singleton initialized")
        except ImportError:
            logger.info("[EnhancedConversation] LLM service not available")
    return _llm_service_singleton


def synthesis_messages(messages: List[Dict[str, Any]], tool_calls: List[Any], tool_results: List[Any]) -> List[Dict[str, Any]]:
    """The request that asks the model to put this turn's tool results into words.

    The results go in as text, in a user turn after the conversation, because the synthesis call
    defines no tools: tool_use / tool_result blocks there need matching ids and tool definitions,
    which a call parsed from text doesn't have, and Claude rejects them (the conversation then fell
    back to the model-free summary). Ends with a user turn, as every provider accepts.
    """
    import json as _json

    lines = []
    for call, result in zip(tool_calls, tool_results):
        outcome = result.data if result.success else {"error": result.error}
        lines.append(f"- {call.name} {_json.dumps(call.arguments or {}, default=str)[:500]} -> "
                     f"{_json.dumps(outcome, default=str)[:2000]}")
    return list(messages) + [{
        "role": "user",
        "content": "You ran these tools for my last message. Tell me what happened, using only "
                   "these results:\n" + "\n".join(lines),
    }]


class EnhancedConversationService(ConversationManagerService):
    """
    Extends existing conversation service with system knowledge grounding.
    Maintains backward compatibility while adding intelligent assistance.
    """

    def __init__(self, db: AsyncSession):
        super().__init__(db)
        self.knowledge_service = KnowledgeRetrievalService(db)
        self.manifest_service = None
        self.prompt_assembler = SystemPromptAssembler(db)
        self._knowledge_initialized = False

        # Lazy-initialized services (only used by v4 process_message flow)
        self._action_planner = None
        self._progressive_executor = None
        self._pattern_service = None
        self._proactive_assistant = None

        # Initialize LLM service for intelligent responses (singleton — shared across requests)
        # NOTE: Use _enhanced_llm_service to avoid conflict with ToolAwareConversationService's llm_service property
        self._enhanced_llm_service = _get_llm_service()

    @property
    def action_planner(self):
        if self._action_planner is None:
            self._action_planner = ActionPlanner(self.db)
        return self._action_planner

    @action_planner.setter
    def action_planner(self, value):
        self._action_planner = value

    @property
    def progressive_executor(self):
        if self._progressive_executor is None:
            self._progressive_executor = ProgressiveExecutor(self.db)
        return self._progressive_executor

    @progressive_executor.setter
    def progressive_executor(self, value):
        self._progressive_executor = value

    @property
    def pattern_service(self):
        if self._pattern_service is None:
            self._pattern_service = PatternLearningService(self.db)
        return self._pattern_service

    @pattern_service.setter
    def pattern_service(self, value):
        self._pattern_service = value

    @property
    def proactive_assistant(self):
        if self._proactive_assistant is None:
            self._proactive_assistant = ProactiveAssistant(self.db)
        return self._proactive_assistant

    @proactive_assistant.setter
    def proactive_assistant(self, value):
        self._proactive_assistant = value

    async def initialize_knowledge(self):
        """Initialize knowledge services if not already done."""
        if self._knowledge_initialized:
            return

        await self.knowledge_service.initialize()
        self.manifest_service = await get_manifest_service(self.db)
        self._knowledge_initialized = True
        logger.info("[EnhancedConversation] Knowledge services initialized")

    async def process_message(
        self,
        session_id: UUID,
        content: str,
        user_id: str
    ) -> ConversationResponse:
        """
        Process message with knowledge-grounded responses.
        Overrides parent method to add intelligence.
        """
        # Ensure knowledge is initialized
        await self.initialize_knowledge()

        # Get session with fresh data
        session = await self.get_session(session_id)
        if not session:
            session = await self.create_session(user_id)

        # CRITICAL: Ensure context is loaded properly
        if session.context is None:
            session.context = {}
            logger.warning("[Phase 2] Session context was None, initialized to empty dict")

        logger.info(f"[Phase 2] Processing message - State: {session.state}, Context keys: {list(session.context.keys())}")

        # Store user message
        user_message = await self._store_message(
            session_id=session.id,
            role="user",
            content=content
        )

        # Check if user is confirming an action
        if session.state == "confirming_action":
            # Check for confirmation phrases
            content_lower = content.lower()
            if any(phrase in content_lower for phrase in ['yes', 'proceed', 'confirm', 'go ahead', 'do it', 'ok', 'sure']):
                # Check if action plan exists
                if 'pending_action_plan' in session.context:
                    session.context['action_confirmed'] = True
                    logger.info(f"[Phase 2] User confirmed action with plan: {len(session.context['pending_action_plan'].get('steps', []))} steps")
                else:
                    logger.warning("[Phase 2] No action plan in context during confirmation!")
                    # Try to recreate the action plan if we have intent
                    if session.primary_intent:
                        logger.info(f"[Phase 2] Recreating action plan for: {session.primary_intent}")
                        from schemas.conversation import IntentDetectionResponse
                        intent_result = IntentDetectionResponse(
                            intent=session.primary_intent,
                            confidence=session.intent_confidence or 0.7,
                            entities=session.extracted_params or {}
                        )
                        # Get the original query from the session messages history
                        # The previous message (before "yes") contains the actual request
                        messages = session.messages[-2:] if len(session.messages) > 1 else []
                        original_query = messages[0].content if messages and len(messages) > 1 else content

                        action_plan = await self._create_action_plan(session, intent_result, original_query)
                        if action_plan:
                            session.context['action_confirmed'] = True
                            logger.info("[Phase 2] Recreated action plan successfully")
                    else:
                        logger.error("[Phase 2] Cannot confirm - no action plan and no intent!")

                # Mark context as modified for SQLAlchemy
                from sqlalchemy.orm import attributes
                attributes.flag_modified(session, 'context')
                await self.db.commit()
                await self.db.refresh(session)
                logger.info("[Phase 2] Confirmation processed")
            elif any(phrase in content_lower for phrase in ['no', 'cancel', 'stop', 'abort', 'wait']):
                session.context['action_confirmed'] = False
                session.context['pending_action_plan'] = None  # Clear the plan
                await self.db.commit()  # Persist the cancellation
                logger.info("[Phase 2] User cancelled action")

        # FIX: If action was just confirmed, execute it and return appropriate response
        # This must happen BEFORE generating response from "yes" query
        if session.state == "confirming_action" and session.context.get('action_confirmed'):
            logger.info("[Phase 2] Action confirmed - executing immediately before response generation")

            # Execute the confirmed action
            await self._trigger_action(session)

            # Refresh session to get automation_result
            await self.db.refresh(session)

            # Get automation_result from context
            automation_result = session.context.get('automation_result')

            # Generate response from automation_result instead of template search
            if automation_result:
                response_content = await self._format_automation_result_response(automation_result)
                logger.info("[Phase 2] Generated response from automation_result")
            else:
                # Fallback: action executed but no automation_result
                response_content = "Action completed successfully."
                logger.warning("[Phase 2] No automation_result found after action execution")

            # Store the message with proper response
            assistant_message = await self._store_message(
                session_id=session.id,
                role="assistant",
                content=response_content,
                detected_intent=session.primary_intent or "company_automation",
                intent_confidence=0.95,
                entities={},
                suggested_actions=automation_result.get('actions', []) if automation_result else []
            )

            # Update session state to executing_action
            await self.update_session_state(session.id, "executing_action")

            # Analyze session for patterns after successful action
            try:
                await self.pattern_service.analyze_session(str(session.id))
                logger.info("[Phase 3] Pattern analysis completed")
            except Exception as e:
                logger.warning(f"Pattern analysis failed: {e}")

            return ConversationResponse(
                session_id=session.id,
                message=assistant_message,
                state="executing_action",
                context=session.context,
                quick_actions=automation_result.get('actions', []) if automation_result else [],
                requires_clarification=False,
                clarification_options=[],
                automation_result=automation_result
            )

        # Detect intent with context (uses parent method)
        intent_result = await self._detect_intent_with_context(session, content)

        # NEW: Augment with system knowledge
        knowledge_items = await self.knowledge_service.find_relevant_knowledge(
            query=content,
            context=session.context,
            limit=5
        )

        # Update session with detected intent (use >= instead of >)
        if intent_result.confidence >= 0.6:  # Lower threshold to match state logic
            session.primary_intent = intent_result.intent
            session.intent_confidence = intent_result.confidence
            session.extracted_params = {
                **session.extracted_params,
                **intent_result.entities
            }
            # Persist the session changes
            await self.db.commit()
            logger.info(f"[Phase 2] Intent set: {session.primary_intent} (confidence: {intent_result.confidence})")

        # Generate knowledge-informed response
        response_content = await self._generate_informed_response(
            session=session,
            intent_result=intent_result,
            knowledge_items=knowledge_items,
            user_query=content
        )

        # Get quick actions based on knowledge
        quick_actions = await self._generate_smart_actions(
            session=session,
            intent_result=intent_result,
            knowledge_items=knowledge_items
        )

        # Determine next state
        next_state = await self._determine_smart_state(
            session=session,
            intent_result=intent_result,
            knowledge_items=knowledge_items
        )

        # Handle state-specific actions using Phase 2 services BEFORE storing message
        logger.info(f"[Phase 2] State transition: {session.state} → {next_state}, primary_intent: {session.primary_intent}")

        if next_state == "confirming_action" and session.primary_intent:
            logger.info(f"[Phase 2] Creating action plan for: {session.primary_intent}")
            # When ready to confirm, create the action plan (pass user's query)
            action_plan = await self._create_action_plan(session, intent_result, content)
            if action_plan:
                # Replace knowledge search with action plan when we have one
                response_content = await self._format_action_plan_response(action_plan, content)
                logger.info(f"[Phase 2] Action plan created with {len(action_plan.steps)} steps")
        elif next_state == "confirming_action":
            logger.warning("[Phase 2] Confirming state but no primary_intent set!")

        # Store assistant response with potentially updated content
        assistant_message = await self._store_message(
            session_id=session.id,
            role="assistant",
            content=response_content,
            detected_intent=intent_result.intent,
            intent_confidence=intent_result.confidence,
            entities=intent_result.entities,
            suggested_actions=quick_actions
        )

        # Update session state
        await self.update_session_state(session.id, next_state)

        # Handle execution after state update
        if next_state == "executing_action" and session.primary_intent:
            # Refresh session to get latest context with action plan
            session = await self.get_session(session.id)
            logger.info(f"[Phase 2] Executing action: {session.primary_intent}")
            # Execute the confirmed action
            await self._trigger_action(session)

            # Analyze session for patterns after successful action
            try:
                await self.pattern_service.analyze_session(str(session.id))
                logger.info("[Phase 3] Pattern analysis completed")
            except Exception as e:
                logger.warning(f"Pattern analysis failed: {e}")
        elif next_state == "executing_action":
            logger.warning("[Phase 2] Execution state but no primary_intent!")

        # Check if we should show proactive suggestions (with timeout to prevent blocking)
        suggestions = None
        try:
            async with asyncio.timeout(5.0):  # 5 second timeout to prevent blocking workflow confirmation
                if await self.proactive_assistant.should_show_suggestions(user_id, str(session.id)):
                    raw_suggestions = await self.proactive_assistant.generate_suggestions(
                        user_id, session.context
                    )
                    if raw_suggestions:
                        suggestions = await self.proactive_assistant.format_suggestions_for_ui(raw_suggestions)
                        logger.info(f"[Phase 3] Generated {len(raw_suggestions)} proactive suggestions")
        except asyncio.TimeoutError:
            logger.warning("[Phase 3] Proactive suggestions generation timed out (>5s), continuing without suggestions")
        except Exception as e:
            logger.warning(f"[Phase 3] Failed to generate suggestions: {e}")

        # Extract automation_result from context for rich UX display
        automation_result = session.context.get('automation_result')
        if automation_result:
            logger.info(f"[EnhancedConversationManager] Extracting automation_result for response: {list(automation_result.keys())}")

        response = ConversationResponse(
            session_id=session.id,
            message=assistant_message,
            state=next_state,
            context=session.context,
            quick_actions=quick_actions,
            requires_clarification=next_state == "clarifying_details",
            clarification_options=await self._get_clarification_options(session, intent_result),
            automation_result=automation_result
        )

        # Add suggestions if available
        if suggestions:
            response.proactive_suggestions = suggestions

        return response

    async def _generate_informed_response(
        self,
        session,
        intent_result: IntentDetectionResponse,
        knowledge_items: List[KnowledgeItem],
        user_query: str
    ) -> str:
        """
        Generate response grounded in system knowledge.
        """
        # Handle different intent types with knowledge
        # Map various creation intents to the create action
        creation_intents = ["create", "create_workflow", "create_agent", "form_pod", "automate"]

        if intent_result.intent == "how_to":
            return await self._generate_how_to_response(knowledge_items, user_query)
        elif intent_result.intent == "where_is":
            return await self._generate_navigation_response(knowledge_items, user_query)
        elif intent_result.intent in creation_intents:
            return await self._generate_creation_response(knowledge_items, intent_result)
        elif intent_result.intent == "status":
            return await self._generate_status_response(session)
        elif intent_result.intent in ["capabilities", "get_help"]:
            # Handle both "capabilities" (legacy) and "get_help" (current) intents
            return await self._generate_capabilities_response()
        else:
            # General knowledge-informed response
            return await self._generate_general_response(knowledge_items, user_query, intent_result)

    async def _generate_how_to_response(
        self,
        knowledge_items: List[KnowledgeItem],
        user_query: str
    ) -> str:
        """Generate 'how to' response with step-by-step guidance."""
        if not knowledge_items:
            return "I can help you with that. Could you provide more details about what you'd like to do?"

        # Get the most relevant item
        top_item = knowledge_items[0]

        if top_item.type == "feature":
            feature_data = top_item.data
            capabilities = feature_data.get("capabilities", {})

            response = f"To {user_query.lower().replace('how to', '').strip()}, you can:\n\n"

            # List available methods
            for i, (cap_name, cap_data) in enumerate(capabilities.items(), 1):
                response += f"{i}. **{cap_data.get('description', cap_name)}**\n"
                if cap_data.get('ui_path'):
                    response += f"   - Navigate to: `{cap_data['ui_path']}`\n"
                if cap_data.get('endpoint'):
                    response += f"   - Or use API: `{cap_data['endpoint']}`\n"

            # Add examples if available
            if feature_data.get('example_commands'):
                response += "\nExamples:\n"
                for example in feature_data['example_commands'][:2]:
                    response += f"- {example}\n"

            response += "\nWould you like me to help you with any of these options?"

        elif top_item.type == "template":
            template_data = top_item.data
            response = f"You can use the **{template_data['name']}** template:\n\n"
            response += f"**Description**: {template_data.get('description', 'Workflow template')}\n"
            response += f"**Category**: {template_data.get('category', 'general')}\n"
            response += f"**Complexity**: {template_data.get('complexity', 'simple')}\n\n"
            response += "Would you like me to create a workflow from this template?"

        else:
            # Generic response
            response = f"Based on your query, I found {len(knowledge_items)} relevant options. "
            response += "Here are the top suggestions:\n\n"
            for item in knowledge_items[:3]:
                response += f"- **{item.name}** ({item.type}): {item.data.get('description', '')}\n"

        return response

    async def _generate_navigation_response(
        self,
        knowledge_items: List[KnowledgeItem],
        user_query: str
    ) -> str:
        """Generate navigation response with UI locations."""
        if not knowledge_items:
            return "I'm not sure where that feature is located. Could you provide more details?"

        top_item = knowledge_items[0]

        if top_item.data.get('ui_path'):
            location = top_item.data['ui_path']
            response = f"You can find {top_item.name} at:\n\n"
            response += f"📍 **Location**: `{location}`\n\n"
            response += f"Or I can take you there directly: [Go to {top_item.name}]({location})"
        else:
            response = f"The {top_item.name} feature is accessible through:\n"
            if top_item.data.get('endpoint'):
                response += f"- API: `{top_item.data['endpoint']}`\n"
            response += "\nWould you like more information about this feature?"

        return response

    async def _generate_creation_response(
        self,
        knowledge_items: List[KnowledgeItem],
        intent_result: IntentDetectionResponse
    ) -> str:
        """Generate response for creation intents."""
        target = intent_result.entities.get('target', 'resource')

        # Find relevant templates
        templates = [item for item in knowledge_items if item.type == "template"]
        agents = [item for item in knowledge_items if item.type == "agent"]

        response = f"I'll help you create {target}. "

        if templates:
            response += f"I found {len(templates)} relevant templates:\n\n"
            for template in templates[:3]:
                response += f"- **{template.name}**: {template.data.get('description', '')}\n"
            response += "\nWould you like to use one of these templates, or create from scratch?"
        elif agents:
            response += "I can help you create an agent. Here are some options:\n\n"
            for agent in agents[:3]:
                response += f"- **{agent.name}** ({agent.data.get('type', 'ai')}): "
                response += f"{', '.join(agent.data.get('capabilities', [])[:2])}\n"
            response += "\nWhat type of agent would you like to create?"
        else:
            response += "What specific features would you like to include?"

        return response

    async def _generate_status_response(self, session) -> str:
        """Generate status response about current session/system."""
        capabilities = await self.knowledge_service.get_capabilities_summary()

        response = "**System Status**:\n\n"
        response += "✅ System ready with:\n"
        response += f"- {capabilities['templates']} workflow templates\n"
        response += f"- {capabilities['agents']} pre-configured agents\n"
        response += f"- {capabilities['adapters']} integrations\n"
        response += f"- {capabilities['automation_coverage']} automation coverage\n\n"

        if session.primary_intent:
            response += f"**Current Context**: Working on '{session.primary_intent}'\n"

        response += "\nWhat would you like to work on?"
        return response

    async def _generate_capabilities_response(self) -> str:
        """Generate response about system capabilities."""
        capabilities = await self.knowledge_service.get_capabilities_summary()

        response = "I'm AICtrlNet's intelligent assistant. I can help you with:\n\n"
        response += "**Core Capabilities**:\n"
        response += "🔄 **Workflow Automation** - Create and manage automated workflows\n"
        response += "🤖 **AI Agent Management** - Deploy and orchestrate AI agents\n"
        response += "🔌 **Integrations** - Connect with external systems\n"
        response += "📊 **Monitoring** - Track performance and analytics\n"
        response += "🛡️ **Governance** - Ensure compliance and quality\n\n"

        response += "**Quick Stats**:\n"
        response += f"- {capabilities['templates']} ready-to-use templates\n"
        response += f"- {capabilities['agents']} pre-configured AI agents\n"
        response += f"- {capabilities['adapters']} integrations available\n\n"

        response += "**Example Scenario**:\n"
        response += "💡 *\"I want to automate customer onboarding\"*\n\n"
        response += "I'll help you create a workflow that:\n"
        response += "• Sends personalized welcome emails via SendGrid\n"
        response += "• Creates onboarding tasks in your project management tool\n"
        response += "• Assigns an AI agent to answer initial customer questions\n"
        response += "• Tracks progress and sends automated follow-ups\n"
        response += "• Notifies your team when human intervention is needed\n\n"

        response += "**Try asking me to**:\n"
        response += "- 'Create a workflow for invoice processing'\n"
        response += "- 'Set up customer service automation'\n"
        response += "- 'Show me what needs attention'\n"
        response += "- 'Automate my sales pipeline'"

        return response

    async def _generate_general_response(
        self,
        knowledge_items: List[KnowledgeItem],
        user_query: str,
        intent_result: IntentDetectionResponse
    ) -> str:
        """Generate general knowledge-informed response."""
        if not knowledge_items:
            # Fallback to capabilities overview
            return await self._generate_capabilities_response()

        response = f"Based on your query about '{user_query}', here's what I found:\n\n"

        # Group items by type
        by_type = {}
        for item in knowledge_items:
            if item.type not in by_type:
                by_type[item.type] = []
            by_type[item.type].append(item)

        # Display grouped results - show ALL items (UI can scroll)
        for item_type, items in by_type.items():
            if item_type == "template":
                response += f"**📄 Templates** ({len(items)}):\n"
            elif item_type == "agent":
                response += f"**🤖 Agents** ({len(items)}):\n"
            elif item_type == "feature":
                response += f"**⚡ Features** ({len(items)}):\n"
            else:
                response += f"**🔧 {item_type.title()}s** ({len(items)}):\n"

            # Show ALL items with full descriptions - UI can scroll
            for item in items:
                description = item.data.get('description', 'No description available')
                response += f"- **{item.name}**: {description}\n"

        response += "\nWould you like to explore any of these options?"
        return response

    async def _generate_smart_actions(
        self,
        session,
        intent_result: IntentDetectionResponse,
        knowledge_items: List[KnowledgeItem]
    ) -> List[Dict[str, Any]]:
        """Generate smart quick actions based on context and knowledge."""
        actions = []

        # Get suggestions from knowledge service
        if session.primary_intent:
            suggestions = await self.knowledge_service.suggest_next_actions(
                current_action=session.primary_intent,
                context=session.context
            )
            # Convert to dict format expected by schema
            for s in suggestions[:3]:
                actions.append({
                    "action": s.get('action', s.get('description', '')),
                    "description": s.get('description', ''),
                    "type": s.get('type', 'suggestion')
                })

        # Add knowledge-based actions
        for item in knowledge_items[:2]:
            if item.type == "template":
                actions.append({
                    "action": "use_template",
                    "description": f"Use {item.name} template",
                    "type": "template",
                    "data": {"template_id": item.id, "template_name": item.name}
                })
            elif item.type == "agent":
                actions.append({
                    "action": "deploy_agent",
                    "description": f"Deploy {item.name} agent",
                    "type": "agent",
                    "data": {"agent_id": item.id, "agent_name": item.name}
                })
            elif item.type == "feature":
                actions.append({
                    "action": "explore_feature",
                    "description": f"Explore {item.name}",
                    "type": "feature",
                    "data": {"feature_id": item.id, "feature_name": item.name}
                })

        # Add default smart actions if needed
        if len(actions) < 3:
            defaults = [
                {"action": "show_examples", "description": "Show me examples", "type": "help"},
                {"action": "show_capabilities", "description": "What can you do?", "type": "help"},
                {"action": "guide_me", "description": "Guide me step-by-step", "type": "help"}
            ]
            actions.extend(defaults[:3-len(actions)])

        return actions[:4]  # Limit to 4 actions

    async def _determine_smart_state(
        self,
        session,
        intent_result: IntentDetectionResponse,
        knowledge_items: List[KnowledgeItem]
    ) -> str:
        """Determine next conversation state intelligently based on conversation flow."""
        current_state = session.state

        # Clear action intents that should trigger planning
        action_intents = [
            'create_workflow',
            'create_agent',
            'create_pod',  # Fixed: was 'form_pod'
            'company_automation',  # Company-level automation
            'deploy',
            'execute'
        ]
        is_action_intent = intent_result.intent in action_intents

        # Reasonable confidence threshold (0.6 not 0.8)
        has_sufficient_confidence = intent_result.confidence >= 0.6

        # State transitions based on conversation flow
        if current_state == "greeting":
            if is_action_intent and has_sufficient_confidence:
                # User wants to do something specific
                if intent_result.missing_params:
                    return "clarifying_details"  # Need more info
                else:
                    return "confirming_action"  # Ready to confirm
            elif intent_result.intent:
                return "gathering_intent"  # Have some intent but not actionable
            else:
                return "gathering_intent"  # Still exploring

        elif current_state == "gathering_intent":
            if is_action_intent and has_sufficient_confidence:
                if intent_result.missing_params:
                    return "clarifying_details"
                else:
                    return "confirming_action"  # Ready for action
            else:
                # Don't get stuck forever - move forward after a few tries
                return "gathering_intent"  # But could add counter logic

        elif current_state == "clarifying_details":
            # Check if we now have all required params
            if not intent_result.missing_params:
                return "confirming_action"
            else:
                return "clarifying_details"  # Still gathering params

        elif current_state == "confirming_action":
            # Check if user confirmed
            if session.context.get('action_confirmed', False):
                return "executing_action"
            else:
                return "confirming_action"  # Still waiting for confirmation

        elif current_state == "executing_action":
            return "completed"

        elif current_state == "completed":
            # Reset for new interaction
            return "greeting"

        # Fallback to current state
        return current_state

    async def _trigger_action(self, session):
        """
        Execute the confirmed action plan using Phase 2 ProgressiveExecutor.
        This implements the guided action execution from the spec.
        """
        try:
            # Ensure we have fresh session data
            await self.db.refresh(session)

            # Debug logging
            logger.info(f"[Phase 2] Executing action - State: {session.state}, Intent: {session.primary_intent}")
            logger.info(f"[Phase 2] Context keys: {list(session.context.keys()) if session.context else 'None'}")

            # Handle empty context
            if not session.context:
                logger.error("[Phase 2] Session context is None or empty")
                session.context = {}

            # Get the action plan from session context
            plan_data = session.context.get('pending_action_plan')
            if not plan_data:
                logger.warning("[Phase 2] No action plan in context, attempting fallback")

                # Fallback: Create simple plan from intent
                if session.primary_intent:
                    import uuid
                    logger.info(f"[Phase 2] Creating fallback plan for: {session.primary_intent}")
                    plan_data = {
                        'id': str(uuid.uuid4()),
                        'name': f"Execute {session.primary_intent}",
                        'description': f"Auto-generated plan for {session.primary_intent}",
                        'steps': [{
                            'id': str(uuid.uuid4()),
                            'action': session.primary_intent,
                            'description': f"Execute {session.primary_intent}",
                            'parameters': session.extracted_params or {},
                            'order': 1
                        }]
                    }
                else:
                    logger.error("[Phase 2] No action plan and no intent to fall back on")
                    return

            # Reconstruct the ActionPlan from the stored data
            from services.action_planner import ActionPlan, ActionStep

            action_plan = ActionPlan(
                id=plan_data.get('id', ''),
                name=plan_data.get('name', ''),
                description=plan_data.get('description', ''),
                steps=[ActionStep(**step) for step in plan_data.get('steps', [])]
            )

            logger.info(f"[Phase 2] Executing plan with {len(action_plan.steps)} steps")

            # Execute using ProgressiveExecutor
            # Note: execute_plan expects (plan, context, confirm_callback)
            execution_result = await self.progressive_executor.execute_plan(
                plan=action_plan,
                context=session.context,
                confirm_callback=None  # Already confirmed
            )

            # Store execution result in session
            # ExecutionProgress has 'status' not 'success'
            from services.progressive_executor import ExecutionStatus

            # Extract workflow ID and automation result if created
            workflow_id = None
            automation_result = None
            if execution_result.results:
                for result in execution_result.results:
                    if result.output:
                        # Extract workflow ID
                        if 'workflow_id' in result.output:
                            workflow_id = result.output['workflow_id']
                            logger.info(f"[Phase 2] Workflow created with ID: {workflow_id}")
                        # Extract company automation result for AutomationSummaryCard
                        # Check for new type='automation_complete' FIRST (has rich UI data)
                        if result.output.get('type') == 'automation_complete':
                            automation_result = result.output  # Full result with summary, workflows, agents, etc.
                            logger.info(f"[Phase 2] Automation complete result extracted with rich UI data: {list(automation_result.keys())}")
                        # Also check for legacy type='company_automation'
                        elif result.output.get('type') == 'company_automation':
                            automation_result = result.output
                            logger.info("[Phase 2] Company automation result extracted (legacy)")
                        # Fallback to company_automation sub-dict for backward compatibility
                        elif 'company_automation' in result.output:
                            automation_result = result.output['company_automation']
                            logger.info(f"[Phase 2] Company automation completed (sub-dict): {automation_result.get('organization_id')}")

            session.context['execution_result'] = {
                'success': execution_result.status == ExecutionStatus.COMPLETED,
                'status': execution_result.status,
                'completed_steps': execution_result.completed_steps,
                'failed_steps': execution_result.failed_steps,
                'current_step': execution_result.current_step_index,
                'total_steps': execution_result.total_steps,
                'workflow_id': workflow_id  # Add workflow ID for frontend navigation
            }

            # Add automation_result to context for frontend AutomationSummaryCard
            if automation_result:
                session.context['automation_result'] = automation_result
                logger.info(f"[Phase 2] Added automation_result to context: {list(automation_result.keys())}")

            # CRITICAL: Mark context as modified so SQLAlchemy persists JSON changes
            from sqlalchemy.orm.attributes import flag_modified
            flag_modified(session, 'context')
            await self.db.commit()

            logger.info(f"[Phase 2] Execution status: {execution_result.status}, workflow_id: {workflow_id}")

        except Exception as e:
            logger.error(f"[Phase 2] Error during action execution: {e}")
            import traceback
            logger.error(f"[Phase 2] Traceback: {traceback.format_exc()}")

    def _generate_action_preview(self, action_plan) -> str:
        """Generate a user-friendly preview of the action plan."""
        response = "I'll help you with that. Here's what I'll do:\n\n"

        for i, step in enumerate(action_plan.steps, 1):
            response += f"**Step {i}**: {step.description}\n"
            if step.estimated_duration:
                response += f"   ⏱️ Estimated time: {step.estimated_duration} seconds\n"

        response += f"\n**Total estimated time**: {action_plan.estimated_time_seconds} seconds\n"
        response += "\nWould you like me to proceed with this plan?"

        return response

    async def handle_confirmation(self, session, confirmed: bool):
        """
        Handle user confirmation of action plan and execute progressively if confirmed.
        """
        if not confirmed:
            await self.add_assistant_message(
                session.id,
                "No problem! Feel free to ask me to adjust the plan or try something else."
            )
            await self.update_session_state(session.id, "greeting")
            return

        # Get the action plan from context
        context = session.context or {}
        action_plan_data = context.get("action_plan")

        if not action_plan_data:
            await self.add_assistant_message(
                session.id,
                "I couldn't find the action plan. Let me start over."
            )
            return

        # Execute progressively with the ProgressiveExecutor
        try:
            # Convert plan data back to ActionPlan object
            from services.action_planner import ActionPlan, ActionStep

            action_plan = ActionPlan(
                steps=[ActionStep(**step) for step in action_plan_data["steps"]],
                estimated_time_seconds=action_plan_data["estimated_time"],
                required_resources=action_plan_data.get("required_resources", []),
                potential_issues=action_plan_data.get("potential_issues", [])
            )

            # Execute with progress updates
            progress = await self.progressive_executor.execute_plan(
                plan=action_plan,
                context=context,
                confirm_callback=None  # We already confirmed
            )

            # Report completion
            from services.progressive_executor import ExecutionStatus
            if progress.status == ExecutionStatus.COMPLETED:
                await self.add_assistant_message(
                    session.id,
                    f"✅ Successfully completed all {len(progress.completed_steps)} steps!\n\n" +
                    "Your automation is now active and running."
                )
            elif progress.status == ExecutionStatus.FAILED:
                await self.add_assistant_message(
                    session.id,
                    f"⚠️ Completed {len(progress.completed_steps)} of {len(action_plan.steps)} steps.\n\n" +
                    f"Issue: {progress.error_message}\n\n" +
                    "Would you like me to retry or adjust the remaining steps?"
                )
            else:
                await self.add_assistant_message(
                    session.id,
                    f"❌ Unable to complete the action: {progress.error_message}\n\n" +
                    "Let me try a different approach."
                )

            # Update session state
            new_state = "completed" if progress.status == "completed" else "needs_attention"
            await self.update_session_state(session.id, new_state)

        except Exception as e:
            logger.error(f"Error during progressive execution: {e}")
            await self.add_assistant_message(
                session.id,
                "I encountered an error during execution. Let me try again."
            )

    async def _create_action_plan(self, session, intent_result, user_query=None):
        """
        Create action plan using Phase 2 ActionPlanner.
        Returns the plan and stores it in session context.
        """
        try:
            intent = session.primary_intent or intent_result.intent
            params = session.extracted_params or intent_result.entities
            context = session.context or {}

            # Add user's original query to context for NLP service
            if user_query:
                context['user_query'] = user_query

            # Add user_id to context for LLM model selection
            if session.user_id:
                context['user_id'] = session.user_id

            # LLM Call Optimization: Perform unified initial analysis ONCE at the START
            # This replaces 3 sequential FAST-tier calls with 1 unified call (4-6s savings)
            unified_result = None
            if user_query and intent in ['create_workflow', 'workflow_generation', 'automate', 'create']:
                try:
                    from core.database import get_db
                    from models.user import User

                    # Get user LLM settings for tier-based model selection
                    user_llm_settings = None
                    if session.user_id:
                        async for db in get_db():
                            user = await db.get(User, session.user_id)
                            if user and hasattr(user, 'llm_settings'):
                                user_llm_settings = user.llm_settings
                            break

                    # Perform unified analysis (intent + domain + company context in ONE call)
                    unified_result = await self.action_planner.perform_unified_initial_analysis(
                        user_query=user_query,
                        user_llm_settings=user_llm_settings
                    )

                    # Store unified results in session context for downstream use
                    if unified_result:
                        context['unified_analysis'] = {
                            'intent': unified_result.primary_intent,
                            'intent_confidence': unified_result.intent_confidence,
                            'industry': unified_result.industry,
                            'domain_type': unified_result.domain_type,
                            'domain_confidence': unified_result.domain_confidence,
                            'company_size': unified_result.company_size,
                            'business_type': unified_result.business_type,
                            'automation_needs': unified_result.automation_needs,
                            'specific_processes': unified_result.specific_processes
                        }
                        logger.info(
                            f"[LLM Optimization] Unified analysis results stored in session context - "
                            f"Intent: {unified_result.primary_intent}, Industry: {unified_result.industry}"
                        )
                except Exception as e:
                    logger.warning(f"[LLM Optimization] Unified analysis failed, falling back to sequential: {e}")

            # Create action plan
            action_plan = await self.action_planner.plan_action(
                intent=intent,
                context=context,
                parameters=params
            )

            # Store in session context for confirmation/execution
            # ActionPlan is a dataclass, so we need to convert it manually
            import dataclasses

            plan_dict = dataclasses.asdict(action_plan)

            # Ensure context exists
            if session.context is None:
                session.context = {}

            session.context['pending_action_plan'] = plan_dict

            # CRITICAL: Mark context as modified so SQLAlchemy knows to update it
            from sqlalchemy.orm import attributes
            attributes.flag_modified(session, 'context')

            # Persist the action plan to database
            await self.db.commit()
            await self.db.refresh(session)

            # Verify it was saved
            if 'pending_action_plan' in session.context:
                logger.info(f"[Phase 2] Successfully persisted action plan for {intent} with {len(action_plan.steps)} steps")
            else:
                logger.error("[Phase 2] Failed to persist action plan!")
            return action_plan

        except Exception as e:
            logger.error(f"[Phase 2] Failed to create action plan: {e}")
            import traceback
            logger.error(f"[Phase 2] Traceback: {traceback.format_exc()}")
            return None

    async def _format_action_confirmation(self, action_plan, current_response):
        """
        Format the action plan for user confirmation.
        Adds preview of what will be done.
        """
        confirmation = "\n\n**📋 Action Plan Ready**\n"
        confirmation += f"Name: {action_plan.name}\n"
        if action_plan.description:
            confirmation += f"Description: {action_plan.description}\n"
        confirmation += f"Steps to execute ({len(action_plan.steps)}):\n"

        for i, step in enumerate(action_plan.steps, 1):
            confirmation += f"  {i}. {step.name}: {step.description}\n"

        if hasattr(action_plan, 'estimated_time_seconds') and action_plan.estimated_time_seconds:
            confirmation += f"\nEstimated time: {action_plan.estimated_time_seconds} seconds\n"

        confirmation += "\n**Confirm to proceed?** (yes/no)"

        return current_response + confirmation

    async def _format_action_plan_response(self, action_plan, user_query):
        """
        Format a clean, user-friendly action plan response.
        """
        # Use LLM to intelligently rephrase the user's request
        response_intro = await self._generate_intelligent_response_intro(user_query)
        response = f"{response_intro}\n\n"

        # Present the action plan clearly
        response += "**Here's what I'll do:**\n\n"

        # Format steps with proper descriptions
        for i, step in enumerate(action_plan.steps, 1):
            step_name = step.name.replace('_', ' ').title()

            # Provide meaningful step descriptions based on step type
            if hasattr(step, 'type'):
                if step.type == 'CREATE_RESOURCE':
                    if 'customer' in user_query.lower() or 'service' in user_query.lower():
                        response += f"**Step {i}:** Set up Customer Service System\n"
                        response += "   • Create support ticket routing workflow\n"
                        response += "   • Configure auto-response templates\n"
                        response += "   • Set up escalation rules\n\n"
                    else:
                        response += f"**Step {i}:** {step_name}\n"
                        response += "   • Initialize workflow components\n\n"
                elif step.type == 'CONFIGURE':
                    response += f"**Step {i}:** Configure Integrations\n"
                    if 'email' in user_query.lower():
                        response += "   • Connect email service provider\n"
                    if 'slack' in user_query.lower():
                        response += "   • Set up Slack workspace connection\n"
                        response += "   • Configure notification channels\n"
                    response += "\n"
                elif step.type == 'CONNECT':
                    response += f"**Step {i}:** Connect Services\n"
                    response += "   • Establish API connections\n"
                    response += "   • Verify authentication\n\n"
                elif step.type == 'ENABLE_FEATURE':
                    response += f"**Step {i}:** Enable Features\n"
                    response += "   • Activate automation rules\n"
                    response += "   • Start monitoring\n\n"
                elif step.type == 'VALIDATE':
                    response += f"**Step {i}:** Validate Setup\n"
                    response += "   • Test connections\n"
                    response += "   • Verify workflow triggers\n\n"
                else:
                    response += f"**Step {i}:** {step_name}\n"
                    if step.description:
                        response += f"   • {step.description}\n\n"
                    else:
                        response += "   • Configure and initialize\n\n"
            else:
                # Fallback for simple steps
                if 'workflow' in step_name.lower():
                    response += f"**Step {i}:** Create Customer Service Workflow\n"
                    response += "   • Design workflow structure\n"
                    response += "   • Set up triggers and actions\n"
                    response += "   • Configure routing rules\n\n"
                else:
                    response += f"**Step {i}:** {step_name}\n\n"

        # Add any warnings or requirements
        if hasattr(action_plan, 'required_resources') and action_plan.required_resources:
            response += "**Requirements:**\n"
            for resource in action_plan.required_resources:
                # Handle both dict and object formats
                status = resource.get('status') if isinstance(resource, dict) else getattr(resource, 'status', None)
                name = resource.get('name') if isinstance(resource, dict) else getattr(resource, 'name', 'Unknown')
                if status == 'required':
                    response += f"   ⚠️ {name.replace('_', ' ').title()}\n"

        # Time estimate in human-friendly format
        if hasattr(action_plan, 'estimated_time_seconds') and action_plan.estimated_time_seconds:
            time_est = action_plan.estimated_time_seconds
            if time_est < 60:
                response += f"\n⏱️ **Estimated time:** {time_est} seconds\n"
            else:
                minutes = time_est // 60
                response += f"\n⏱️ **Estimated time:** About {minutes} minute{'s' if minutes > 1 else ''}\n"

        response += "\n**Ready to proceed?** Just say 'yes' to start, or let me know if you'd like to modify anything."

        return response

    async def _format_automation_result_response(self, automation_result: dict) -> str:
        """
        Format a user-friendly response from automation_result after action execution.
        This is called when user confirms with 'yes' and action completes.
        """
        company_name = automation_result.get('company_name', 'Your company')
        industry = automation_result.get('industry', 'your industry')
        summary = automation_result.get('summary', {})

        workflows_created = summary.get('workflows_created', 0)
        agents_assigned = summary.get('agents_assigned', 0)
        pods_created = summary.get('pods_created', 0)
        automation_level = summary.get('automation_level', 0)

        response = f"**Automation setup complete for {company_name}!**\n\n"
        response += f"**Industry:** {industry.title()}\n\n"

        response += "**Summary:**\n"
        response += f"• {workflows_created} workflows created\n"
        response += f"• {agents_assigned} AI agents assigned\n"
        response += f"• {pods_created} pods created\n"
        response += f"• {automation_level}% automation level\n\n"

        # List workflows
        workflows = automation_result.get('workflows', [])
        if workflows:
            response += "**Workflows Created:**\n"
            for wf in workflows[:5]:  # Show first 5
                wf_name = wf.get('name', 'Unknown').replace('_', ' ').title()
                response += f"• {wf_name}\n"
            if len(workflows) > 5:
                response += f"• ... and {len(workflows) - 5} more\n"
            response += "\n"

        # List key agents
        agents = automation_result.get('agents', [])
        if agents:
            response += "**Key Agents:**\n"
            for agent in agents[:5]:  # Show first 5
                agent_name = agent.get('name', 'Unknown')
                response += f"• {agent_name}\n"
            if len(agents) > 5:
                response += f"• ... and {len(agents) - 5} more\n"
            response += "\n"

        # Add next steps from company_automation if available
        company_automation = automation_result.get('company_automation', {})
        next_steps = company_automation.get('next_steps', [])
        if next_steps:
            response += "**Next Steps:**\n"
            for step in next_steps[:3]:
                response += f"• {step}\n"
            response += "\n"

        response += "Use the navigation buttons below to explore your new automation setup."

        return response

    async def _generate_intelligent_response_intro(self, user_query: str) -> str:
        """
        Generate an intelligent, grammatically correct response introduction
        using LLM to understand and rephrase the user's request.
        """
        if self._enhanced_llm_service:
            try:
                # Use LLM to generate a natural response intro
                prompt = f"""Given this user request: "{user_query}"

Generate a brief, professional response introduction that:
1. Acknowledges what the user wants to do
2. Uses proper grammar
3. Is conversational but professional
4. Ends with a period

Examples:
- User: "I want to automate customer onboarding"
  Response: "I'll help you automate customer onboarding."

- User: "generate a email marketing workflow"
  Response: "I'll create an email marketing workflow for you."

- User: "I need to set up invoice processing"
  Response: "I'll help you set up invoice processing."

Now generate a response for: "{user_query}"
Response (just the sentence, no quotes):"""

                llm_response = await self._enhanced_llm_service.generate(
                    prompt=prompt,
                    task_type="response_formatting",
                    temperature=0.3,
                    max_tokens=50,
                    org_settings=await self._get_org_llm_settings()
                )

                if llm_response and llm_response.text:
                    response_intro = llm_response.text.strip()
                    # Ensure it ends with period
                    if response_intro and not response_intro.endswith('.'):
                        response_intro += '.'
                    logger.debug(f"[LLM Response] Generated intro: {response_intro}")
                    return response_intro
            except Exception as e:
                logger.warning(f"[LLM Response] Failed to generate intro: {e}")

        # Fallback to simple but grammatically correct string manipulation
        action_phrase = user_query.lower().strip()

        # Remove common prefixes
        prefixes = ["i want to ", "i need to ", "i'd like to ", "help me ", "please "]
        for prefix in prefixes:
            if action_phrase.startswith(prefix):
                action_phrase = action_phrase[len(prefix):]
                break

        # Handle "generate" requests specially
        if action_phrase.startswith("generate "):
            action_phrase = action_phrase.replace("generate ", "create ")

        return f"I'll help you {action_phrase}."

    def _strip_json_from_response(self, text: str) -> str:
        """Remove any raw JSON blocks and common LLM artifacts from the response.

        Cleans up:
        - JSON code blocks
        - Raw JSON objects with "action"/"message" keys (extract message)
        - Tool documentation/schemas
        - Role labels like "Assistant:"
        - Excessive formatting
        """
        import re
        import json

        if not text:
            return text

        cleaned = text

        # Pattern 0: Extract message from JSON wrapper
        try:
            if cleaned.strip().startswith('{') and cleaned.strip().endswith('}'):
                parsed = json.loads(cleaned.strip())
                if isinstance(parsed, dict):
                    if 'message' in parsed:
                        cleaned = parsed['message']
                    elif 'execution_plan' in parsed:
                        cleaned = "Happy to help with that! I need a few quick details:\n1. What's the matter/workflow name?\n2. How many documents approximately?\n3. What type of processing?"
                    elif 'query' in parsed:
                        cleaned = f"I can help you with {parsed.get('action', 'that')}. What specific details would you like?"
        except (json.JSONDecodeError, TypeError):
            pass

        # Pattern 1: Remove JSON code blocks
        code_block_pattern = r'```(?:json)?\s*\{[^`]*\}\s*```'
        cleaned = re.sub(code_block_pattern, '', cleaned, flags=re.DOTALL)

        # Pattern 2: Remove raw JSON at the start
        start_json_pattern = r'^\s*\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}\s*'
        match = re.match(start_json_pattern, cleaned, re.DOTALL)
        if match:
            cleaned = cleaned[match.end():]

        # Pattern 3: Remove "Available Tools:" sections
        available_tools_pattern = r'\*\*Available Tools:\*\*.*$'
        cleaned = re.sub(available_tools_pattern, '', cleaned, flags=re.DOTALL | re.IGNORECASE)

        # Pattern 4: Remove tool documentation blocks
        tool_doc_pattern = r'Tool:\s*\w+.*?(?=\n\n|\Z)'
        cleaned = re.sub(tool_doc_pattern, '', cleaned, flags=re.DOTALL | re.IGNORECASE)

        # Pattern 5: Remove role labels at the start
        role_label_pattern = r'^\*?\*?(?:Assistant|User|System):\*?\*?\s*'
        cleaned = re.sub(role_label_pattern, '', cleaned, flags=re.IGNORECASE)

        # Pattern 6: Remove sentences about recommending/using tools
        tool_recommend_pattern = r'(?:To|I recommend|I\'ll use|Using)\s+(?:set up|create|use)?\s*.*?(?:tool|the `\w+`)\.\s*'
        cleaned = re.sub(tool_recommend_pattern, '', cleaned, flags=re.IGNORECASE)

        # Pattern 7: Remove "Please let me know if you'd like to use any other tool" type phrases
        tool_offer_pattern = r'Please let me know if you\'?d? like to use any (?:other )?tool.*?\.?\s*'
        cleaned = re.sub(tool_offer_pattern, '', cleaned, flags=re.IGNORECASE)

        # Pattern 8: Remove parameter schema blocks
        param_schema_pattern = r'Parameters:\s*\n(?:\s*-\s*\w+:.*\n?)+'
        cleaned = re.sub(param_schema_pattern, '', cleaned, flags=re.IGNORECASE)

        # Clean up excessive newlines and whitespace
        cleaned = re.sub(r'\n{3,}', '\n\n', cleaned)
        cleaned = re.sub(r'[ \t]+\n', '\n', cleaned)
        cleaned = cleaned.strip()

        return cleaned if cleaned else text

    # =========================================================================
    # Tool pruning for Ollama compatibility
    # =========================================================================

    @staticmethod
    def _is_always_include(tool) -> bool:
        """Discovery-class tools ride on every non-chat turn (spec §7.6)."""
        from services.tool_classes import DISCOVERY, DISCOVERY_TOOLS
        return getattr(tool, "tool_class", None) == DISCOVERY or tool.name in DISCOVERY_TOOLS

    # Intent → tool-category bias. Phase 2 of the conversation flow classifies
    # the user message as one of the 3 intents in action_planner.py:35
    # (workflow_generation | question | clarification) and stores it as
    # session.primary_intent. _prune_tools uses this to bias selection toward
    # tools whose category matches the intent's mapped set, before the
    # keyword-overlap scoring kicks in. This lets vague messages
    # ("Tell me more about your capabilities") classify as 'question' →
    # narrow tool set → fast Ollama response, instead of dumping 32 random
    # tools on the model.
    _INTENT_CATEGORY_BIAS = {
        # Workflow generation: prefer workflow-building, automation, scheduling,
        # template, and task-management tools. Approval tools too — workflows
        # often need approval gates.
        "workflow_generation": {
            "workflow", "automation", "clinical_workflow", "scheduling",
            "task_management", "template", "approval",
        },
        # Question: usually informational. No category bias — pure keyword
        # overlap + the score-floor safety net handles the "no good match"
        # case (returns just always-include set for plain chat).
        "question": set(),
        # Clarification: user is mid-thought. Don't tempt the LLM with action
        # tools; it should help the user finish stating their request.
        "clarification": set(),
    }
    _CLARIFICATION_INTENTS = {"clarification"}

    # Per-provider tool caps — keep native tool-calling reliable.
    # Ollama degrades past ~35 tools (empirically). OpenAI/Anthropic handle
    # significantly more; leave headroom below their docs limits.
    # Values tuned for the native tool_calls API, not text-fallback parsing.
    _ADAPTER_TOOL_CAPS = {
        "ollama": 32,
        "openai": 64,
        "azure_openai": 64,
        "anthropic": 64,
        "bedrock": 48,  # Claude on Bedrock; slightly conservative
        "gemini": 48,
        "vertex_ai": 48,
        "cohere": 32,
        "deepseek": 32,
        "dashscope": 32,
        # Measured 2026-10-01 on Beast (Gemma-4 26B-A4B AWQ): 64 tools, 1.3 s
        # cold round, correct tool chosen; spec §7.2 `max_tools`.
        "vllm": 64,
    }
    _DEFAULT_TOOL_CAP = 32  # Safe default if provider unknown

    # Clarification loop threshold: if top score is below floor AND gap to #2
    # is narrow, the pruner's keyword match is genuinely ambiguous — short-
    # circuit with a user-facing clarification instead of guessing.
    _AMBIGUITY_SCORE_FLOOR = 4
    _AMBIGUITY_MAX_GAP = 2

    @classmethod
    def _max_tools_for_adapter(cls, adapter: Optional[str]) -> int:
        """Resolve the tool cap for the adapter being used.

        Falls back to the conservative default when the adapter is unknown
        (new providers, test envs, etc.).
        """
        if not adapter:
            return cls._DEFAULT_TOOL_CAP
        return cls._ADAPTER_TOOL_CAPS.get(adapter.lower(), cls._DEFAULT_TOOL_CAP)

    @classmethod
    def _agent_tool_cap(cls, provider: Optional[str]) -> int:
        """Tools offered in one agent round: the provider's class budget
        (spec §7.2 `max_tools`), lowered by its reliability cap."""
        from services.conversation_budgets import budgets_for

        return min(cls._max_tools_for_adapter(provider), budgets_for(provider or "").max_tools)

    async def _resolve_turn_provider(self, task_type: str, user_settings, org_settings) -> Optional[str]:
        """Provider of the model generation will pick for this turn (spec §7.1).

        Asks the engine's own selector — same precedence and the same
        availability check as the rounds — so the budget class matches the
        model that serves the turn. A provider change mid-turn is recorded as
        `fallback_from` when the rounds report their model. None when it cannot
        be resolved (the environment default then stands).
        """
        try:
            from llm.model_selection import get_provider_from_model
            from llm.models import LLMRequest

            engine = self._enhanced_llm_service.generation_engine
            model, _tier = await engine._select_model(LLMRequest(
                prompt="", task_type=task_type, user_settings=user_settings, org_settings=org_settings,
            ))
            return get_provider_from_model(model).value
        except Exception as e:
            logger.debug(f"[turn] could not resolve the turn's provider: {e}")
            return None

    async def _dispatch_tool(self, tool_dispatcher, trace, tool_name: str, arguments, user_id: str,
                             context, offered_names, session_id):
        """Run one tool call of a turn. Returns (ToolResult, started_job).

        Order (spec §7.3): R3 refusal of a tool the turn did not offer; then a
        long-running tool starts a background job when jobs are on (R2, T5) —
        never in dry-run, where the call is simulated inline; anything else
        runs inline under its deadline (`invoke_guarded`).
        """
        from services import conversation_jobs
        from services.tool_dispatcher import clean_workflow_name, missing_workflow_name, refuse_unoffered

        refused = refuse_unoffered(tool_name, offered_names)
        if refused:
            return refused, False
        tool = tool_dispatcher.tool_definition(tool_name)
        if (tool is not None and tool.tool_class == "long_running" and conversation_jobs.enabled()
                and not (context or {}).get("is_dry_run")):
            if tool_name == "create_workflow":
                # Ask for a real name now, not minutes later from inside the job.
                missing = missing_workflow_name(clean_workflow_name((arguments or {}).get("name", "")))
                if missing:
                    return missing, False
            result = await conversation_jobs.start(
                tool_dispatcher, tool_name, arguments or {}, user_id, context, session_id,
            )
            if result.data and result.data.get("job_id"):
                trace.job_ids.append(result.data["job_id"])
            return result, True
        result = await tool_dispatcher.invoke_guarded(
            tool_name=tool_name, arguments=arguments, user_id=user_id, context=context,
            timeout_s=trace.tool_timeout_s(tool),
        )
        return result, False

    @staticmethod
    def _job_started_answer(result, held_back: int = 0) -> str:
        """The deterministic answer when a turn started a background job (no model claims it is done).

        `held_back`: further tool calls in the same response that were not run —
        they may depend on what the job builds, so the user is told to ask again.
        """
        data = result.data or {}
        answer = (f"{data.get('message', 'Started that in the background.')} It usually takes a few minutes — "
                  "the card below updates when it's ready, and you can keep chatting meanwhile.")
        if held_back:
            answer += (" I held back the other step(s) you asked for until it finishes — "
                       "ask me again once the card says it's done.")
        return answer

    @staticmethod
    def _dependents_after_create(tool_name: str, result, later) -> List[str]:
        """After a successful create, the later calls in the same batch that may
        target it — written before its id existed (1 Oct matrix: schedule_workflow
        after create_workflow failed on 5 of 5 Vertex write turns). Further creates
        are independent ("create six tasks") and keep running."""
        creates = ("create_", "instantiate_")
        if not (result.success and tool_name.startswith(creates)):
            return []
        return [tc.name for tc in later if not tc.name.startswith(creates)]

    @staticmethod
    def _held_after_create_note(held: List[str]) -> str:
        steps = ", ".join(name.replace("_", " ") for name in held)
        return (f"I held back the next step(s) ({steps}) because they depend on what I just created — "
                "ask me again and I'll do them with it.")

    async def _harvest_finished_jobs(self, session) -> None:
        """Fold background jobs that finished since the last turn into the session (T5).

        Jobs never write the session themselves (that would race this turn's
        own write of the same JSON column); the turn claims them here, in its
        own transaction, before anything else reads the session.
        """
        from sqlalchemy.orm.attributes import flag_modified
        from services import conversation_jobs

        self._turn_harvested_workflow = None
        if session is None:
            return
        try:
            # A savepoint: a failed claim must not roll back (and expire) the
            # session this turn has already loaded.
            async with self.db.begin_nested():
                claimed = await conversation_jobs.claim_finished(self.db, session.id)
        except Exception as e:
            logger.warning(f"[jobs] could not harvest finished jobs: {e}")
            return
        if not claimed:
            await self.db.commit()  # release the row locks taken by the claim
            return
        for job in claimed:
            meaning = job["outcome"]
            entity = meaning.get("entity")
            if entity:
                self._register_entity(session, entity_type=entity["type"], entity_id=entity["id"],
                                      label=entity.get("label") or entity["id"], summary=meaning.get("summary"))
                if entity["type"] == "workflow":
                    v5 = (session.context or {}).setdefault("v5_parameters", {})
                    v5["workflow_id"] = entity["id"]
                    v5["workflow_name"] = entity.get("label")
                    self._turn_harvested_workflow = {
                        "id": entity["id"],
                        "name": entity.get("label") or "Workflow",
                        "edit_url": f"/workflows/{entity['id']}/edit",
                    }
            self._register_entity(session, entity_type="job", entity_id=job["job_id"],
                                  label=job["tool_name"], summary=f"{job['status']}: {meaning.get('summary', '')}")
        flag_modified(session, "context")
        try:
            await self.db.commit()
        except Exception as e:
            logger.warning(f"[jobs] could not record harvested jobs: {e}")
            await self.db.rollback()
            await self.db.refresh(session)

    def _summarize_tool_result(self, tool_name: str, result) -> str:
        """One plain line per tool result — the deterministic rung of the §7.4 ladder."""
        if not result.success:
            return f"Failed: {result.error}"
        data = result.data or {}
        if data.get('job_id'):
            return "Started in the background"
        if 'workflow_id' in data:
            return f"Created workflow: {data.get('workflow_name', data['workflow_id'])}"
        if 'count' in data:
            return f"Found {data['count']} results"
        if 'automation_result' in data:
            return "Automation completed"
        return "Completed successfully"

    def _deterministic_summary(self, tool_results) -> str:
        """Answer without a model when there is no budget left to write one (§7.4)."""
        lines = [
            f"- {(r.data or {}).get('tool_name', 'step')}: {self._summarize_tool_result((r.data or {}).get('tool_name', ''), r)}"
            for r in tool_results
        ]
        if not lines:
            return "I wasn't able to finish that within the time limit."
        return "Here's what was done:\n" + "\n".join(lines)

    @staticmethod
    def _with_degraded_note(text: str, trace) -> str:
        """R9: an answer that took a lower rung says so — and one that held back
        calls after a create, which were never re-planned, says that too."""
        notes = [trace.degraded_note() if trace is not None else ""]
        held = getattr(trace, "held_after_create", None)
        if held:
            notes.append(EnhancedConversationService._held_after_create_note(held))
        for note in notes:
            if note and note not in (text or ""):
                text = f"{text}\n\n{note}" if text else note
        return text

    async def _model_free_turn(self, session, session_id, text: str, trace, stream: bool,
                               turn_count: int, drop_proposal: bool = True):
        """A turn answered without any model call (a declined or invalid proposal,
        spec §7.3 R4): store the answer, drop the pending proposal, emit the
        normal response and complete events."""
        from sqlalchemy import select as _select
        from models.conversation import ConversationSession as _ConvSession
        from services import confirmation_gate

        if stream:
            yield {"event": "text_delta", "data": {"text": text}}
        assistant_message = await self._store_message(
            session_id=session_id, role="assistant", content=text, commit=False,
        )
        live = (await self.db.execute(
            _select(_ConvSession).where(_ConvSession.id == session.id)
        )).scalar_one_or_none()
        if live is not None and drop_proposal:
            confirmation_gate.persist(live, None)
        await self.db.commit()
        context = (live.context if live is not None else session.context) or {}
        yield {"event": "response", "data": {
            "content": text,
            "message_id": str(assistant_message.id),
            "tools_executed": [],
            "all_successful": True,
            "session_context": {
                "parameters": context.get("v5_parameters", {}),
                "turn_count": turn_count,
                "tracked_entities": context.get("tracked_entities", {}),
            },
            "ui_blocks": [],
        }}
        yield {"event": "complete", "data": trace.complete_data("done")}

    @staticmethod
    def _route_context(session, conversation_history, personal_agent_config) -> Dict[str, Any]:
        """What the router may know about the session beyond the message (spec §7.6).

        `conversation_history` ends with the current user message; the
        assistant turn before it decides whether a bare "yes" is consent.
        """
        context: Dict[str, Any] = {}
        pending = (getattr(session, "context", None) or {}).get("pending_proposal")
        if pending:
            context["pending_proposal"] = pending
        previous = next(
            (m.get("content") or "" for m in reversed(conversation_history[:-1])
             if m.get("role") == "assistant"),
            "",
        )
        context["assistant_asked"] = "?" in previous[-300:]
        if isinstance(personal_agent_config, dict):
            state = personal_agent_config.get("onboarding_state")
        else:
            state = getattr(personal_agent_config, "onboarding_state", None)
        context["onboarding_active"] = (
            isinstance(state, dict) and state.get("status", "not_started") in ("not_started", "in_progress")
        )
        return context

    def _prune_tools(
        self,
        tools: list,
        user_message: str,
        max_tools: Optional[int] = None,
        adapter: Optional[str] = None,
        intent: Optional[str] = None,
        mode: Optional[str] = None,
        pinned_tools=frozenset(),
    ) -> list:
        """Prune tools to stay within the LLM's effective tool limit.

        Combines two signals:
          1. Intent → category bias (strong): tools whose category matches
             the LLM-classified intent get a +20 base score before keyword
             scoring. Drives the right tools to the top even when keyword
             overlap with the message is sparse.
          2. Keyword overlap (tiebreaker): tool name + category + description
             words intersected with cleaned query words.

        Safety net: if the best non-always-include tool still scores below
        `_AMBIGUITY_SCORE_FLOOR` (no real keyword match AND no intent bias
        pushed anything above the floor), return ONLY the always-include
        management set. Skips dumping 32 random tools on Ollama for plain
        chat messages like "Tell me more about your capabilities" — used
        to spend 30-90s spinning before this safety net.

        Args:
            tools: available ToolDefinition objects from the dispatcher
            user_message: current user utterance (drives keyword match)
            max_tools: explicit cap; if None, derived from `adapter`
            adapter: provider name ('ollama'/'openai'/...) for auto cap sizing
            intent: LLM-classified intent (workflow_generation | question |
                clarification per action_planner.py:35) from
                session.primary_intent. None disables the bias path
                (back-compat with callers that haven't been updated).

        Returns:
            Filtered list of tools, ordered by relevance score. Pruning
            metadata is exposed via the paired `_last_prune_meta` attribute
            (used by callers for telemetry + ambiguity detection).
        """
        import re
        import time

        if max_tools is None:
            max_tools = self._max_tools_for_adapter(adapter)

        t0 = time.monotonic()

        # Tokenize query once; filter noise words.
        cleaned = re.sub(r'[^\w\s]', '', user_message.lower())
        query_words = set(cleaned.split()) - {
            'the', 'a', 'an', 'is', 'are', 'to', 'for', 'and', 'or',
            'my', 'me', 'i', 'can', 'you', 'what', 'how', 'do', 'this',
            'that', 'with', 'in', 'on', 'of',
        }

        # Resolve intent → category bias set once per call.
        intent_categories = self._INTENT_CATEGORY_BIAS.get(intent or "", set())

        # Score every tool even when we won't prune — callers use the
        # top/second scores for ambiguity detection downstream.
        # Track keyword and intent-bias contributions separately: the
        # safety net below uses keyword score alone to decide whether
        # to fall back to always-include. Intent bias only RANKS WITHIN
        # the keyword-qualified set — it does NOT push tools above the
        # floor on its own. This prevents an over-eager intent
        # classification (e.g., greeting misclassified as
        # "workflow_generation") from causing the LLM to call
        # create_workflow on the user's first "hello".
        scored = []
        for tool in tools:
            if self._is_always_include(tool) or tool.name in pinned_tools:
                scored.append((tool, 200, 200, "always_include"))
                continue

            keyword_score = 0.0
            tool_category = (getattr(tool, 'category', None) or '').lower()

            if tool_category:
                cat_words = set(tool_category.replace('_', ' ').split())
                if query_words & cat_words:
                    keyword_score += 50

            tool_words = set(tool.name.replace('_', ' ').lower().split()) - {
                'get', 'list', 'set', 'create', 'update', 'delete'
            }
            keyword_score += len(query_words & tool_words) * 3

            if tool.description:
                desc_words = set(tool.description.lower().split())
                keyword_score += len(query_words & desc_words)

            # Intent bias adds to the ranking score but is tracked
            # separately so safety-net logic can ignore it.
            intent_bias = 0.0
            if tool_category and tool_category in intent_categories:
                intent_bias = 20

            total_score = keyword_score + intent_bias
            scored.append((tool, total_score, keyword_score, "keyword"))

        scored.sort(key=lambda x: x[1], reverse=True)

        # Safety net: use KEYWORD score only (not the intent bias) to
        # decide if the message has a real tool match. If no keyword
        # match cleared the floor, return only always-include — even if
        # intent classification thought it was workflow_generation, we
        # don't trust that signal alone to dump action tools on the LLM.
        # Avoids the "Hello, who are you?" → create_workflow misfire.
        best_keyword = next(
            (kw for _, _, kw, src in scored if src != "always_include"),
            0.0,
        )
        if best_keyword < self._AMBIGUITY_SCORE_FLOOR:
            selected = [t for t, _, _, src in scored if src == "always_include"]
            reason = "below_floor_always_include_only"
        elif len(tools) <= max_tools:
            selected = tools
            reason = "under_cap"
        else:
            selected = [t for t, _, _, _ in scored[:max_tools]]
            reason = "pruned"

        took_ms = int((time.monotonic() - t0) * 1000)

        # Structured telemetry — primarily for diagnosing wrong tool picks.
        # Top-5 tools with scores give enough signal without flooding logs.
        top = [(t.name, round(s, 1)) for t, s, _, _ in scored[:5]]
        always = [t.name for t, _, _, src in scored if src == "always_include"]
        logger.info(
            "[tool_pruner] adapter=%s total=%d kept=%d cap=%d "
            "always_included=%d top=%s reason=%s took_ms=%d",
            adapter or "unknown",
            len(tools),
            len(selected),
            max_tools,
            len(always),
            top,
            reason,
            took_ms,
        )

        # Expose scoring metadata for the clarification loop without
        # changing the public return contract. Track keyword-scored tools
        # separately because ALWAYS_INCLUDE sentinels (score 200) otherwise
        # drown out the keyword signal in the top-5 view.
        top_keyword_scores = [
            (t.name, kw) for t, _, kw, src in scored if src != "always_include"
        ][:5]
        self._last_prune_meta = {
            "adapter": adapter,
            "total": len(tools),
            "kept": len(selected),
            "cap": max_tools,
            "reason": reason,
            "top_scores": [(t.name, s) for t, s, _, _ in scored[:5]],
            "top_keyword_scores": top_keyword_scores,
            "took_ms": took_ms,
            "mode": mode,
            "admitted_classes": sorted({getattr(t, "tool_class", "read") for t in tools}),
        }
        return selected

    def _prune_is_ambiguous(self) -> bool:
        """Inspect the last _prune_tools call for ambiguous tool selection.

        Ambiguous when the top non-always-included tool has a low keyword
        score AND the gap to the second-best is narrow. In that state the
        pruner can't confidently rank tools by the user's utterance — the
        LLM call is just as likely to pick wrong as right.
        """
        meta = getattr(self, "_last_prune_meta", None) or {}
        keyword_scores = meta.get("top_keyword_scores") or []
        if len(keyword_scores) < 2:
            return False
        top_score = keyword_scores[0][1]
        if top_score <= 0:
            # No keyword hits at all — user's message is unrelated to tools
            # (e.g., small talk slipped past _needs_tools). Don't clarify;
            # let the LLM handle it in text-only fashion.
            return False
        gap = top_score - keyword_scores[1][1]
        return (
            top_score <= self._AMBIGUITY_SCORE_FLOOR
            and gap <= self._AMBIGUITY_MAX_GAP
        )

    def _build_clarification_block(self) -> Optional[Dict[str, Any]]:
        """Build a clarification UI block from the last prune's top candidates.

        Returns None when there's nothing sensible to clarify (fewer than 2
        keyword-scored candidates). Hooks into the Phase 1 ui_blocks
        contract: frontend already renders `clarification`-shaped blocks
        inline with button actions.
        """
        meta = getattr(self, "_last_prune_meta", None) or {}
        keyword_candidates = (meta.get("top_keyword_scores") or [])[:3]
        if len(keyword_candidates) < 2:
            return None
        # Spell out the candidates inline so the user can just retype a
        # disambiguated message. Buttons were removed because the only
        # idempotent verb available (`open`) expects a route, and there
        # isn't a clean "re-submit scoped" verb in the contract yet.
        candidate_lines = "\n".join(
            f"- {n.replace('_', ' ')}" for n, _ in keyword_candidates
        )
        return {
            "type": "text",
            "data": {
                "content": (
                    "I'm not sure which action you meant. "
                    "Candidates:\n"
                    f"{candidate_lines}\n"
                    "Could you pick one, or rephrase?"
                ),
                "candidates": [
                    {"tool": n, "score": round(s, 1)}
                    for n, s in keyword_candidates
                ],
            },
            "actions": [],
            "entity_ref": None,
        }

    # =========================================================================
    # Typed UI Blocks — Phase 1
    # Maps successful ToolResults into inline anchors for the chat UI.
    # Rule: every block LINKS to its canonical page, never replicates it.
    # =========================================================================

    def _build_ui_blocks(self, tool_results, session_context: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Build a list of UIBlock dicts from tool execution results.

        Called from process_message_v2 after the tool-execution loop. Non-mapped
        tools yield zero blocks (their result is captured in the text response
        via LLM synthesis). Overridable by Business/Enterprise for their tools.
        """
        from schemas.conversation import UIBlock, UIBlockAction

        blocks: List[Dict[str, Any]] = []
        if not tool_results:
            return blocks

        for result in tool_results:
            if not getattr(result, "success", False):
                continue
            data = getattr(result, "data", None) or {}
            tool_name = data.get("tool_name") or ""

            try:
                mapped = self._map_tool_to_blocks(tool_name, data)
            except Exception as e:
                logger.warning(f"[ui_blocks] mapping failed for tool={tool_name}: {e}")
                mapped = []
            blocks.extend(mapped)

        return blocks

    def _map_tool_to_blocks(self, tool_name: str, data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Map a single tool result's data to zero-or-more UIBlock dicts.

        Community-edition mappings. Business/Enterprise override/extend.
        """
        if data.get("job_id"):
            # A long-running tool started in the background (T5): the card polls it.
            return [{
                "type": "job_card",
                "data": {
                    "job_id": data["job_id"],
                    "tool_name": tool_name,
                    "status": data.get("status", "running"),
                    "message": data.get("message"),
                },
                "actions": [],
                "entity_ref": {"type": "job", "id": data["job_id"]},
            }]
        if tool_name in ("create_workflow", "instantiate_template"):
            return [self._workflow_card(data, is_new=True)]

        if tool_name == "list_workflows":
            workflows = data.get("workflows") or []
            if not workflows:
                return []
            summary = {
                "type": "text",
                "data": {"content": f"Found {len(workflows)} workflow(s):"},
                "actions": [],
                "entity_ref": None,
            }
            cards = [self._workflow_card(wf, is_new=False) for wf in workflows]
            return [summary] + cards

        if tool_name == "list_templates":
            templates = data.get("templates") or []
            return [self._workflow_card({**t, "is_template": True}, is_new=False) for t in templates]

        if tool_name == "execute_workflow":
            tools = data.get("tools_executed") or data.get("tools") or []
            execution_id = data.get("execution_id") or data.get("run_id") or data.get("workflow_id")
            return [{
                "type": "execution_preview",
                "data": {
                    "tools": tools,
                    "execution_id": execution_id,
                    "workflow_id": data.get("workflow_id"),
                    "workflow_name": data.get("workflow_name", "Workflow"),
                    "status": data.get("status", "running"),
                },
                "actions": [
                    {"label": "View run", "verb": "open", "primary": True, "destructive": False,
                     "target": "/runs"}
                ],
                "entity_ref": {"type": "execution", "id": execution_id} if execution_id else None,
            }]

        if tool_name == "list_agents":
            agents = data.get("agents") or []
            return [self._agent_card(a) for a in agents]

        if tool_name == "create_agent":
            return [self._agent_card(data)]

        return []

    def _workflow_card(self, wf: Dict[str, Any], *, is_new: bool) -> Dict[str, Any]:
        wf_id = wf.get("workflow_id") or wf.get("id") or ""
        name = wf.get("workflow_name") or wf.get("name") or "Workflow"
        status = wf.get("status") or ("draft" if is_new else "active")
        is_template = bool(wf.get("is_template"))
        last_run = wf.get("last_run") or wf.get("last_executed_at")
        # Draft → edit page; live → detail page.
        open_target = f"/workflows/{wf_id}/edit" if (status == "draft" and wf_id) else (
            f"/workflows/{wf_id}" if wf_id else "/workflows-hub"
        )
        actions = [
            {"label": "Open workflow", "verb": "open", "primary": True, "destructive": False,
             "target": open_target},
        ]
        # Only live workflows support run verbs; drafts/templates do not.
        if not is_template and wf_id and status != "draft":
            actions.extend([
                {"label": "Run dry", "verb": "run_dry", "primary": False, "destructive": False},
                {"label": "Run now", "verb": "run_now", "primary": False, "destructive": False},
                {"label": "Cancel", "verb": "cancel", "primary": False, "destructive": True},
            ])
        return {
            "type": "workflow_card",
            "data": {
                "id": wf_id,
                "name": name,
                "status": status,
                "is_template": is_template,
                "last_run": last_run,
                "edit_url": f"/workflows/{wf_id}/edit" if wf_id else None,
            },
            "actions": actions,
            "entity_ref": {"type": "workflow", "id": wf_id} if wf_id else None,
        }

    def _agent_card(self, agent: Dict[str, Any]) -> Dict[str, Any]:
        ag_id = agent.get("agent_id") or agent.get("id") or ""
        name = agent.get("agent_name") or agent.get("name") or "Agent"
        status = agent.get("status") or "active"
        return {
            "type": "agent_card",
            "data": {
                "id": ag_id,
                "name": name,
                "status": status,
                "edition": agent.get("edition"),
            },
            "actions": [
                {"label": "Open agent", "verb": "open", "primary": True, "destructive": False,
                 "target": "/agents"},
                {"label": "Pause", "verb": "pause", "primary": False, "destructive": False},
                {"label": "Resume", "verb": "resume", "primary": False, "destructive": False},
            ],
            "entity_ref": {"type": "agent", "id": ag_id} if ag_id else None,
        }

    # =========================================================================
    # Tracked Entities — Phase 3
    # Session-level memory of things the user has interacted with (workflows,
    # agents, approvals, etc.). Enables "how's that workflow doing?" style
    # cross-turn references by mapping pronouns to the most recent entity of
    # the referenced type.
    # =========================================================================

    _MAX_TRACKED_ENTITIES = 20  # hard cap — oldest evicted first
    _PRONOUN_HINTS = frozenset({"that", "the", "my", "this", "it"})

    _TOOL_ENTITY_MAP = {
        # tool_name -> (TrackedEntityType, id_key, label_key)
        "create_workflow":       ("workflow", "workflow_id", "workflow_name"),
        "instantiate_template":  ("workflow", "workflow_id", "workflow_name"),
        "execute_workflow":      ("execution", "execution_id", "workflow_name"),
        "create_agent":          ("agent",    "agent_id",    "agent_name"),
        "assess_risk":           ("risk_assessment", "task_id", "task_id"),
        "get_governance_policies": ("policy", "id", "name"),
    }

    def _register_entity(
        self,
        session,
        *,
        entity_type: str,
        entity_id: str,
        label: str,
        summary: Optional[str] = None,
    ) -> None:
        """Record or refresh a tracked entity on session.context.

        Updates `last_seen` on every touch so the resolver picks the entity
        the user most recently interacted with. Evicts the least-recently-
        seen entity if we're at the cap.
        """
        if not entity_id:
            return
        now_iso = datetime.utcnow().isoformat()
        ctx = session.context = (session.context or {})
        tracked = ctx.setdefault("tracked_entities", {})

        key = f"{entity_type}:{entity_id}"
        existing = tracked.get(key)
        if existing:
            existing["last_seen"] = now_iso
            if summary:
                existing["summary"] = summary
            if label:
                existing["label"] = label
        else:
            tracked[key] = {
                "type": entity_type,
                "id": entity_id,
                "label": label or entity_id,
                "summary": summary,
                "created_at": now_iso,
                "last_seen": now_iso,
            }
            # Enforce cap by evicting least-recently-seen.
            if len(tracked) > self._MAX_TRACKED_ENTITIES:
                oldest_key = min(tracked, key=lambda k: tracked[k]["last_seen"])
                del tracked[oldest_key]

        # Tell SQLAlchemy this mutable JSON column changed. Without this
        # the UPDATE isn't flushed on commit.
        try:
            from sqlalchemy.orm.attributes import flag_modified
            flag_modified(session, "context")
        except Exception as e:
            logger.debug(f"[tracked_entities] flag_modified skipped: {e}")

    def _register_entities_from_results(self, session, tool_results) -> None:
        """Walk successful tool results and register any known entities."""
        if not tool_results:
            return
        for result in tool_results:
            if not getattr(result, "success", False):
                continue
            data = getattr(result, "data", None) or {}
            tool_name = data.get("tool_name") or ""

            if data.get("job_id"):
                # Started in the background: the job is the entity until a later
                # turn harvests what it produced.
                self._register_entity(session, entity_type="job", entity_id=str(data["job_id"]),
                                      label=tool_name, summary="running")
                continue

            mapping = self._TOOL_ENTITY_MAP.get(tool_name)
            if mapping:
                entity_type, id_key, label_key = mapping
                self._register_entity(
                    session,
                    entity_type=entity_type,
                    entity_id=str(data.get(id_key) or ""),
                    label=str(data.get(label_key) or data.get(id_key) or ""),
                    summary=self._entity_summary_for(tool_name, data),
                )

            # list_* tools return arrays — register each item.
            if tool_name == "list_workflows":
                for wf in data.get("workflows") or []:
                    wf_id = wf.get("workflow_id") or wf.get("id") or ""
                    self._register_entity(
                        session,
                        entity_type="workflow",
                        entity_id=str(wf_id),
                        label=str(wf.get("workflow_name") or wf.get("name") or wf_id),
                        summary=f"status: {wf.get('status') or 'unknown'}",
                    )
            elif tool_name == "list_agents":
                for ag in data.get("agents") or []:
                    ag_id = ag.get("agent_id") or ag.get("id") or ""
                    self._register_entity(
                        session,
                        entity_type="agent",
                        entity_id=str(ag_id),
                        label=str(ag.get("agent_name") or ag.get("name") or ag_id),
                        summary=f"status: {ag.get('status') or 'unknown'}",
                    )

    def _entity_summary_for(self, tool_name: str, data: Dict[str, Any]) -> Optional[str]:
        """Short status snippet for prompt injection + block summaries."""
        if tool_name in ("create_workflow", "instantiate_template"):
            return f"status: {data.get('status', 'draft')}"
        if tool_name == "execute_workflow":
            return f"status: {data.get('status', 'running')}"
        if tool_name == "create_agent":
            return f"status: {data.get('status', 'active')}"
        if tool_name == "assess_risk":
            r = data.get("risk_assessment") or {}
            return f"score: {r.get('risk_score') or r.get('score') or 'n/a'}"
        return None

    def _resolve_reference(
        self, session, phrase: str, entity_type: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        """Resolve "that workflow" / "the one from earlier" etc. to a tracked entity.

        Strategy: first word-match on label (fuzzy-ish), then fall back to
        most-recently-seen entity of the requested type. Returns None when
        there's no sensible match.
        """
        ctx = (session.context or {}) if session else {}
        tracked = ctx.get("tracked_entities") or {}
        if not tracked:
            return None

        lowered = (phrase or "").lower()
        candidates = list(tracked.values())
        if entity_type:
            candidates = [c for c in candidates if c.get("type") == entity_type]
        if not candidates:
            return None

        # 1. Substring label match.
        for c in candidates:
            label = (c.get("label") or "").lower()
            if label and label in lowered:
                return c

        # 2. Pronoun / demonstrative → most recent of the requested type.
        tokens = set(lowered.split())
        if tokens & self._PRONOUN_HINTS:
            candidates.sort(key=lambda c: c.get("last_seen", ""), reverse=True)
            return candidates[0]

        return None

    def _recent_entities_prompt_section(
        self, session, *, limit: int = 5
    ) -> str:
        """Render a compact "Recent entities:" block for the system prompt.

        Returns empty string when there's nothing to inject. Entities are
        listed most-recent first so the LLM's recency bias aligns with the
        user's last references.
        """
        ctx = (session.context or {}) if session else {}
        tracked = ctx.get("tracked_entities") or {}
        if not tracked:
            return ""
        items = sorted(
            tracked.values(),
            key=lambda c: c.get("last_seen", ""),
            reverse=True,
        )[:limit]
        lines = ["Recent entities (user has interacted with these):"]
        for e in items:
            summary = f" — {e['summary']}" if e.get("summary") else ""
            lines.append(
                f"- {e['type']} '{e.get('label', e['id'])}' (id: {e['id']}){summary}"
            )
        return "\n".join(lines) + "\n"

    # =========================================================================
    # v5 UNIFIED CONVERSATION FLOW - LLM as Brain
    # =========================================================================

    async def process_message_v2(
        self,
        session_id: UUID,
        content: str,
        user_id: str,
        stream: bool = True,
        file_id: str = None,
        user_preferences: dict = None,
        message_config: Optional[Dict[str, Any]] = None,
        channel_type: str = "web",
        external_message_id: Optional[str] = None,
    ) -> "AsyncGenerator[Dict[str, Any], None]":
        """One v5 conversation turn, traced end to end (spec §7.3 R1, R8).

        Owns the turn's TurnTrace so every exit carries the turn id and is
        counted: the body's own handler covers failures inside its main
        try; this wrapper covers everything before it, and records a turn
        the client abandoned (disconnect, cancellation) that reached no
        terminal event. Editions override `_process_turn_v2`, not this.
        """
        # A Confirm/Cancel button names the proposal it was shown for (T4b).
        self._turn_proposal_id = (message_config or {}).get("proposal_id")
        # Where the user message arrived (channel webhook, MCP); stored on it.
        self._turn_channel = {"channel_type": channel_type, "external_message_id": external_message_id}
        from core.config import get_settings
        from llm.tier_resolver import get_environment_default_provider
        from services.conversation_turn import TurnTrace

        trace = TurnTrace(
            get_settings().EDITION, get_environment_default_provider(), session_id=session_id
        )
        try:
            async for event in self._process_turn_v2(
                trace, session_id, content, user_id,
                stream=stream, file_id=file_id, user_preferences=user_preferences,
            ):
                if event.get("event") == "response":
                    trace.response_sent = True
                yield event
        except Exception as e:
            logger.exception(f"[v5] turn {trace.turn_id} failed outside the turn handler: {e}")
            if not stream:
                trace.error_data(type(e).__name__)
                raise
            if not trace.finished:
                if trace.response_sent:
                    trace.degrade("post_response_failure")
                    yield {"event": "complete", "data": trace.complete_data("degraded")}
                else:
                    yield {"event": "error", "data": trace.failure_data(logger, e)}
        finally:
            trace.abandon_if_unfinished()

    async def _process_turn_v2(
        self,
        trace,
        session_id: UUID,
        content: str,
        user_id: str,
        stream: bool = True,
        file_id: str = None,
        user_preferences: dict = None,
    ) -> "AsyncGenerator[Dict[str, Any], None]":
        """
        v5 Unified conversation with LLM-as-brain architecture.

        Key differences from v1-v4:
        1. Full conversation history passed to LLM
        2. LLM decides whether to ask questions or take action
        3. No rigid state machine - LLM IS the state machine
        4. Parameters accumulate naturally via conversation memory
        5. Single unified flow for all conversation types

        This is a GENERAL-PURPOSE implementation that works for any domain:
        - Legal e-discovery workflows
        - Customer onboarding automation
        - Invoice processing
        - Any workflow/agent/integration task

        Args:
            session_id: Required session ID for persistence and history
            content: User's message
            user_id: User identifier
            stream: Whether to yield SSE events (default True)

        Yields:
            Dict events: thinking, knowledge_retrieved, tool_start, tool_complete, response, complete
        """
        from typing import AsyncGenerator
        import time as _time
        from services.tool_dispatcher import ToolDispatcher, Edition

        # Yield thinking IMMEDIATELY so the client sees "Thinking..." in <1s
        if stream:
            yield {"event": "thinking", "data": {"message": "Understanding your request..."}}

        await self.initialize_knowledge()

        # =====================================================================
        # Step 1: Load session and conversation history in one query
        # =====================================================================
        session, conversation_history = await self._load_session_with_history(session_id)
        # A session is only ever continued by its owner: another user's id
        # gets the same answer as a session that does not exist.
        if not session or str(session.user_id) != str(user_id):
            yield {"event": "error", "data": trace.error_data(f"Session {session_id} not found", code="session_not_found")}
            return
        await self._harvest_finished_jobs(session)

        logger.info(f"[v5] Loaded {len(conversation_history)} messages from history")

        # =====================================================================
        # Step 2: Store user message immediately (before processing)
        # =====================================================================
        msg_config = {}
        if file_id:
            msg_config["file_id"] = file_id
        user_message = await self._store_message(
            session_id=session_id,
            role="user",
            content=content,
            message_config=msg_config,
            **(getattr(self, "_turn_channel", None) or {}),
        )

        # Add current message to history for this call.
        # If a file is attached, append context so the LLM knows it can access it.
        effective_content = content
        if file_id:
            effective_content = (
                f"{content}\n\n[Attached file: file_id={file_id}. "
                f"Use the access_staged_file tool to read its contents.]"
            )
        conversation_history.append({"role": "user", "content": effective_content})

        # =====================================================================
        # Step 3: Determine fast path, retrieve knowledge conditionally
        # =====================================================================
        from collections import Counter
        from services.conversation_router import CHAT, CONFIRM, route

        # Load PersonalAgentConfig for personality + onboarding injection (and
        # the router: an active onboarding interview admits its save tool).
        personal_agent_config = None
        try:
            from sqlalchemy import select as sa_select
            from models.personal_agent import PersonalAgentConfig
            pa_result = await self.db.execute(
                sa_select(PersonalAgentConfig).where(PersonalAgentConfig.user_id == user_id)
            )
            personal_agent_config = pa_result.scalar_one_or_none()
        except Exception:
            logger.debug("[v5] Could not load PersonalAgentConfig for prompt")

        with trace.stage("route"):
            decision = route(
                content, self._route_context(session, conversation_history, personal_agent_config)
            )
        needs_tools = decision.mode != CHAT or bool(decision.extra_tools)

        # T4b confirmation gate (spec §7.3 R4): per-turn state.
        from services import confirmation_gate
        from services.conversation_router import CANCEL
        from core.tenant_context import get_current_tenant_id
        self._turn_tenant_id = (getattr(self.db, "info", None) or {}).get("tenant_id") or get_current_tenant_id()
        self._pending_proposal = None
        claimed = None
        confirm_level = None
        if decision.mode not in (CONFIRM, CANCEL) and confirmation_gate.is_pending(session):
            # Any other turn dismisses a waiting proposal — now, so an early return
            # (clarification, error) cannot leave it to a later "yes" (review 2 Oct).
            await confirmation_gate.clear(session.id)
        if decision.mode == CANCEL:
            async for event in self._model_free_turn(
                    session, session_id, confirmation_gate.CANCELLED_ANSWER, trace, stream,
                    len(conversation_history)):
                yield event
            return
        if needs_tools and decision.mode != CONFIRM:
            confirm_level = await confirmation_gate.resolve_turn_level(self.db, user_id, self._turn_tenant_id)

        if needs_tools:
            with trace.stage("knowledge"):
                knowledge_items = await self.knowledge_service.find_relevant_knowledge(
                    query=content,
                    context=session.context or {},
                    limit=10
                )
        else:
            knowledge_items = []

        if stream:
            templates = [k for k in knowledge_items if k.type == "template"]
            agents = [k for k in knowledge_items if k.type == "agent"]
            yield {
                "event": "knowledge_retrieved",
                "data": {
                    "templates": len(templates),
                    "agents": len(agents),
                    "total": len(knowledge_items),
                    "message": f"Found {len(knowledge_items)} relevant resources"
                }
            }

        # =====================================================================
        # Step 4: Build comprehensive LLM context (the key to v5)
        # =====================================================================
        with trace.stage("prompt"):
            if needs_tools:
                system_prompt = await self.prompt_assembler.assemble(
                    edition="community",
                    session=session,
                    knowledge_items=knowledge_items,
                    conversation_history=conversation_history,
                    user_id=user_id,
                    personal_agent_config=personal_agent_config,
                )
            else:
                system_prompt = self.prompt_assembler.assemble_minimal(
                    edition="community",
                    personal_agent_config=personal_agent_config,
                )

        # Inject any tracked entities from prior turns so the LLM can
        # resolve references like "that workflow" / "the one from earlier".
        # Appended to the system prompt so it doesn't disrupt the assembler's
        # core structure, but is visible to the model.
        recent_entities = self._recent_entities_prompt_section(session)
        if recent_entities:
            system_prompt = f"{system_prompt}\n\n{recent_entities}"

        # Get available tools. Always call _prune_tools so scoring metadata
        # is populated even when under the cap — enables the ambiguity check
        # below. The pruner no-ops (returns all) when total <= cap.
        tool_dispatcher = ToolDispatcher(self.db, Edition.COMMUNITY)
        # Admission by class happens here, before ranking (spec §7.3 R3).
        all_tools = tool_dispatcher.get_available_tools(
            allowed_classes=decision.allowed_classes,
            only_tools={decision.proposed_tool} if decision.mode == CONFIRM else None,
            extra_tools=decision.extra_tools,
        )
        if decision.mode == CONFIRM:
            claimed, reason = await confirmation_gate.claim(
                self.db, session.id, user_id=user_id, tenant_id=self._turn_tenant_id,
                turn_id=trace.turn_id, offered={t.name for t in all_tools},
                proposal_id=getattr(self, "_turn_proposal_id", None),
            )
            if claimed is None:
                async for event in self._model_free_turn(
                        session, session_id, confirmation_gate.INVALID_ANSWERS[reason], trace, stream,
                        len(conversation_history), drop_proposal=False):
                    yield event
                return
        if claimed is not None:
            # Admission already narrowed the turn to the confirmed tool; scoring it
            # against "yes" would drop it.
            tools = list(all_tools)
        elif needs_tools:
            # Resolve the active adapter so pruning caps match the provider's
            # reliable tool-calling budget (Ollama≈32, OpenAI/Anthropic≈64).
            from llm.tier_resolver import get_environment_default_provider
            active_adapter = get_environment_default_provider()
            # Pass session.primary_intent so _prune_tools can bias toward
            # intent-matching categories before keyword scoring. Phase 2 of
            # this conversation flow populates session.primary_intent earlier
            # in the message handling; if not yet set (first message),
            # _prune_tools falls back to keyword-only + safety net.
            tools = self._prune_tools(
                all_tools,
                content,
                adapter=active_adapter,
                intent=getattr(session, "primary_intent", None),
                mode=decision.mode,
                pinned_tools=decision.extra_tools,
            )
        else:
            tools = []  # Greeting/farewell — skip tool definitions entirely
        trace.set_route(
            decision.mode, decision.reasons, offered=len(tools),
            admitted_by_class=dict(Counter(t.tool_class for t in all_tools)),
        )

        # LLM settings first: the budget class comes from the model the resolver
        # will pick (spec §7.1), and context_ready carries that class's budgets.
        user_settings = None
        if user_preferences:
            from llm.models import UserLLMSettings
            user_settings = UserLLMSettings(
                user_id=user_id,
                selected_model=user_preferences.get('preferredQualityModel', ''),
                preferredFastModel=user_preferences.get('preferredFastModel'),
                preferredBalancedModel=user_preferences.get('preferredBalancedModel'),
                preferredQualityModel=user_preferences.get('preferredQualityModel'),
            )
        # Load org LLM settings once (memoized) before the DB connection is
        # released — the synthesis call reuses the cached value.
        org_settings = await self._get_org_llm_settings()
        if self._enhanced_llm_service:
            trace.resolve_class(await self._resolve_turn_provider(
                "tool_use" if needs_tools else "quick_analysis", user_settings, org_settings
            ))

        if stream:
            yield {
                "event": "context_ready",
                "data": {
                    "tools_available": len(tools),
                    "history_messages": len(conversation_history),
                    "message": "Context assembled",
                    "turn_id": trace.turn_id,
                    "budget": trace.budget_block(),
                }
            }

        # =====================================================================
        # Clarification short-circuit (Phase 2)
        # When keyword-based tool scoring is genuinely ambiguous, a wrong
        # LLM pick is as likely as a right one. Ask the user which action
        # they meant before spending an LLM call.
        # =====================================================================
        if needs_tools and self._prune_is_ambiguous():
            clarif_block = self._build_clarification_block()
            if clarif_block:
                logger.info(
                    "[clarification] ambiguous tool selection — emitting "
                    "clarification block (top: %s)",
                    [c.get("tool") for c in clarif_block["data"].get("candidates", [])],
                )
                if stream:
                    yield {"event": "ui_block", "data": {"block": clarif_block}}

                # Persist the user message and a short assistant response so
                # the conversation history stays consistent with what the
                # user sees.
                clarif_text = clarif_block["data"]["content"]
                assistant_message = await self._store_message(
                    session_id=session_id,
                    role="assistant",
                    content=clarif_text,
                    commit=True,
                )
                response_data = {
                    "content": clarif_text,
                    "message_id": str(assistant_message.id),
                    "tools_executed": [],
                    "all_successful": True,
                    "session_context": {
                        "parameters": (session.context or {}).get('v5_parameters', {}),
                        "turn_count": len(conversation_history),
                        "tracked_entities": (session.context or {}).get('tracked_entities', {}),
                    },
                    "ui_blocks": [clarif_block],
                    "clarification": True,
                }
                yield {"event": "response", "data": response_data}
                yield {"event": "complete", "data": trace.complete_data("clarification")}
                return

        # =====================================================================
        # Step 5: LLM generation with full context - LLM DECIDES what to do
        # =====================================================================
        if not self._enhanced_llm_service:
            yield {"event": "error", "data": trace.error_data("LLM service unavailable", code="llm_unavailable")}
            return

        # Build structured messages for LLM (proper role separation instead of flat text)
        messages = [{"role": "system", "content": system_prompt}] + conversation_history

        try:
            # Release DB connection before LLM call (30-120s idle wait).
            # Session will lazily re-acquire a connection on the next DB operation.
            await self.db.close()

            # =====================================================================
            # Phase 1: Stream LLM response — LLM decides text or tools
            # =====================================================================
            import json as _json

            llm_response = None
            accumulated_text = ""

            from services.conversation_turn import RoundTimeout, bounded_stream
            from llm.models import LLMToolResponse

            task_type = "quick_analysis" if not needs_tools else "tool_use"
            trace.start_loop()
            trace_round = trace.start_round()
            round_cut = False
            if claimed is not None:
                # The confirmed proposal runs as this turn's call: no model round.
                from llm.models import ToolCall
                llm_response = LLMToolResponse(text="", tool_calls=[
                    ToolCall(id="confirmed", name=claimed["tool"], arguments=claimed.get("arguments") or {})])
            try:
                if llm_response is not None:
                    pass
                elif not trace.can_start_round():
                    trace.degrade("nothing_ran")  # §7.4 rung 4: no budget for even one round
                    raise RoundTimeout("no budget left for the first round")
                else:
                    async for event in bounded_stream(self._enhanced_llm_service.generate_with_tools_stream(
                        prompt=None, tools=tools, messages=messages,
                        system_prompt=system_prompt,
                        task_type=task_type, temperature=0.4,
                        user_settings=user_settings,
                        org_settings=org_settings,
                    ), trace.round_timeout_s()):
                        if event["type"] == "text_delta" and stream and event.get("text"):
                            accumulated_text += event["text"]
                            yield {"event": "text_delta", "data": {"text": event["text"]}}
                        elif event["type"] == "complete":
                            llm_response = event["response"]
            except RoundTimeout as round_err:
                # §7.4: keep what streamed, say why it stopped (R9), run no tool.
                logger.warning(f"[v5] {round_err}")
                round_cut = True
                if "nothing_ran" not in trace.rungs:
                    trace.degrade("round_timeout")
                note = self._with_degraded_note("", trace)
                if stream:
                    yield {"event": "text_delta", "data": {"text": ("\n\n" if accumulated_text else "") + note}}
                accumulated_text = self._with_degraded_note(accumulated_text, trace)
            trace.end_round_llm(trace_round, None if (round_cut or claimed is not None) else llm_response)
            if round_cut:
                llm_response = LLMToolResponse(text=accumulated_text)

            if not llm_response:
                yield {"event": "error", "data": trace.error_data("LLM returned no response", code="no_llm_response")}
                return

            # =====================================================================
            # Step 6: Execute tools if LLM decided to call any
            # =====================================================================
            tool_results = []
            job_started_result = None
            job_held_back = 0
            ui_blocks: List[Dict[str, Any]] = []  # Typed UI blocks emitted after tool execution

            # First check for proper tool calls
            has_proper_tool_calls = llm_response.has_tool_calls()

            # Also check if LLM output JSON that looks like a tool call
            inferred_tool_call = None
            if not has_proper_tool_calls and llm_response.text and not round_cut:
                inferred_tool_call = self._parse_json_tool_call(llm_response.text, content)
                # Only a tool this turn offered may be inferred from text (R3).
                if inferred_tool_call and inferred_tool_call.get('tool') not in {t.name for t in tools}:
                    inferred_tool_call = None

            if has_proper_tool_calls or inferred_tool_call:
                tool_calls_to_execute = []
                if has_proper_tool_calls:
                    tool_calls_to_execute = llm_response.tool_calls
                elif inferred_tool_call:
                    class InferredToolCall:
                        def __init__(self, name, arguments):
                            self.name = name
                            self.arguments = arguments
                    tool_calls_to_execute = [InferredToolCall(
                        inferred_tool_call['tool'],
                        inferred_tool_call.get('arguments', {})
                    )]

                # Deduplicate workflow tool calls to prevent LLM over-generation
                seen_creates = set()
                seen_node_adds = 0
                max_node_adds_per_turn = 5  # Safety cap per conversation turn
                deduplicated = []
                for tc in tool_calls_to_execute:
                    if tc.name == 'create_workflow':
                        key = (tc.arguments or {}).get('name', '')
                        if key in seen_creates:
                            continue
                        seen_creates.add(key)
                    elif tc.name in ('add_workflow_node', 'add_node'):
                        seen_node_adds += 1
                        if seen_node_adds > max_node_adds_per_turn:
                            continue
                    deduplicated.append(tc)
                tool_calls_to_execute = deduplicated

                if stream:
                    yield {
                        "event": "tools_identified",
                        "data": {
                            "tools": [tc.name for tc in tool_calls_to_execute],
                            "count": len(tool_calls_to_execute)
                        }
                    }

                offered_names = {t.name for t in tools}
                for i, tool_call in enumerate(tool_calls_to_execute):
                    gated = None
                    if confirm_level is not None and tool_call.name in offered_names:
                        gated = confirmation_gate.check(
                            tool_dispatcher.tool_definition(tool_call.name), tool_call.arguments, confirm_level)
                    if gated is not None and gated.error_type == confirmation_gate.NEEDS_CONFIRMATION:
                        # Stop the batch at the first gated call (review finding 2).
                        self._pending_proposal = confirmation_gate.make_proposal(
                            tool_dispatcher.tool_definition(tool_call.name), tool_call.arguments or {},
                            user_id=user_id, tenant_id=self._turn_tenant_id, user_request=content,
                            context={"templates": [
                                {'name': k.name, 'description': getattr(k, 'description', ''),
                                 'category': getattr(k, 'category', ''), 'id': str(getattr(k, 'id', ''))}
                                for k in knowledge_items if k.type == 'template']} if knowledge_items else None,
                        )
                        break
                    if stream:
                        yield {
                            "event": "tool_start",
                            "data": {
                                "tool": tool_call.name,
                                "index": i + 1,
                                "total": len(tool_calls_to_execute)
                            }
                        }

                    tool_context = dict(session.context) if session.context else {}
                    if knowledge_items:
                        tool_context['knowledge_items'] = [
                            {'name': k.name, 'type': k.type, 'description': getattr(k, 'description', ''),
                             'category': getattr(k, 'category', ''), 'id': str(getattr(k, 'id', ''))}
                            for k in knowledge_items
                        ]
                        tool_context['templates'] = [
                            {'name': k.name, 'description': getattr(k, 'description', ''),
                             'category': getattr(k, 'category', ''), 'id': str(getattr(k, 'id', ''))}
                            for k in knowledge_items if k.type == 'template'
                        ]

                    if claimed is not None:
                        # The confirmed call runs with the request that proposed it (finding 9).
                        tool_context['user_request'] = claimed.get('user_request')
                        if claimed.get('templates'):
                            tool_context['templates'] = claimed['templates']
                    tool_started = _time.perf_counter()
                    if gated is not None:  # a missing argument: answered, not run
                        result, started_job = gated, False
                    else:
                        result, started_job = await self._dispatch_tool(
                            tool_dispatcher, trace, tool_call.name, tool_call.arguments, user_id, tool_context,
                            offered_names, session.id,
                        )
                    timed_out = result.error_type == "timeout"
                    trace.record_tool(trace_round, tool_call.name, tool_started, result.success,
                                      status="job" if started_job else ("timeout" if timed_out else None))
                    if timed_out:
                        trace.degrade("tool_timeout")

                    if result.data is None:
                        result.data = {}
                    result.data['tool_name'] = tool_call.name
                    tool_results.append(result)

                    if stream:
                        yield {
                            "event": "tool_complete",
                            "data": {
                                "tool": tool_call.name,
                                "success": result.success,
                                "result": result.data if result.success else None,
                                "error": result.error if not result.success else None
                            }
                        }
                    if started_job:
                        # The work continues in the background: run nothing after it.
                        job_started_result = result
                        job_held_back = len(tool_calls_to_execute) - i - 1
                        break
                    dependents = self._dependents_after_create(tool_call.name, result, tool_calls_to_execute[i + 1:])
                    if dependents:
                        # Later calls were written before this object existed and would
                        # act on a guessed or previous id: hold them back (the answer says so).
                        trace.held_after_create = dependents
                        break

                # =====================================================================
                # Emit typed UI blocks (Phase 1). Blocks LINK to canonical pages;
                # they supersede the legacy `automation_result` field-sniffing path
                # on the frontend when present and non-empty.
                # =====================================================================
                built_blocks = self._build_ui_blocks(tool_results, session.context or {})
                if self._pending_proposal is not None:
                    built_blocks.append(confirmation_gate.proposal_block(self._pending_proposal))
                ui_blocks.extend(built_blocks)
                for block in built_blocks:
                    yield {
                        "event": "ui_block",
                        "data": {"block": block}
                    }

                # =====================================================================
                # Phase 2: LLM synthesizes tool results into natural response (streamed)
                # =====================================================================
                synthesis_request = synthesis_messages(
                    messages, tool_calls_to_execute[:len(tool_results)], tool_results)

                accumulated_text = ""
                await self.db.close()  # Release DB before second LLM call

                synthesis_started = _time.perf_counter()
                if self._pending_proposal is not None:
                    # No synthesis: a model told "awaiting confirmation" tends to claim it ran.
                    accumulated_text = confirmation_gate.proposal_answer(self._pending_proposal, tool_results)
                    if stream:
                        yield {"event": "text_delta", "data": {"text": accumulated_text}}
                elif job_started_result is not None:
                    # No synthesis: a model asked to summarise would claim it is done.
                    accumulated_text = self._with_degraded_note(
                        self._job_started_answer(job_started_result, job_held_back), trace,
                    )
                    if stream:
                        yield {"event": "text_delta", "data": {"text": accumulated_text}}
                elif not trace.can_start_round(synthesis=True):
                    # §7.4 rung 3: no budget for a synthesis round.
                    trace.degrade("synthesis_skipped")
                else:
                    try:
                        async for event in bounded_stream(self._enhanced_llm_service.generate_with_tools_stream(
                            prompt=None, tools=[], messages=synthesis_request,
                            temperature=0.5, user_settings=user_settings,
                            org_settings=org_settings,
                        ), trace.round_timeout_s(synthesis=True)):
                            if event["type"] == "text_delta" and stream and event.get("text"):
                                accumulated_text += event["text"]
                                yield {"event": "text_delta", "data": {"text": event["text"]}}
                            elif event["type"] == "complete":
                                trace.observe_model(event.get("response"))
                    except RoundTimeout as synth_timeout:
                        logger.warning(f"[v5] synthesis: {synth_timeout}")
                        trace.degrade("synthesis_timeout")
                synthesis_cut = "synthesis_timeout" in trace.rungs or "synthesis_skipped" in trace.rungs
                if (job_started_result is None and self._pending_proposal is None
                        and (synthesis_cut or not accumulated_text)):
                    # §7.4 rung 3: the model-free summary, after whatever synthesis streamed.
                    summary = ("\n\n" if accumulated_text else "") + self._deterministic_summary(tool_results)
                    accumulated_text += summary
                    if stream:
                        yield {"event": "text_delta", "data": {"text": summary}}
                trace.stages["synthesis"] = int((_time.perf_counter() - synthesis_started) * 1000)

                response_content = self._with_degraded_note(accumulated_text, trace)
                if stream and response_content != accumulated_text:
                    yield {"event": "text_delta", "data": {"text": response_content[len(accumulated_text):]}}
            else:
                # Text-only turn — use accumulated text from Phase 1
                response_content = accumulated_text or llm_response.text or ""

            # Clean any JSON artifacts from response
            response_content = self._strip_json_from_response(response_content)

            # =====================================================================
            # Step 8: Persist assistant response and update session context
            # (batched into single commit)
            # =====================================================================
            persist_started = _time.perf_counter()
            assistant_message = await self._store_message(
                session_id=session_id,
                role="assistant",
                content=response_content,
                commit=False,
                llm_model_used=getattr(llm_response, 'model_used', None)
            )

            # The `session` row was loaded before the db.close() that
            # preceded the LLM call, so it's detached from the current
            # SQLAlchemy session. Re-fetch a fresh instance tied to the
            # live transaction; mutate THAT for the commit. `merge()`
            # would also work but has been observed to invalidate the
            # already-staged assistant_message here.
            from sqlalchemy import select as _select
            from models.conversation import ConversationSession as _ConvSession
            _fresh = await self.db.execute(
                _select(_ConvSession).where(_ConvSession.id == session.id)
            )
            live_session = _fresh.scalar_one_or_none() or session
            # Copy tracked_entities from the detached session's mutations
            # (they may have been pre-populated earlier in the flow).
            if session.context and session.context.get("tracked_entities"):
                # Merge, never replace: the stored row may hold entities this
                # turn's copy does not.
                live_session.context = live_session.context or {}
                merged = dict(live_session.context.get("tracked_entities") or {})
                merged.update(session.context["tracked_entities"])
                live_session.context["tracked_entities"] = merged

            # Update session context with any new information
            await self._update_session_context_v5(
                session=live_session,
                user_content=content,
                assistant_content=response_content,
                tool_results=tool_results
            )
            # Register tracked entities (Phase 3) on the live session.
            self._register_entities_from_results(live_session, tool_results)
            # T4b: this turn's proposal, or none (any other turn dismisses one).
            confirmation_gate.persist(live_session, self._pending_proposal)
            # Single commit for both message + context update
            await self.db.commit()
            await self.db.refresh(assistant_message)
            trace.stages["persist"] = int((_time.perf_counter() - persist_started) * 1000)

            # =====================================================================
            # Step 9: Return final response
            # =====================================================================
            # Extract created_workflow info for frontend navigation
            # First try from tool_results, then fall back to session context
            created_workflow_info = None

            # Method 1: Check tool_results directly
            logger.info(f"[v5 created_workflow] tool_results count: {len(tool_results) if tool_results else 0}")
            if tool_results:
                for result in tool_results:
                    logger.info(f"[v5 created_workflow] Checking result: success={result.success}, data={result.data}")
                    if result.success and result.data and result.data.get('workflow_id'):
                        created_workflow_info = {
                            "id": result.data.get('workflow_id'),
                            "name": result.data.get('workflow_name', 'Workflow'),
                            "edit_url": f"/workflows/{result.data.get('workflow_id')}/edit"
                        }
                        logger.info(f"[v5 created_workflow] Found workflow from tool_results: {created_workflow_info}")
                        break

            # Method 2: a background job that created a workflow finished since the
            # last turn. Only this turn's: an older creation is not news.
            if not created_workflow_info and self._pending_proposal is None:
                created_workflow_info = getattr(self, "_turn_harvested_workflow", None)

            response_data = {
                "content": response_content,
                "message_id": str(assistant_message.id),
                "tools_executed": [r.data.get('tool_name') for r in tool_results if r.data] if tool_results else [],
                "all_successful": all(r.success for r in tool_results) if tool_results else True,
                "session_context": {
                    "parameters": live_session.context.get('v5_parameters', {}),
                    "turn_count": len(conversation_history),
                    "tracked_entities": live_session.context.get('tracked_entities', {}),
                },
                # Typed UI blocks — frontend renders via component registry.
                # When non-empty, frontend suppresses the legacy `created_workflow`/
                # `automation_result` sniffing path to prevent double-render.
                "ui_blocks": ui_blocks,
            }

            # Include workflow navigation info if a workflow was created
            if created_workflow_info:
                response_data["created_workflow"] = created_workflow_info

            yield {
                "event": "response",
                "data": response_data
            }

            yield {"event": "complete", "data": trace.complete_data("done")}

        except Exception as e:
            logger.error(f"[v5] Error in process_message_v2: {e}")
            import traceback
            logger.error(f"[v5] Traceback: {traceback.format_exc()}")
            if trace.response_sent:
                # R1: once `response` is out, a failure is recorded on `complete`.
                trace.degrade("post_response_failure")
                yield {"event": "complete", "data": trace.complete_data("degraded")}
            else:
                yield {"event": "error", "data": trace.failure_data(logger, e)}
        finally:
            if claimed is not None:
                await confirmation_gate.clear(session.id, only_id=claimed["id"])

    async def _load_session_with_history(self, session_id: UUID):
        """Load session and conversation history in a single DB round trip."""
        from sqlalchemy import select, desc
        from sqlalchemy.orm import selectinload
        from models.conversation import ConversationSession, ConversationMessage

        MAX_HISTORY_MESSAGES = 10

        result = await self.db.execute(
            select(ConversationSession)
            .options(selectinload(ConversationSession.messages))
            .filter(ConversationSession.id == session_id)
        )
        session = result.scalar_one_or_none()
        if not session:
            return None, []

        # Build history from eagerly loaded messages
        all_msgs = sorted(session.messages, key=lambda m: m.timestamp)
        recent = all_msgs[-MAX_HISTORY_MESSAGES:] if len(all_msgs) > MAX_HISTORY_MESSAGES else all_msgs
        history = [{"role": msg.role, "content": msg.content} for msg in recent]
        return session, history

    async def _build_conversation_history(self, session_id: UUID) -> List[Dict[str, str]]:
        """
        Build conversation history from session messages.

        Returns list of {"role": "user"|"assistant", "content": "..."} dicts.
        Limited to last N messages to stay within context limits.

        Uses async query to avoid SQLAlchemy lazy loading issues.
        """
        from sqlalchemy import select, desc
        from models.conversation import ConversationMessage

        MAX_HISTORY_MESSAGES = 10  # Reduced from 20 to save context window

        # Query messages directly with async
        result = await self.db.execute(
            select(ConversationMessage)
            .filter(ConversationMessage.session_id == session_id)
            .order_by(desc(ConversationMessage.timestamp))
            .limit(MAX_HISTORY_MESSAGES)
        )
        messages = result.scalars().all()

        # Reverse to get chronological order (oldest first)
        messages = list(reversed(messages))

        history = []
        for msg in messages:
            history.append({
                "role": msg.role,
                "content": msg.content
            })

        return history

    def _format_history_as_prompt(self, history: List[Dict[str, str]]) -> str:
        """Format conversation history as a compact prompt string."""
        if not history:
            return ""

        formatted = "<conversation_context>\n"

        for msg in history:
            content = msg["content"]
            if msg["role"] == "assistant" and len(content) > 300:
                content = content[:300] + "..."
            role_label = "User" if msg["role"] == "user" else "Assistant"
            formatted += f"{role_label}: {content}\n\n"

        formatted += "</conversation_context>\nRespond to the latest message.\n"

        return formatted

    def _parse_json_tool_call(self, text: str, user_message: str = "") -> Optional[Dict[str, Any]]:
        """
        Parse JSON from LLM text that looks like a tool call.

        Only triggers if the extracted arguments contain information that
        appears to come from the user's message (not made up).

        Args:
            text: LLM response text
            user_message: The user's original message (to validate data)

        Returns: {"tool": "tool_name", "arguments": {...}} or None
        """
        import json
        import re

        if not text:
            return None

        try:
            # Try to find JSON in the text
            text_stripped = text.strip()

            # Direct JSON object
            if text_stripped.startswith('{') and text_stripped.endswith('}'):
                parsed = json.loads(text_stripped)
            else:
                # Try to extract JSON from text
                json_match = re.search(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', text_stripped, re.DOTALL)
                if not json_match:
                    return None
                parsed = json.loads(json_match.group())

            # Check for known tool call patterns
            if isinstance(parsed, dict):
                tool_name = None
                arguments = {}

                # Pattern 1: {"action": "create_workflow", ...}
                if 'action' in parsed:
                    tool_name = parsed['action']
                    # Everything except 'action' and meta fields becomes arguments
                    arguments = {k: v for k, v in parsed.items()
                                if k not in ['action', 'execution_plan', 'query', 'message']}

                    # Map common argument names
                    if 'workflow_name' in arguments and 'name' not in arguments:
                        arguments['name'] = arguments.pop('workflow_name')

                # Pattern 2: {"name": "...", "description": "..."} (implicit create_workflow)
                elif 'name' in parsed and 'description' in parsed:
                    tool_name = 'create_workflow'
                    arguments = parsed

                if tool_name and tool_name == 'create_workflow':
                    # Validate: only execute if the name contains SPECIFIC information
                    # that the user provided (not generic words like "legal", "workflow", etc.)
                    name = arguments.get('name', '')
                    user_lower = user_message.lower()

                    # Skip generic words that appear in typical requests
                    generic_words = {'legal', 'matter', 'workflow', 'create', 'make', 'set', 'new',
                                    'discovery', 'document', 'processing', 'e-discovery', 'ediscovery'}

                    # Get significant words from the proposed name (length > 4, not generic)
                    name_words = [w for w in name.lower().split()
                                 if len(w) > 4 and w not in generic_words]

                    # Check if any non-generic significant words match user input
                    matching_specific = sum(1 for w in name_words if w in user_lower)

                    # Also check for proper nouns (capitalized words that aren't at sentence start)
                    # These are likely user-provided names
                    words_in_name = name.split()
                    proper_nouns = [w for w in words_in_name[1:] if w[0].isupper()] if len(words_in_name) > 1 else []
                    has_user_proper_noun = any(pn.lower() in user_lower for pn in proper_nouns)

                    if matching_specific >= 1 or has_user_proper_noun:
                        # Found specific user-provided content
                        return {
                            'tool': tool_name,
                            'arguments': arguments
                        }
                    else:
                        # Name seems generic or made up
                        logger.debug(f"[v5] Skipping inferred tool call - name '{name}' doesn't contain user-specific info")
                        return None

                elif tool_name:
                    # Other tools - execute them
                    return {
                        'tool': tool_name,
                        'arguments': arguments
                    }

        except (json.JSONDecodeError, TypeError):
            pass

        return None

    @staticmethod
    def _strip_context_headers(text: str) -> str:
        """Strip leaked conversation context headers from LLM response."""
        import re
        return re.sub(
            r'^\s*\*{0,2}(Conversation (Summary|History|Context))\*{0,2}\s*\n*',
            '', text, count=1
        ).lstrip()

    def _build_v5_response(
        self,
        llm_response,
        tool_results: List,
        knowledge_items: List["KnowledgeItem"]
    ) -> str:
        """
        Build the final response, incorporating tool results if any.

        Priority:
        1. If tools executed successfully - generate a natural confirmation
        2. If no tools executed - use LLM's text (cleaned of JSON)
        3. Fallback - ask clarifying question
        """
        # If tools were executed, prioritize tool result response
        if tool_results:
            successful = [r for r in tool_results if r.success]
            failed = [r for r in tool_results if not r.success]

            # Check if all tools failed with "not found" - likely hallucination
            all_not_found = all(
                r.error and "not found" in str(r.error).lower()
                for r in failed
            ) if failed and not successful else False

            if all_not_found:
                # LLM hallucinated tool names, provide helpful response
                return "I apologize, but I encountered an issue processing your request. Let me help you directly instead.\n\nCould you tell me more specifically what you'd like to set up? For example:\n- What would you like to name this workflow/matter?\n- What should it do?"

            if successful:
                # Build natural response from tool results
                response_parts = []
                created_workflow = None  # Track for next step suggestions

                for result in successful:
                    data = result.data or {}
                    tool_name = data.get('tool_name', '')

                    # Handle workflow creation - RICH FORMAT (v5 spec requirement)
                    if data.get('workflow_name'):
                        wf_name = data.get('workflow_name')
                        wf_id = data.get('workflow_id', '')
                        wf_id_short = wf_id[:8] if wf_id else ''
                        created_workflow = {'name': wf_name, 'id': wf_id}

                        # Rich response format with configuration details
                        response_parts.append(f"✅ **Created workflow: {wf_name}**")
                        if wf_id_short:
                            response_parts.append(f"   ID: `{wf_id_short}...`")

                        # Add configuration summary if available
                        if data.get('description'):
                            response_parts.append(f"   Description: {data.get('description')}")

                        # Show features enabled (from spec lines 826-841)
                        response_parts.append("\n**Configuration:**")
                        response_parts.append("- Status: Ready to configure")
                        response_parts.append("- Automation: Enabled")
                        if data.get('industry'):
                            response_parts.append(f"- Industry: {data.get('industry').title()}")

                    # Handle list_workflows or discover_workflows - summarize the workflows
                    elif data.get('workflows') and tool_name in ('list_workflows', 'discover_workflows'):
                        workflows = data.get('workflows', [])
                        count = data.get('count', len(workflows))
                        if count > 0:
                            response_parts.append(f"Found **{count} workflows**:\n")
                            for wf in workflows[:10]:  # Show first 10
                                name = wf.get('name', 'Unnamed')
                                status = wf.get('status', 'unknown')
                                response_parts.append(f"- **{name}** ({status})")
                        else:
                            response_parts.append("No workflows found.")

                    # Handle list_templates
                    elif tool_name == 'list_templates':
                        templates = data.get('templates', [])
                        count = data.get('count', len(templates))
                        if count > 0:
                            response_parts.append(f"Found **{count} templates**:\n")
                            for t in templates[:10]:
                                name = t.get('name', 'Unnamed')
                                response_parts.append(f"- **{name}**")
                        else:
                            response_parts.append("No templates found in the database. Templates may need to be loaded.")

                    # Handle list_agents
                    elif tool_name == 'list_agents':
                        agents = data.get('agents', [])
                        count = data.get('count', len(agents))
                        if count > 0:
                            response_parts.append(f"Found **{count} agents**:\n")
                            for a in agents[:10]:
                                name = a.get('name', 'Unnamed')
                                response_parts.append(f"- **{name}**")
                        else:
                            response_parts.append("No agents currently configured.")

                    # Handle list_integrations
                    elif tool_name == 'list_integrations':
                        integrations = data.get('integrations', [])
                        count = len(integrations)
                        if count > 0:
                            response_parts.append(f"Found **{count} integrations**:\n")
                            for i in integrations[:10]:
                                name = i.get('name', 'Unnamed')
                                response_parts.append(f"- **{name}**")
                        else:
                            response_parts.append("No integrations configured yet.")

                    # Handle help
                    elif tool_name == 'get_help' and data.get('help'):
                        response_parts.append(data.get('help'))

                    # Handle system status
                    elif tool_name == 'get_system_status':
                        status = data.get('status', 'unknown')
                        response_parts.append(f"System status: **{status}**")
                        if data.get('services'):
                            for svc, svc_status in data.get('services', {}).items():
                                response_parts.append(f"- {svc}: {svc_status}")

                    # Handle generic message
                    elif data.get('message'):
                        response_parts.append(data.get('message'))

                    # Fallback
                    else:
                        response_parts.append(f"{tool_name.replace('_', ' ').title()} completed.")

                response = "\n".join(response_parts)

                # =================================================================
                # NEXT STEP SUGGESTIONS (v5 spec requirement - lines 836-841)
                # After a successful action, offer relevant follow-up options
                # =================================================================
                if created_workflow:
                    response += "\n\n**Would you like me to:**"
                    response += "\n1. View/Edit this workflow in the editor"
                    response += "\n2. Add a description or configure this workflow"
                    response += "\n3. Set up triggers or schedule"
                    response += "\n4. Connect to an integration (Slack, Email, etc.)"
                    response += "\n5. Create another workflow"
                    response += "\n\nJust tell me what you'd like to do next!"

                    # Store workflow_id in session for frontend navigation
                    # This will be included in the response for the frontend to use
                    if hasattr(self, '_last_created_workflow_id'):
                        self._last_created_workflow_id = created_workflow.get('id')
                    else:
                        self._last_created_workflow_id = created_workflow.get('id')

                if failed:
                    response += "\n\n⚠️ Some actions encountered issues:\n"
                    for result in failed:
                        tool_name = result.data.get('tool_name', 'action') if result.data else 'action'
                        response += f"- {tool_name}: {result.error}\n"

                return response.strip()

            # All failed but not "not found"
            if failed:
                # Check if any failure is a "needs_clarification" - use that message instead of error
                for result in failed:
                    if result.data and result.data.get('needs_clarification'):
                        return result.data.get('message', "Could you provide more details?")

                # Otherwise show errors
                response = "I encountered some issues:\n"
                for result in failed:
                    tool_name = result.data.get('tool_name', 'action') if result.data else 'action'
                    response += f"- {tool_name}: {result.error}\n"
                return response

        # No tools executed - use LLM's response (will be cleaned by _strip_json_from_response)
        response = self._strip_context_headers(llm_response.text or "")

        # If LLM response is just JSON, don't use it
        if response.strip().startswith('{') and response.strip().endswith('}'):
            # LLM output JSON instead of natural language
            response = ""

        # If no response at all, generate one based on knowledge
        if not response and knowledge_items:
            templates = [k for k in knowledge_items if k.type == "template"]
            if templates:
                response = "I found some relevant resources that might help. "
                response += "Could you tell me more about what you'd like to accomplish?"

        # Fallback
        if not response:
            response = "I'm here to help. Could you tell me more about what you'd like to do?"

        return response

    async def _update_session_context_v5(
        self,
        session,
        user_content: str,
        assistant_content: str,
        tool_results: List
    ):
        """
        Update session context after a conversation turn.

        v5 ENHANCEMENT: Now includes EXPLICIT parameter extraction from user messages,
        not just relying on LLM memory. This makes parameter tracking more reliable.
        """
        from datetime import datetime
        from sqlalchemy.orm import attributes

        if session.context is None:
            session.context = {}

        # Initialize v5 parameters dict if needed
        if 'v5_parameters' not in session.context:
            session.context['v5_parameters'] = {}

        # =================================================================
        # EXPLICIT PARAMETER EXTRACTION (spec requirement)
        # Extract parameters from user's message each turn
        # =================================================================
        extracted_params = self._extract_parameters_from_turn(user_content)
        if extracted_params:
            # Merge with existing parameters (new values override old)
            session.context['v5_parameters'].update(extracted_params)
            logger.info(f"[v5 Params] Extracted from turn: {extracted_params}")
            logger.info(f"[v5 Params] Accumulated: {session.context['v5_parameters']}")

        # Track tool execution results
        if tool_results:
            if 'v5_tool_history' not in session.context:
                session.context['v5_tool_history'] = []

            for result in tool_results:
                data = result.data if isinstance(result.data, dict) else {}
                entry = {
                    'tool': data.get('tool_name'),
                    'success': result.success,
                    'timestamp': str(datetime.utcnow())
                }
                # An integration run names its adapter and action (platform gap G118).
                if data.get('tool_name') == 'execute_integration':
                    entry['adapter_name'] = data.get('adapter_name')
                    entry['action'] = data.get('action')
                session.context['v5_tool_history'].append(entry)

            # Store workflow/agent details if created
            for result in tool_results:
                if result.success and result.data:
                    if 'workflow_id' in result.data:
                        session.context['v5_parameters']['workflow_id'] = result.data['workflow_id']
                        session.context['v5_parameters']['last_created_workflow'] = result.data.get('workflow_name', '')
                    if 'workflow_name' in result.data:
                        session.context['v5_parameters']['workflow_name'] = result.data['workflow_name']
                    if 'agent_id' in result.data:
                        session.context['v5_parameters']['agent_id'] = result.data['agent_id']

        # Track turn count
        session.context['v5_parameters']['turn_count'] = session.context['v5_parameters'].get('turn_count', 0) + 1

        # Mark context as modified (caller is responsible for committing)
        attributes.flag_modified(session, 'context')

    def _extract_parameters_from_turn(self, user_content: str) -> Dict[str, Any]:
        """
        Extract explicit parameters from user's message.

        This is the v5 spec requirement for explicit parameter accumulation
        instead of relying solely on LLM memory.

        Extracts:
        - Names: "Call it X", "Name it X", direct names after being asked
        - Descriptions: "It should do X", "for X purposes"
        - Industry: Legal, healthcare, finance keywords
        - Numeric values: document counts, amounts
        """
        import re
        extracted = {}
        content_lower = user_content.lower()

        # =================================================================
        # Extract NAME patterns
        # =================================================================
        # Pattern: "Call it X" or "Name it X" or "Let's call it X"
        name_patterns = [
            r"call it\s+['\"]?([^'\".,!?]+)['\"]?",
            r"name it\s+['\"]?([^'\".,!?]+)['\"]?",
            r"let'?s? call it\s+['\"]?([^'\".,!?]+)['\"]?",
            r"named?\s+['\"]([^'\"]+)['\"]",
            r'^["\']([^"\']+)["\']$',  # Just a quoted name
        ]
        for pattern in name_patterns:
            match = re.search(pattern, user_content, re.IGNORECASE)
            if match:
                name = match.group(1).strip()
                if name and len(name) > 2:
                    extracted['workflow_name'] = name
                    break

        # If no pattern matched but this looks like a direct name response
        # (short message after being asked for a name)
        if 'workflow_name' not in extracted:
            # Single line, relatively short, no question marks
            if len(user_content) < 100 and '\n' not in user_content and '?' not in user_content:
                # Check if it's not a command/action word
                action_words = ['create', 'show', 'list', 'help', 'what', 'how', 'why', 'yes', 'no']
                first_word = user_content.split()[0].lower() if user_content.split() else ''
                if first_word not in action_words:
                    # Could be a name - let LLM validate, but store as potential
                    extracted['potential_name'] = user_content.strip()

        # =================================================================
        # Extract DESCRIPTION patterns
        # =================================================================
        desc_patterns = [
            r"it should\s+(.+?)(?:\.|$)",
            r"that\s+(?:will|should|can)\s+(.+?)(?:\.|$)",
            r"for\s+(.+?)\s+purposes?",
            r"to\s+handle\s+(.+?)(?:\.|$)",
        ]
        for pattern in desc_patterns:
            match = re.search(pattern, user_content, re.IGNORECASE)
            if match:
                desc = match.group(1).strip()
                if desc and len(desc) > 5:
                    extracted['description'] = desc
                    break

        # =================================================================
        # Extract INDUSTRY context
        # =================================================================
        industry_keywords = {
            'legal': ['legal', 'e-discovery', 'ediscovery', 'litigation', 'attorney', 'law', 'court', 'matter', 'deposition'],
            'healthcare': ['healthcare', 'medical', 'patient', 'hipaa', 'clinical', 'hospital'],
            'finance': ['financial', 'banking', 'trading', 'investment', 'accounting', 'invoice'],
            'hr': ['employee', 'onboarding', 'hiring', 'recruitment', 'hr', 'human resources'],
        }
        for industry, keywords in industry_keywords.items():
            if any(kw in content_lower for kw in keywords):
                extracted['industry'] = industry
                break

        # =================================================================
        # Extract NUMERIC values
        # =================================================================
        # Document count: "4000 documents", "thousands of files"
        doc_count_patterns = [
            r'(\d+(?:,\d{3})*)\s*(?:documents?|files?|records?|emails?)',
            r'(\d+)k\s*(?:documents?|files?)',
        ]
        for pattern in doc_count_patterns:
            match = re.search(pattern, user_content, re.IGNORECASE)
            if match:
                count_str = match.group(1).replace(',', '')
                if 'k' in user_content[match.start():match.end()].lower():
                    count_str = str(int(count_str) * 1000)
                extracted['document_count'] = int(count_str)
                break

        return extracted