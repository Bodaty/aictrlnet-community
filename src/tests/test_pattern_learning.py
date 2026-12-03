"""Tests for multi-tier pattern learning system.

Tests cover:
- Pattern learning service (multi-tier retrieval with priority cascade)
"""

import pytest
from unittest.mock import AsyncMock, patch, MagicMock
from datetime import datetime, timedelta
from uuid import uuid4

from services.pattern_learning_service import PatternLearningService
from models.knowledge import LearnedPattern


@pytest.fixture
def mock_db_session():
    """Create a mock database session."""
    session = AsyncMock()
    session.execute = AsyncMock()
    session.add = MagicMock()
    session.commit = AsyncMock()
    session.refresh = AsyncMock()
    return session


@pytest.fixture
def user_pattern():
    """Create a user-scoped pattern."""
    return LearnedPattern(
        id=uuid4(),
        pattern_type="intent_action",
        pattern_signature="automate_sales_pipeline",
        pattern_data={
            "intent": "automate sales pipeline",
            "action": "create_crm_workflow",
            "parameters": {"stages": ["lead", "qualified", "closed"]}
        },
        confidence_score=0.85,
        occurrence_count=15,
        success_count=13,  # 0.87 of 15
        scope="user",
        user_id="user-123",
        organization_id=None,
        is_shareable=True,
        contains_sensitive_data=False,
        anonymized=False,
        first_observed=datetime.utcnow() - timedelta(days=10)
    )


@pytest.fixture
def org_pattern():
    """Create an organization-scoped pattern."""
    return LearnedPattern(
        id=uuid4(),
        pattern_type="sequence",
        pattern_signature="email_followup_sequence",
        pattern_data={
            "intent_sequence": [{"intent": "send_email"}, {"intent": "send_followup"}],
            "steps": ["send_email", "wait_2_days", "send_followup"],
            "success_indicators": ["email_opened", "link_clicked"]
        },
        confidence_score=0.82,
        occurrence_count=55,
        success_count=49,  # 0.89 of 55
        scope="organization",
        user_id=None,
        organization_id=uuid4(),
        promoted_from_scope="user",
        contributing_users_count=8,
        is_shareable=True,
        contains_sensitive_data=False,
        anonymized=True,
        first_observed=datetime.utcnow() - timedelta(days=30)
    )


@pytest.fixture
def global_pattern():
    """Create a global pattern."""
    return LearnedPattern(
        id=uuid4(),
        pattern_type="parameter",
        pattern_signature="email_send_optimal_time",
        pattern_data={
            "intent": "automate sales pipeline",
            "parameter": "send_time",
            "optimal_value": "10:00 AM",
            "success_correlation": 0.92
        },
        confidence_score=0.91,
        occurrence_count=150,
        success_count=140,  # 0.93 of 150
        scope="global",
        user_id=None,
        organization_id=None,
        promoted_from_scope="organization",
        contributing_users_count=25,
        is_shareable=True,
        contains_sensitive_data=False,
        anonymized=True,
        first_observed=datetime.utcnow() - timedelta(days=90)
    )


class TestPatternLearningService:
    """Test pattern learning service with multi-tier retrieval."""

    @pytest.mark.asyncio
    async def test_get_relevant_patterns_priority_cascade(
        self, mock_db_session, user_pattern, org_pattern, global_pattern
    ):
        """Test multi-tier retrieval with priority cascade."""
        service = PatternLearningService(mock_db_session)

        # Mock database queries to return patterns from all tiers
        mock_user_result = MagicMock()
        mock_user_result.scalars.return_value.all.return_value = [user_pattern]

        mock_org_result = MagicMock()
        mock_org_result.scalars.return_value.all.return_value = [org_pattern]

        mock_global_result = MagicMock()
        mock_global_result.scalars.return_value.all.return_value = [global_pattern]

        mock_db_session.execute.side_effect = [
            mock_user_result,
            mock_org_result,
            mock_global_result
        ]

        context = {"primary_intent": "automate sales pipeline", "recent_intents": ["send_email"]}

        patterns = await service.get_relevant_patterns(
            context=context,
            user_id="user-123",
            organization_id=str(uuid4())
        )

        # One relevant pattern per tier, in priority order: the user's, then the organisation's,
        # then the global one
        assert [p.scope for p in patterns] == ["user", "organization", "global"]

    @pytest.mark.asyncio
    async def test_deduplication_across_tiers(self, mock_db_session):
        """Test that user patterns override org/global with same signature."""
        service = PatternLearningService(mock_db_session)

        # Create patterns with same signature across tiers
        signature = "common_pattern"

        user_p = LearnedPattern(
            id=uuid4(),
            pattern_signature=signature,
            pattern_type="intent_action",
            pattern_data={"intent": "test", "version": "user"},
            scope="user",
            user_id="user-123",
            confidence_score=0.8,
            occurrence_count=5,
            success_count=4,  # 0.85 of 5
        )

        org_p = LearnedPattern(
            id=uuid4(),
            pattern_signature=signature,
            pattern_type="intent_action",
            pattern_data={"intent": "test", "version": "org"},
            scope="organization",
            organization_id=uuid4(),
            confidence_score=0.85,
            occurrence_count=20,
            success_count=18,  # 0.88 of 20
        )

        mock_user_result = MagicMock()
        mock_user_result.scalars.return_value.all.return_value = [user_p]

        mock_org_result = MagicMock()
        mock_org_result.scalars.return_value.all.return_value = [org_p]

        mock_global_result = MagicMock()
        mock_global_result.scalars.return_value.all.return_value = []

        mock_db_session.execute.side_effect = [
            mock_user_result,
            mock_org_result,
            mock_global_result
        ]

        context = {"primary_intent": "test"}
        patterns = await service.get_relevant_patterns(
            context=context,
            user_id="user-123",
            organization_id=str(uuid4())
        )

        # The org version is dropped: the user's own pattern with the same signature wins
        matched = [p for p in patterns if p.pattern_signature == signature]
        assert len(matched) == 1
        assert matched[0].pattern_data["version"] == "user"

    @pytest.mark.asyncio
    async def test_store_pattern_with_scoping(self, mock_db_session):
        """Test storing patterns with proper user/org scoping."""
        service = PatternLearningService(mock_db_session)

        # Mock check for existing pattern
        mock_existing_result = MagicMock()
        mock_existing_result.scalar_one_or_none.return_value = None
        mock_db_session.execute.return_value = mock_existing_result

        pattern = {
            "type": "intent_to_action",
            "signature": "new_pattern",
            "data": {"intent": "test", "action": "do_something"},
            "confidence": 0.8
        }

        await service._store_pattern(
            pattern=pattern,
            user_id="user-123",
            organization_id=str(uuid4())
        )

        # Verify pattern was added with correct scoping
        mock_db_session.add.assert_called_once()
        added_pattern = mock_db_session.add.call_args[0][0]

        assert added_pattern.scope == "user"
        assert added_pattern.user_id == "user-123"
        assert added_pattern.is_shareable is True
        assert added_pattern.contains_sensitive_data is False
