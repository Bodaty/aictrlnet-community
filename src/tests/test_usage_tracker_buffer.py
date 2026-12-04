"""Tests for usage tracking."""

import pytest
from datetime import datetime, timedelta
from unittest.mock import Mock, AsyncMock, patch

from core.usage_tracker import UsageTracker


@pytest.fixture
async def mock_db():
    """Mock database session."""
    db = AsyncMock()
    # Mock db.execute so _get_limit_for_tenant's query returns no override
    mock_result = Mock()
    mock_result.scalar_one_or_none = Mock(return_value=None)
    db.execute = AsyncMock(return_value=mock_result)
    return db


@pytest.fixture
async def mock_cache():
    """Mock cache instance."""
    cache = AsyncMock()
    cache.get = AsyncMock(return_value=None)
    cache.set = AsyncMock()
    cache.delete = AsyncMock()
    return cache


class TestUsageTracker:
    """Test usage tracking functionality."""
    
    @pytest.mark.asyncio
    async def test_usage_tracking(self, mock_db):
        """Test basic usage tracking."""
        tracker = UsageTracker(mock_db)
        
        # Track usage
        await tracker.track_usage(
            tenant_id="tenant1",
            metric_type="api_calls",
            value=5.0,
            metadata={"endpoint": "/api/test"}
        )
        
        # Check buffer
        assert "tenant1:api_calls" in tracker._buffer
        assert tracker._buffer["tenant1:api_calls"]["value"] == 5.0
        assert tracker._buffer["tenant1:api_calls"]["count"] == 1
    
    @pytest.mark.asyncio
    async def test_buffer_flushing(self, mock_db):
        """Test buffer flushing to database."""
        tracker = UsageTracker(mock_db)
        valid_tenant = "550e8400-e29b-41d4-a716-446655440000"

        # Add to buffer
        await tracker.track_usage(valid_tenant, "api_calls", 10)
        await tracker.track_usage(valid_tenant, "api_calls", 5)

        # Buffer should combine
        assert tracker._buffer[f"{valid_tenant}:api_calls"]["value"] == 15.0
        assert tracker._buffer[f"{valid_tenant}:api_calls"]["count"] == 2

        # Mock db operations
        mock_db.add = Mock()
        mock_db.commit = AsyncMock()

        # Flush buffer
        await tracker.flush_buffer()

        # Buffer should be empty
        assert len(tracker._buffer) == 0

        # Should have added to db
        assert mock_db.add.called
    
    @pytest.mark.asyncio
    async def test_api_call_tracking(self, mock_db):
        """Test API call tracking helper."""
        tracker = UsageTracker(mock_db)
        
        await tracker.track_api_call(
            tenant_id="tenant1",
            endpoint="/api/workflows",
            method="POST",
            response_time_ms=150.5,
            status_code=201
        )
        
        # Check metadata
        buffer_key = "tenant1:api_calls"
        assert buffer_key in tracker._buffer
        metadata = tracker._buffer[buffer_key].get("metadata", [])
        assert len(metadata) == 1
        assert metadata[0]["endpoint"] == "/api/workflows"
        assert metadata[0]["response_time_ms"] == 150.5
    
    @pytest.mark.asyncio
    async def test_usage_summary(self, mock_db):
        """Test usage summary generation."""
        tracker = UsageTracker(mock_db)
        
        # Mock query results
        mock_result = Mock()
        mock_result.metric_type = "api_calls"
        mock_result.total_value = 1000.0
        mock_result.total_count = 1000
        mock_result.record_count = 50
        
        mock_db.execute = AsyncMock()
        mock_db.execute.return_value.all = Mock(return_value=[mock_result])
        
        # Get summary
        summary = await tracker.get_usage_summary("tenant1")
        
        assert summary["tenant_id"] == "tenant1"
        assert "api_calls" in summary["metrics"]
        assert summary["metrics"]["api_calls"]["total_value"] == 1000.0
