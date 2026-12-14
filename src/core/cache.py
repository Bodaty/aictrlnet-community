"""
Redis caching service for AICtrlNet FastAPI.

This module provides caching functionality using Redis for improved performance.
"""

import json
import logging
from typing import Any, Optional, Union
from functools import wraps
import asyncio
import time

from redis import asyncio as aioredis
from redis.exceptions import RedisError
from aiocache import Cache
from aiocache.serializers import JsonSerializer

from .config import get_settings

logger = logging.getLogger(__name__)

# After a failed connect, get_cache dials again once the backoff has passed: 1 s, doubling to 60 s.
RECONNECT_BACKOFF_INITIAL_SECONDS = 1.0
RECONNECT_BACKOFF_MAX_SECONDS = 60.0
_clock = time.monotonic


class RedisCache:
    """Redis cache service for AICtrlNet."""
    
    def __init__(self):
        self.settings = get_settings()
        self._redis_client: Optional[aioredis.Redis] = None
        self._aiocache: Optional[Cache] = None
        self._backoff = 0.0
        self._next_dial_at = 0.0

    async def connect(self):
        """Connect to Redis server.

        Schedules the next dial before this one, so concurrent callers of get_cache don't all dial
        while it is in flight; a success clears the backoff.
        """
        self._backoff = (
            min(self._backoff * 2, RECONNECT_BACKOFF_MAX_SECONDS)
            if self._backoff else RECONNECT_BACKOFF_INITIAL_SECONDS
        )
        self._next_dial_at = _clock() + self._backoff
        client = None
        try:
            # Connect to Redis
            client = await aioredis.from_url(
                self.settings.REDIS_URL,
                encoding="utf-8",
                decode_responses=True,
                max_connections=10,
                socket_connect_timeout=2,
            )
            
            # Test connection
            await client.ping()
            
            # Setup aiocache with Redis backend
            self._aiocache = Cache(
                Cache.REDIS,
                endpoint=self.settings.REDIS_HOST,
                port=self.settings.REDIS_PORT,
                password=self.settings.REDIS_PASSWORD if self.settings.REDIS_PASSWORD else None,
                serializer=JsonSerializer(),
                namespace=f"aictrlnet_{self.settings.EDITION}",
            )
            
            self._redis_client = client
            self._backoff = 0.0
            logger.info(f"Connected to Redis at {self.settings.REDIS_URL}")

        except Exception as e:
            logger.error(f"Failed to connect to Redis (next try in {self._backoff:.0f}s): {e}")
            # Don't fail the app if Redis is not available
            if client is not None:
                try:
                    await client.aclose()
                except Exception:
                    pass
            self._redis_client = None
            self._aiocache = None
    
    async def disconnect(self):
        """Disconnect from Redis server."""
        if self._redis_client:
            await self._redis_client.close()
            logger.info("Disconnected from Redis")
    
    async def get(self, key: str) -> Optional[Any]:
        """Get value from cache."""
        if not self._redis_client:
            return None
            
        try:
            value = await self._redis_client.get(key)
            if value:
                return json.loads(value)
            return None
        except Exception as e:
            logger.error(f"Redis get error for key {key}: {e}")
            return None
    
    async def set(self, key: str, value: Any, expire: int = 300) -> bool:
        """Set value in cache with expiration."""
        if not self._redis_client:
            return False
            
        try:
            serialized = json.dumps(value)
            await self._redis_client.set(key, serialized, ex=expire)
            return True
        except Exception as e:
            logger.error(f"Redis set error for key {key}: {e}")
            return False
    
    async def delete(self, key: str) -> bool:
        """Delete value from cache."""
        if not self._redis_client:
            return False
            
        try:
            await self._redis_client.delete(key)
            return True
        except Exception as e:
            logger.error(f"Redis delete error for key {key}: {e}")
            return False
    
    async def exists(self, key: str) -> bool:
        """Check if key exists in cache."""
        if not self._redis_client:
            return False
            
        try:
            return await self._redis_client.exists(key) > 0
        except Exception as e:
            logger.error(f"Redis exists error for key {key}: {e}")
            return False
    
    async def clear_pattern(self, pattern: str) -> int:
        """Clear all keys matching pattern."""
        if not self._redis_client:
            return 0
            
        try:
            keys = []
            async for key in self._redis_client.scan_iter(match=pattern):
                keys.append(key)
            
            if keys:
                return await self._redis_client.delete(*keys)
            return 0
        except Exception as e:
            logger.error(f"Redis clear pattern error for {pattern}: {e}")
            return 0
    
    async def increment(self, key: str, delta: int = 1) -> int:
        """Increment a counter in cache."""
        if not self._redis_client:
            return 0
            
        try:
            return await self._redis_client.incrby(key, delta)
        except Exception as e:
            logger.error(f"Redis increment error for key {key}: {e}")
            return 0
    
    async def incr_with_ttl(self, key: str, ttl_seconds: int) -> int:
        """Atomically increment a counter, setting its TTL on first creation.

        Returns the post-increment count, or 0 if Redis is unavailable (callers
        treat 0 as "store down" and use a per-process window). Used for fixed-window rate limits.
        """
        if not self._redis_client:
            return 0
        try:
            count = await self._redis_client.incr(key)
            if count == 1:
                await self._redis_client.expire(key, ttl_seconds)
            return count
        except Exception as e:
            logger.error(f"Redis incr_with_ttl error for key {key}: {e}")
            return 0

    def cache_key(self, prefix: str, *args, **kwargs) -> str:
        """Generate cache key from prefix and arguments."""
        parts = [prefix]
        parts.extend(str(arg) for arg in args)
        parts.extend(f"{k}:{v}" for k, v in sorted(kwargs.items()))
        return ":".join(parts)


# Global cache instance
_cache: Optional[RedisCache] = None
_cache_loop: Optional[asyncio.AbstractEventLoop] = None


def get_connected_client() -> Optional[aioredis.Redis]:
    """The already-connected redis client, or None.

    Only returns it when it belongs to the current running loop — redis
    connections are loop-bound, and a client left over from another loop
    raises "Event loop is closed" on use. Sync helper for callers that
    cannot await get_cache().
    """
    try:
        if (
            _cache is not None
            and _cache._redis_client is not None
            and _cache_loop is asyncio.get_running_loop()
        ):
            return _cache._redis_client
    except RuntimeError:
        pass
    return None


async def get_cache() -> RedisCache:
    """Get global cache instance.

    Rebuilt when called from a different event loop than the one it
    connected on: redis connections are loop-bound, so a client surviving
    a per-test loop would raise "Event loop is closed" everywhere. In
    production there is one loop. A connect that failed is retried on a
    later call once its backoff has passed, so one refused dial doesn't
    leave the worker without a cache until it restarts.
    """
    global _cache, _cache_loop
    loop = asyncio.get_running_loop()
    if _cache is None or _cache_loop is not loop:
        _cache = RedisCache()
        _cache_loop = loop
        await _cache.connect()
    elif _cache._redis_client is None and _clock() >= _cache._next_dial_at:
        await _cache.connect()
    return _cache


def cache_result(
    prefix: str,
    expire: int = 300,
    key_builder: Optional[callable] = None,
):
    """
    Decorator to cache function results.
    
    Args:
        prefix: Cache key prefix
        expire: Expiration time in seconds
        key_builder: Optional function to build cache key
    """
    def decorator(func):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            cache = await get_cache()
            
            # Build cache key
            if key_builder:
                cache_key = key_builder(*args, **kwargs)
            else:
                # Skip 'self' for methods
                cache_args = args[1:] if args and hasattr(args[0], '__class__') else args
                cache_key = cache.cache_key(prefix, *cache_args, **kwargs)
            
            # Try to get from cache
            cached_value = await cache.get(cache_key)
            if cached_value is not None:
                logger.debug(f"Cache hit for {cache_key}")
                return cached_value
            
            # Call original function
            result = await func(*args, **kwargs)
            
            # Store in cache
            await cache.set(cache_key, result, expire)
            logger.debug(f"Cached result for {cache_key}")
            
            return result
        
        return wrapper
    return decorator


def invalidate_cache(patterns: Union[str, list[str]]):
    """
    Decorator to invalidate cache patterns after function execution.
    
    Args:
        patterns: Cache key pattern(s) to invalidate
    """
    def decorator(func):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            # Call original function
            result = await func(*args, **kwargs)
            
            # Invalidate cache
            cache = await get_cache()
            if isinstance(patterns, str):
                await cache.clear_pattern(patterns)
            else:
                for pattern in patterns:
                    await cache.clear_pattern(pattern)
            
            return result
        
        return wrapper
    return decorator


# Cache key builders for common patterns
def task_cache_key(task_id: str = None, **kwargs) -> str:
    """Build cache key for task operations."""
    if task_id:
        return f"task:{task_id}"
    return f"tasks:{':'.join(f'{k}:{v}' for k, v in sorted(kwargs.items()))}"


def workflow_cache_key(workflow_id: str = None, **kwargs) -> str:
    """Build cache key for workflow operations."""
    if workflow_id:
        return f"workflow:{workflow_id}"
    return f"workflows:{':'.join(f'{k}:{v}' for k, v in sorted(kwargs.items()))}"


def user_cache_key(user_id: str = None, username: str = None, **kwargs) -> str:
    """Build cache key for user operations."""
    if user_id:
        return f"user:id:{user_id}"
    elif username:
        return f"user:username:{username}"
    return f"users:{':'.join(f'{k}:{v}' for k, v in sorted(kwargs.items()))}"