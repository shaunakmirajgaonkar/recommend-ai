"""
Redis wrapper for real-time recommendation caching. If Redis isn't running,
every call fails safe (returns None / no-ops) so the app still works -
just without caching, meaning every request recomputes recommendations.
"""
import json
import logging
from typing import Optional, Any

import redis

from app.config import settings

logger = logging.getLogger("recommendai.cache")

try:
    _client = redis.Redis(
        host=settings.REDIS_HOST, port=settings.REDIS_PORT, db=settings.REDIS_DB,
        socket_connect_timeout=1, socket_timeout=1, decode_responses=True,
    )
    _client.ping()
    _redis_available = True
    logger.info(f"Connected to Redis at {settings.REDIS_HOST}:{settings.REDIS_PORT}")
except Exception as e:
    _client = None
    _redis_available = False
    logger.warning(f"Redis unavailable ({e}) - recommendations will not be cached, but the app will still work.")


def get_cached_recommendations(user_id: str) -> Optional[Any]:
    if not _redis_available:
        return None
    try:
        raw = _client.get(f"recs:{user_id}")
        return json.loads(raw) if raw else None
    except Exception as e:
        logger.warning(f"Redis get failed: {e}")
        return None


def set_cached_recommendations(user_id: str, recommendations: Any, ttl_seconds: int = 300) -> None:
    if not _redis_available:
        return
    try:
        _client.setex(f"recs:{user_id}", ttl_seconds, json.dumps(recommendations))
    except Exception as e:
        logger.warning(f"Redis set failed: {e}")


def invalidate_user_cache(user_id: str) -> None:
    """Called after a new interaction so stale cached recommendations don't
    linger - the next request recomputes fresh ones."""
    if not _redis_available:
        return
    try:
        _client.delete(f"recs:{user_id}")
    except Exception as e:
        logger.warning(f"Redis invalidate failed: {e}")


def is_available() -> bool:
    return _redis_available
