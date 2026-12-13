# ==============================================================================
# File: src/db/cache.py
# Description: Redis deduplication and inference caching service using SHA-256
#              exact lookup and perceptual hash (imagehash.phash) near-duplicate
#              matching, plus cache hit/miss telemetry.
# ==============================================================================

import json
import os
import threading
from typing import Any, Dict, Optional

import imagehash
from PIL import Image
from redis import Redis

from src.utils.logger import app_logger

DEFAULT_CACHE_TTL_SECONDS = int(os.getenv("REDIS_CACHE_TTL_SECONDS", str(7 * 24 * 3600)))
DEFAULT_PHASH_MAX_DISTANCE = int(os.getenv("PHASH_MAX_DISTANCE", "8"))


def compute_phash(image: Image.Image) -> str:
    """Compute a 64-bit perceptual hash hex string for a PIL image."""
    return str(imagehash.phash(image.convert("RGB")))


def phash_hamming_distance(phash_a: str, phash_b: str) -> int:
    """Return Hamming distance between two hex perceptual hashes."""
    return int(imagehash.hex_to_hash(phash_a) - imagehash.hex_to_hash(phash_b))


class RedisCache:
    """
    Redis-backed inference prediction cache with exact SHA-256 lookup
    and secondary perceptual hash (pHash) near-duplicate detection.
    Degrades gracefully when Redis is unavailable without blocking inference.
    """

    STATS_HITS_KEY = "guard:stats:cache_hits"
    STATS_MISSES_KEY = "guard:stats:cache_misses"

    def __init__(
        self,
        redis_url: Optional[str] = None,
        ttl_seconds: int = DEFAULT_CACHE_TTL_SECONDS,
        phash_max_distance: int = DEFAULT_PHASH_MAX_DISTANCE,
    ):
        self.redis_url = (redis_url or os.getenv("REDIS_URL", "redis://localhost:6379/0")).strip()
        self.ttl_seconds = int(ttl_seconds)
        self.phash_max_distance = int(phash_max_distance)
        self._lock = threading.Lock()
        self._local_hits = 0
        self._local_misses = 0
        self._client: Optional[Redis] = None
        self._init_client()

    def _init_client(self) -> None:
        try:
            client = Redis.from_url(
                self.redis_url,
                decode_responses=True,
                socket_connect_timeout=0.5,
                socket_timeout=0.5,
            )
            client.ping()
            self._client = client
            app_logger.info(f"RedisCache connected ({self.redis_url}).")
        except Exception as exc:
            app_logger.warning(f"RedisCache unavailable ({exc}); operating in DB-only mode.")
            self._client = None

    def _get_live_client(self) -> Optional[Redis]:
        if self._client is not None:
            return self._client
        return None

    def is_connected(self) -> bool:
        client = self._get_live_client()
        if client is None:
            return False
        try:
            return bool(client.ping())
        except Exception:
            return False

    @staticmethod
    def prediction_key(model_version: str, sha256_hash: str) -> str:
        return f"guard:pred:{model_version}:{sha256_hash}"

    @staticmethod
    def phash_index_key(model_version: str) -> str:
        return f"guard:phash_index:{model_version}"

    def record_hit(self) -> None:
        with self._lock:
            self._local_hits += 1
        client = self._get_live_client()
        if client is not None:
            try:
                client.incr(self.STATS_HITS_KEY)
            except Exception:
                pass

    def record_miss(self) -> None:
        with self._lock:
            self._local_misses += 1
        client = self._get_live_client()
        if client is not None:
            try:
                client.incr(self.STATS_MISSES_KEY)
            except Exception:
                pass

    def get_prediction(
        self,
        model_version: str,
        sha256_hash: str,
        phash: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Look up cached prediction by exact SHA-256 first, then by perceptual hash
        near-duplicate index. Returns dict with 'payload' and 'is_near_duplicate',
        or None on cache miss.
        """
        client = self._get_live_client()
        if client is None:
            return None

        try:
            exact_raw = client.get(self.prediction_key(model_version, sha256_hash))
            if exact_raw:
                self.record_hit()
                return {
                    "payload": json.loads(exact_raw),
                    "is_near_duplicate": False,
                    "cache_hit": True,
                }

            if phash:
                index_key = self.phash_index_key(model_version)
                matched_sha = client.hget(index_key, phash)

                if not matched_sha and self.phash_max_distance > 0:
                    candidates = client.hgetall(index_key)
                    best_dist = self.phash_max_distance + 1
                    for cand_phash, cand_sha in candidates.items():
                        try:
                            dist = phash_hamming_distance(phash, cand_phash)
                        except Exception:
                            continue
                        if dist <= self.phash_max_distance and dist < best_dist:
                            best_dist = dist
                            matched_sha = cand_sha

                if matched_sha:
                    near_raw = client.get(self.prediction_key(model_version, matched_sha))
                    if near_raw:
                        self.record_hit()
                        return {
                            "payload": json.loads(near_raw),
                            "is_near_duplicate": matched_sha != sha256_hash,
                            "cache_hit": True,
                        }
        except Exception as exc:
            app_logger.warning(f"RedisCache lookup error ({exc}).")

        return None

    def set_prediction(
        self,
        model_version: str,
        sha256_hash: str,
        payload: Dict[str, Any],
        phash: Optional[str] = None,
    ) -> None:
        """Persist serialized prediction payload and perceptual hash index in Redis."""
        client = self._get_live_client()
        if client is None:
            return

        try:
            key = self.prediction_key(model_version, sha256_hash)
            client.set(key, json.dumps(payload), ex=self.ttl_seconds)
            if phash:
                idx_key = self.phash_index_key(model_version)
                client.hset(idx_key, phash, sha256_hash)
                client.expire(idx_key, self.ttl_seconds)
        except Exception as exc:
            app_logger.warning(f"RedisCache write error ({exc}).")

    def flush_prediction_cache(self) -> int:
        """Delete all cached prediction and pHash index keys from Redis."""
        client = self._get_live_client()
        if client is None:
            return 0
        deleted = 0
        try:
            for pattern in ("guard:pred:*", "guard:phash_index:*"):
                keys = list(client.scan_iter(match=pattern))
                if keys:
                    deleted += int(client.delete(*keys))
        except Exception as exc:
            app_logger.warning(f"RedisCache flush error ({exc}).")
        return deleted

    def get_stats(self) -> Dict[str, Any]:
        """Return cache hit/miss counts and hit rate."""
        hits = self._local_hits
        misses = self._local_misses
        connected = False

        client = self._get_live_client()
        if client is not None:
            try:
                hits = int(client.get(self.STATS_HITS_KEY) or 0)
                misses = int(client.get(self.STATS_MISSES_KEY) or 0)
                connected = True
            except Exception:
                connected = False

        total = hits + misses
        hit_rate = round(hits / total, 4) if total > 0 else 0.0
        return {
            "redis_connected": connected,
            "cache_hits": hits,
            "cache_misses": misses,
            "total_lookups": total,
            "cache_hit_rate": hit_rate,
        }


_cache_singleton: Optional[RedisCache] = None


def get_redis_cache() -> RedisCache:
    """Return a cached RedisCache singleton."""
    global _cache_singleton
    if _cache_singleton is None:
        _cache_singleton = RedisCache()
    return _cache_singleton
