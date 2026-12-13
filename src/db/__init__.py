# ==============================================================================
# File: src/db/__init__.py
# Description: Database ORM models, session management, and artifact storage exports.
# ==============================================================================

from .cache import RedisCache, compute_phash, get_redis_cache, phash_hamming_distance
from .database import (
    SessionLocal,
    check_db_health,
    create_db_engine,
    engine,
    get_database_url,
    get_db,
    init_db,
    session_scope,
)
from .models import Base, DatasetImage, EvaluationJob, EvaluationMetric, ModelRegistry, PredictionLog
from .storage import (
    StorageClient,
    build_artifact_fft_key,
    build_artifact_heatmap_key,
    build_dataset_aligned_key,
    build_dataset_raw_key,
    build_upload_input_key,
    get_storage_client,
)

__all__ = [
    "Base",
    "DatasetImage",
    "EvaluationJob",
    "EvaluationMetric",
    "ModelRegistry",
    "PredictionLog",
    "RedisCache",
    "SessionLocal",
    "StorageClient",
    "build_artifact_fft_key",
    "build_artifact_heatmap_key",
    "build_dataset_aligned_key",
    "build_dataset_raw_key",
    "build_upload_input_key",
    "check_db_health",
    "compute_phash",
    "create_db_engine",
    "engine",
    "get_database_url",
    "get_db",
    "get_redis_cache",
    "get_storage_client",
    "init_db",
    "phash_hamming_distance",
    "session_scope",
]
