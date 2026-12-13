# ==============================================================================
# File: src/worker/celery_app.py
# Description: Celery application configuration and per-process ONNX/FaceAligner
#              model lifecycle management via @worker_process_init.connect.
# ==============================================================================

import os
from typing import Any, Dict

from celery import Celery
from celery.signals import worker_process_init

from src.db.cache import get_redis_cache
from src.db.database import init_db
from src.db.storage import get_storage_client
from src.inference_onnx import DEFAULT_ONNX_PATH, load_onnx_session
from src.preprocessing.face_aligner import FaceAligner
from src.utils.logger import app_logger

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0").strip()
BROKER_URL = os.getenv("CELERY_BROKER_URL", REDIS_URL).strip()
RESULT_BACKEND = os.getenv("CELERY_RESULT_BACKEND", REDIS_URL).strip()

celery_app = Celery(
    "guard_worker",
    broker=BROKER_URL,
    backend=RESULT_BACKEND,
    include=["src.worker.tasks"],
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    task_acks_late=True,
    worker_prefetch_multiplier=1,
    broker_connection_retry_on_startup=True,
    task_always_eager=os.getenv("CELERY_TASK_ALWAYS_EAGER", "false").lower() == "true",
)

# Per-worker-process singleton cache populated by worker_process_init
_worker_resources: Dict[str, Any] = {
    "initialized": False,
    "session": None,
    "input_name": None,
    "output_names": [],
    "active_provider": None,
    "aligner": None,
    "storage": None,
    "cache": None,
}


def initialize_worker_resources() -> Dict[str, Any]:
    """
    Load FaceAligner, StorageClient, RedisCache, DB schema, and ONNX Runtime
    InferenceSession once per worker process.
    """
    init_db()
    storage = get_storage_client()
    cache = get_redis_cache()
    aligner = FaceAligner()
    session, input_name, output_names, active_provider = load_onnx_session(DEFAULT_ONNX_PATH)

    _worker_resources.update(
        {
            "initialized": True,
            "session": session,
            "input_name": input_name,
            "output_names": output_names,
            "active_provider": active_provider,
            "aligner": aligner,
            "storage": storage,
            "cache": cache,
        }
    )
    app_logger.info(
        f"Celery worker resources initialized (onnx_loaded={session is not None}, "
        f"provider={active_provider}, storage={storage.backend_name})."
    )
    return _worker_resources


@worker_process_init.connect
def on_worker_process_init(**kwargs: Any) -> None:
    """Celery signal hook to preload models once when a worker process starts."""
    initialize_worker_resources()


def get_worker_resources() -> Dict[str, Any]:
    """
    Return cached worker resources, initializing lazily if invoked in-process
    (e.g., solo pool, eager testing, or direct function calls).
    """
    if not _worker_resources.get("initialized"):
        return initialize_worker_resources()
    return _worker_resources
