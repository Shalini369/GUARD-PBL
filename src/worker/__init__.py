# ==============================================================================
# File: src/worker/__init__.py
# Description: Celery asynchronous background worker package for GUARD.
# ==============================================================================

from .celery_app import celery_app, get_worker_resources

__all__ = ["celery_app", "get_worker_resources"]
