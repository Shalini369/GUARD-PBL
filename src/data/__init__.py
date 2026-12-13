# ==============================================================================
# File: src/data/__init__.py
# Description: Data management and augmentation package initialization for GUARD.
# Exposes dataset loaders, manifest caching, WebDataset streaming, and
# augmentation pipelines.
# ==============================================================================

from src.data.augmentations import (
    AugmentationPipeline,
    get_degradation_sweep_pipeline,
    get_training_augmentations,
    get_validation_augmentations,
)
from src.data.dataset import (
    DatabaseManifestLoader,
    GUARDDataset,
    GuardDataset,
    GuardWebDataset,
    ManifestRecord,
    create_dataloader,
    worker_init_storage,
)

__all__ = [
    "AugmentationPipeline",
    "DatabaseManifestLoader",
    "GUARDDataset",
    "GuardDataset",
    "GuardWebDataset",
    "ManifestRecord",
    "create_dataloader",
    "get_degradation_sweep_pipeline",
    "get_training_augmentations",
    "get_validation_augmentations",
    "worker_init_storage",
]
