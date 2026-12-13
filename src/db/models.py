# ==============================================================================
# File: src/db/models.py
# Description: Normalized PostgreSQL/SQLite SQLAlchemy ORM models for GUARD:
#   - DatasetImage: Dataset provenance, raw/aligned S3 keys, SHA-256 & pHash
#   - EvaluationJob: Async Celery task tracking
#   - EvaluationMetric: Structured benchmark/degradation sweep metrics
#   - PredictionLog: Inference predictions, confidence, gating & artifact keys
# ==============================================================================

import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    String,
    Text,
)
from sqlalchemy.orm import declarative_base, relationship

Base = declarative_base()


def _utcnow() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


class DatasetImage(Base):
    """
    Catalogs dataset images with full provenance, pre-aligned crop storage keys,
    SHA-256 content hashes, and perceptual hashes (pHash).
    """

    __tablename__ = "dataset_images"

    id: int = Column(Integer, primary_key=True, autoincrement=True, index=True)
    sha256_hash: str = Column(String(64), nullable=False, unique=True, index=True)
    phash: Optional[str] = Column(String(32), nullable=True, index=True)
    raw_storage_key: str = Column(String(1024), nullable=False)
    aligned_storage_key: Optional[str] = Column(String(1024), nullable=True)
    label: str = Column(String(32), nullable=False, default="real", index=True)  # 'real' | 'ai'
    generator_family: str = Column(
        String(64), nullable=False, default="camera", index=True
    )  # 'camera' | 'gan' | 'diffusion' | 'deepfake'
    source_dataset: str = Column(
        String(128), nullable=False, default="custom", index=True
    )  # 'FF++' | 'Celeb-DF' | 'DFDC' | 'custom'
    split: str = Column(
        String(64), nullable=False, default="train", index=True
    )  # 'train' | 'val' | 'test' | 'benchmark'
    filename: Optional[str] = Column(String(512), nullable=True)
    width: Optional[int] = Column(Integer, nullable=True)
    height: Optional[int] = Column(Integer, nullable=True)
    face_detected: bool = Column(Boolean, nullable=False, default=False)
    created_at: datetime = Column(DateTime(timezone=True), nullable=False, default=_utcnow, index=True)

    __table_args__ = (
        Index("ix_dataset_images_prov", "source_dataset", "split", "label"),
    )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize DatasetImage row into a JSON-friendly dictionary."""
        return {
            "id": self.id,
            "sha256_hash": self.sha256_hash,
            "phash": self.phash,
            "raw_storage_key": self.raw_storage_key,
            "aligned_storage_key": self.aligned_storage_key,
            "label": self.label,
            "generator_family": self.generator_family,
            "source_dataset": self.source_dataset,
            "split": self.split,
            "filename": self.filename,
            "width": self.width,
            "height": self.height,
            "face_detected": self.face_detected,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class EvaluationJob(Base):
    """
    Tracks asynchronous Celery background jobs (batch prediction, robustness
    degradation sweeps, cross-dataset evaluation, and dataset ingestion).
    """

    __tablename__ = "evaluation_jobs"

    id: int = Column(Integer, primary_key=True, autoincrement=True, index=True)
    task_id: str = Column(
        String(64),
        nullable=False,
        unique=True,
        index=True,
        default=lambda: str(uuid.uuid4()),
    )
    job_type: str = Column(String(64), nullable=False, index=True)
    status: str = Column(String(32), nullable=False, default="PENDING", index=True)
    progress_percent: float = Column(Float, nullable=False, default=0.0)
    input_params: Optional[Dict[str, Any]] = Column(JSON, nullable=True)
    result_summary: Optional[Dict[str, Any]] = Column(JSON, nullable=True)
    error_message: Optional[str] = Column(Text, nullable=True)
    created_at: datetime = Column(DateTime(timezone=True), nullable=False, default=_utcnow, index=True)
    completed_at: Optional[datetime] = Column(DateTime(timezone=True), nullable=True)

    predictions = relationship("PredictionLog", back_populates="batch_job")
    metrics = relationship("EvaluationMetric", back_populates="job", cascade="all, delete-orphan")

    def to_dict(self) -> Dict[str, Any]:
        """Serialize EvaluationJob row into a JSON-friendly dictionary."""
        return {
            "id": self.id,
            "task_id": self.task_id,
            "job_type": self.job_type,
            "status": self.status,
            "progress_percent": self.progress_percent,
            "input_params": self.input_params,
            "result_summary": self.result_summary,
            "error_message": self.error_message,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
        }


class EvaluationMetric(Base):
    """
    Structured relational metrics produced by evaluation and degradation sweep jobs.
    Replaces flat JSON files for dashboard queries and historical comparisons.
    """

    __tablename__ = "evaluation_metrics"

    id: int = Column(Integer, primary_key=True, autoincrement=True, index=True)
    job_id: int = Column(
        Integer,
        ForeignKey("evaluation_jobs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    dataset_name: str = Column(String(128), nullable=False, index=True)
    degradation_type: str = Column(String(64), nullable=False, default="none", index=True)
    degradation_level: str = Column(String(64), nullable=False, default="baseline")
    auc_roc: float = Column(Float, nullable=False, default=0.0)
    eer: float = Column(Float, nullable=False, default=0.0)
    f1_score: float = Column(Float, nullable=False, default=0.0)
    accuracy: float = Column(Float, nullable=False, default=0.0)
    sample_count: int = Column(Integer, nullable=False, default=0)
    created_at: datetime = Column(DateTime(timezone=True), nullable=False, default=_utcnow, index=True)

    job = relationship("EvaluationJob", back_populates="metrics")

    def to_dict(self) -> Dict[str, Any]:
        """Serialize EvaluationMetric row into a JSON-friendly dictionary."""
        return {
            "id": self.id,
            "job_id": self.job_id,
            "dataset_name": self.dataset_name,
            "degradation_type": self.degradation_type,
            "degradation_level": self.degradation_level,
            "auc_roc": self.auc_roc,
            "eer": self.eer,
            "f1_score": self.f1_score,
            "accuracy": self.accuracy,
            "sample_count": self.sample_count,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class PredictionLog(Base):
    """
    Stores forensic inference verdicts, stream confidences, gating telemetry,
    storage keys, and latency metrics keyed by SHA-256 and perceptual hash.
    """

    __tablename__ = "prediction_logs"

    id: int = Column(Integer, primary_key=True, autoincrement=True, index=True)
    image_hash: str = Column(String(64), nullable=False, index=True)
    phash: Optional[str] = Column(String(32), nullable=True, index=True)
    image_url: str = Column(String(1024), nullable=False)
    predicted_label: str = Column(String(64), nullable=False, index=True)
    confidence_score: float = Column(Float, nullable=False)
    spatial_confidence: Optional[float] = Column(Float, nullable=True)
    spectral_confidence: Optional[float] = Column(Float, nullable=True)
    alpha_gate_mean: float = Column(Float, nullable=False)
    alpha_gate_std: Optional[float] = Column(Float, nullable=True)
    spatial_dominant_ratio: Optional[float] = Column(Float, nullable=True)
    inference_time_ms: float = Column(Float, nullable=False)
    batch_inference_ms: Optional[float] = Column(Float, nullable=True)
    batch_size_used: int = Column(Integer, nullable=False, default=1)
    model_version: str = Column(String(128), nullable=False, default="guard-onnx-v1")
    created_at: datetime = Column(DateTime(timezone=True), nullable=False, default=_utcnow, index=True)

    # Storage keys for presigned URL generation
    input_storage_key: Optional[str] = Column(String(1024), nullable=True)
    aligned_storage_key: Optional[str] = Column(String(1024), nullable=True)
    fft_plot_key: Optional[str] = Column(String(1024), nullable=True)
    heatmap_key: Optional[str] = Column(String(1024), nullable=True)

    # Extended telemetry and deduplication flags
    fake_probability: Optional[float] = Column(Float, nullable=True)
    raw_logit: Optional[float] = Column(Float, nullable=True)
    decision_threshold: Optional[float] = Column(Float, nullable=True, default=0.50)
    spatial_logit: Optional[float] = Column(Float, nullable=True)
    spatial_prob: Optional[float] = Column(Float, nullable=True)
    frequency_logit: Optional[float] = Column(Float, nullable=True)
    frequency_prob: Optional[float] = Column(Float, nullable=True)
    face_detected: Optional[bool] = Column(Boolean, nullable=True, default=False)
    face_bbox: Optional[Any] = Column(JSON, nullable=True)
    aligned_image_url: Optional[str] = Column(String(1024), nullable=True)
    fft_plot_url: Optional[str] = Column(String(1024), nullable=True)
    heatmap_url: Optional[str] = Column(String(1024), nullable=True)
    original_filename: Optional[str] = Column(String(512), nullable=True)
    is_near_duplicate: bool = Column(Boolean, nullable=False, default=False)
    cache_hit: bool = Column(Boolean, nullable=False, default=False)
    batch_job_id: Optional[int] = Column(
        Integer,
        ForeignKey("evaluation_jobs.id"),
        nullable=True,
        index=True,
    )

    batch_job = relationship("EvaluationJob", back_populates="predictions")

    __table_args__ = (
        Index("ix_prediction_logs_hash_version", "image_hash", "model_version"),
    )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize PredictionLog row into a JSON-friendly dictionary."""
        return {
            "id": self.id,
            "image_hash": self.image_hash,
            "phash": self.phash,
            "image_url": self.image_url,
            "predicted_label": self.predicted_label,
            "confidence_score": self.confidence_score,
            "spatial_confidence": self.spatial_confidence,
            "spectral_confidence": self.spectral_confidence,
            "alpha_gate_mean": self.alpha_gate_mean,
            "alpha_gate_std": self.alpha_gate_std,
            "spatial_dominant_ratio": self.spatial_dominant_ratio,
            "inference_time_ms": self.inference_time_ms,
            "batch_inference_ms": self.batch_inference_ms,
            "batch_size_used": self.batch_size_used,
            "model_version": self.model_version,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "input_storage_key": self.input_storage_key,
            "aligned_storage_key": self.aligned_storage_key,
            "fft_plot_key": self.fft_plot_key,
            "heatmap_key": self.heatmap_key,
            "fake_probability": self.fake_probability,
            "raw_logit": self.raw_logit,
            "decision_threshold": self.decision_threshold,
            "spatial_logit": self.spatial_logit,
            "spatial_prob": self.spatial_prob,
            "frequency_logit": self.frequency_logit,
            "frequency_prob": self.frequency_prob,
            "face_detected": self.face_detected,
            "face_bbox": self.face_bbox,
            "aligned_image_url": self.aligned_image_url,
            "fft_plot_url": self.fft_plot_url,
            "heatmap_url": self.heatmap_url,
            "original_filename": self.original_filename,
            "is_near_duplicate": self.is_near_duplicate,
            "cache_hit": self.cache_hit,
            "batch_job_id": self.batch_job_id,
        }


class ModelRegistry(Base):
    """
    Stores post-training calibration parameters (scalar temperature scaling T
    and optimal EER decision threshold) per model_version.
    """

    __tablename__ = "model_registry"

    id: int = Column(Integer, primary_key=True, autoincrement=True, index=True)
    model_version: str = Column(String(128), nullable=False, unique=True, index=True)
    temperature: float = Column(Float, nullable=False, default=1.0)
    optimal_threshold: float = Column(Float, nullable=False, default=0.50)
    ece_before: Optional[float] = Column(Float, nullable=True)
    ece_after: Optional[float] = Column(Float, nullable=True)
    val_eer: Optional[float] = Column(Float, nullable=True)
    val_auc_roc: Optional[float] = Column(Float, nullable=True)
    sample_count: Optional[int] = Column(Integer, nullable=True)
    is_active: bool = Column(Boolean, nullable=False, default=True, index=True)
    created_at: datetime = Column(DateTime(timezone=True), nullable=False, default=_utcnow)
    updated_at: datetime = Column(DateTime(timezone=True), nullable=False, default=_utcnow)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "model_version": self.model_version,
            "temperature": self.temperature,
            "optimal_threshold": self.optimal_threshold,
            "ece_before": self.ece_before,
            "ece_after": self.ece_after,
            "val_eer": self.val_eer,
            "val_auc_roc": self.val_auc_roc,
            "sample_count": self.sample_count,
            "is_active": self.is_active,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }
