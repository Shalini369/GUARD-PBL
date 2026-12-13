# ==============================================================================
# File: api/schemas.py
# Description: Pydantic request and response schemas for the GUARD FastAPI service.
# ==============================================================================

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class StreamBreakdown(BaseModel):
    spatial_logit: float
    spatial_prob: float
    spatial_confidence: float
    frequency_logit: float
    frequency_prob: float
    frequency_confidence: float


class PredictionResponse(BaseModel):
    id: Optional[int] = None
    image_hash: str
    phash: Optional[str] = None
    prediction: str
    is_fake: bool
    confidence: float
    fake_probability: float
    raw_logit: float
    threshold: float
    alpha_weight: float
    alpha_gate_std: float = 0.0
    spatial_dominant_ratio: float = 0.5
    spatial_gating_ratio: float
    frequency_gating_ratio: float
    inference_ms: float
    batch_inference_ms: Optional[float] = None
    batch_size_used: int = 1
    temperature: float = 1.0
    model_version: str
    cached: bool = False
    cache_hit: bool = False
    is_near_duplicate: bool = False
    image_url: str
    aligned_image_url: Optional[str] = None
    fft_plot_url: str
    heatmap_url: str
    fft_plot_key: Optional[str] = None
    heatmap_key: Optional[str] = None
    face_detected: bool = False
    face_bbox: Optional[List[int]] = None
    batch_job_id: Optional[int] = None
    stream_breakdown: StreamBreakdown
    created_at: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_path: str
    model_version: str
    active_provider: Optional[str] = None
    available_providers: List[str] = Field(default_factory=list)
    db_connected: bool
    db_backend: str
    storage_backend: str
    redis_connected: bool = False
    temperature: float = 1.0
    optimal_threshold: float = 0.50
    batcher_active: bool = False
    max_batch_wait_ms: float = 15.0
    max_batch_size: int = 16


class HistoryItem(BaseModel):
    id: int
    image_hash: str
    phash: Optional[str] = None
    image_url: str
    predicted_label: str
    confidence_score: float
    spatial_confidence: Optional[float] = None
    spectral_confidence: Optional[float] = None
    alpha_gate_mean: float
    alpha_gate_std: Optional[float] = None
    spatial_dominant_ratio: Optional[float] = None
    inference_time_ms: float
    batch_inference_ms: Optional[float] = None
    batch_size_used: int = 1
    model_version: str
    fake_probability: Optional[float] = None
    fft_plot_url: Optional[str] = None
    heatmap_url: Optional[str] = None
    aligned_image_url: Optional[str] = None
    original_filename: Optional[str] = None
    face_detected: Optional[bool] = None
    is_near_duplicate: bool = False
    cache_hit: bool = False
    batch_job_id: Optional[int] = None
    created_at: Optional[str] = None


class HistoryResponse(BaseModel):
    total: int
    limit: int
    offset: int
    items: List[HistoryItem]


class EvaluateJobRequest(BaseModel):
    mode: Literal["in_distribution", "cross_dataset", "degradation_sweep"] = "degradation_sweep"
    dataset_split: str = "data/train"
    benchmarks_dir: str = "data/benchmarks"
    jpeg_qualities: List[int] = Field(default_factory=lambda: [90, 70, 50, 30])
    blur_limits: List[int] = Field(default_factory=lambda: [3, 5, 7])
    downscale_scales: List[float] = Field(default_factory=lambda: [0.75, 0.5])
    batch_size: int = Field(default=8, ge=1, le=64)


class IngestJobRequest(BaseModel):
    source_dir: str = "data/train"
    split: str = "train"
    source_model: Optional[str] = None
    source_dataset: str = "custom"


class JobAcceptedResponse(BaseModel):
    job_id: int
    task_id: str
    job_type: str
    status: str
    message: str


class JobStatusResponse(BaseModel):
    job_id: int
    task_id: str
    job_type: str
    status: str
    progress_percent: float
    input_params: Optional[Dict[str, Any]] = None
    result_summary: Optional[Dict[str, Any]] = None
    error_message: Optional[str] = None
    created_at: Optional[str] = None
    completed_at: Optional[str] = None
    predictions: List[PredictionResponse] = Field(default_factory=list)


class DatasetGroupCount(BaseModel):
    source_dataset: str
    split: str
    label: str
    count: int


class EvaluationMetricItem(BaseModel):
    id: int
    job_id: int
    dataset_name: str
    degradation_type: str
    degradation_level: str
    auc_roc: float
    eer: float
    f1_score: float
    accuracy: float
    sample_count: int
    created_at: Optional[str] = None


class StatsResponse(BaseModel):
    total_dataset_images: int
    dataset_distribution: List[DatasetGroupCount]
    total_predictions: int
    near_duplicate_hits: int
    avg_alpha_real: Optional[float] = None
    avg_alpha_ai: Optional[float] = None
    cache_stats: Dict[str, Any]
    evaluation_metrics: List[EvaluationMetricItem]


class FusionAnalyticsResponse(BaseModel):
    window: str
    model_version_filter: Optional[str] = None
    grouped_summary: List[Dict[str, Any]]
    time_series: List[Dict[str, Any]]
    alpha_distribution: Dict[str, Any]
    alpha_histogram: Dict[str, Any]
    dominance: Dict[str, Any]
    drift_alerts: List[Dict[str, Any]]
    batching_efficiency: Dict[str, Any]
