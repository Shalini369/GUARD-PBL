# ==============================================================================
# File: api/main.py
# Description: FastAPI inference service with AsyncMicroBatcher, Redis caching,
#              ModelRegistry temperature calibration, presigned S3/MinIO storage,
#              Celery orchestration, and Fusion/Latency analytics.
# ==============================================================================

import asyncio
import hashlib
import io
import mimetypes
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import onnxruntime as ort
from fastapi import Depends, FastAPI, File, HTTPException, Query, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image
from sqlalchemy import func
from sqlalchemy.orm import Session

from api.analytics import compute_fusion_analytics
from api.batcher import (
    DEFAULT_MAX_BATCH_SIZE,
    DEFAULT_MAX_BATCH_WAIT_MS,
    AsyncMicroBatcher,
)
from api.schemas import (
    DatasetGroupCount,
    EvaluateJobRequest,
    EvaluationMetricItem,
    FusionAnalyticsResponse,
    HealthResponse,
    HistoryItem,
    HistoryResponse,
    IngestJobRequest,
    JobAcceptedResponse,
    JobStatusResponse,
    PredictionResponse,
    StatsResponse,
    StreamBreakdown,
)
from configs.config import default_config
from src.db.cache import RedisCache, compute_phash, get_redis_cache
from src.db.database import SessionLocal, check_db_health, get_db, init_db
from src.db.models import DatasetImage, EvaluationJob, EvaluationMetric, PredictionLog
from src.db.storage import DEFAULT_LOCAL_UPLOAD_DIR, StorageClient, get_storage_client
from src.inference_onnx import (
    DEFAULT_MODEL_VERSION,
    DEFAULT_ONNX_PATH,
    build_cache_payload_from_log,
    load_model_calibration,
    load_onnx_session,
    persist_inference_result,
    prepare_aligned_tensor,
    sigmoid_scalar,
)
from src.preprocessing.face_aligner import FaceAligner
from src.utils.logger import app_logger
from src.worker.tasks import (
    ingest_dataset_task,
    run_batch_inference_task,
    run_degradation_sweep_task,
)

MODEL_VERSION = DEFAULT_MODEL_VERSION

# Shared runtime state populated during FastAPI lifespan startup
runtime_state: Dict[str, Any] = {
    "session": None,
    "input_name": None,
    "output_names": [],
    "active_provider": None,
    "model_path": str(DEFAULT_ONNX_PATH),
    "aligner": None,
    "storage": None,
    "cache": None,
    "batcher": None,
    "temperature": 1.0,
    "optimal_threshold": float(default_config.head.decision_threshold),
}


def _resolve_url_from_key(
    storage: StorageClient,
    key: Optional[str],
    fallback_url: Optional[str] = None,
) -> str:
    """Resolve a fresh presigned S3 URL or local /static/ URL from a storage key."""
    if key:
        return storage.generate_presigned_url(key)
    return fallback_url or ""


def _payload_to_prediction_response(
    payload: Dict[str, Any],
    storage: StorageClient,
    threshold: float,
    cache_hit: bool,
    is_near_duplicate: bool,
    queried_hash: Optional[str] = None,
    queried_phash: Optional[str] = None,
    temperature: float = 1.0,
) -> PredictionResponse:
    """Build PredictionResponse from a cached Redis JSON payload."""
    safe_temp = max(float(temperature), 1e-4)
    raw_logit = float(payload.get("raw_logit") or 0.0)
    if payload.get("raw_logit") is not None:
        fake_prob = sigmoid_scalar(raw_logit / safe_temp)
    else:
        fake_prob = float(
            payload.get("fake_probability")
            if payload.get("fake_probability") is not None
            else payload.get("confidence_score", 0.5)
        )
    is_fake = fake_prob >= threshold
    predicted_label = default_config.head.labels[1] if is_fake else default_config.head.labels[0]
    confidence = fake_prob if is_fake else (1.0 - fake_prob)

    sp_logit = float(payload.get("spatial_logit") or 0.0)
    sp_prob = (
        sigmoid_scalar(sp_logit / safe_temp)
        if payload.get("spatial_logit") is not None
        else (float(payload.get("spatial_prob")) if payload.get("spatial_prob") is not None else fake_prob)
    )
    sp_conf = sp_prob if sp_prob >= 0.5 else (1.0 - sp_prob)

    fr_logit = float(payload.get("frequency_logit") or 0.0)
    fr_prob = (
        sigmoid_scalar(fr_logit / safe_temp)
        if payload.get("frequency_logit") is not None
        else (float(payload.get("frequency_prob")) if payload.get("frequency_prob") is not None else fake_prob)
    )
    fr_conf = fr_prob if fr_prob >= 0.5 else (1.0 - fr_prob)

    alpha_weight = float(payload.get("alpha_gate_mean", 0.5))
    alpha_std = float(payload.get("alpha_gate_std") or 0.0)
    sp_dom_ratio = float(
        payload.get("spatial_dominant_ratio")
        if payload.get("spatial_dominant_ratio") is not None
        else (1.0 if alpha_weight > 0.5 else 0.0)
    )

    input_key = payload.get("input_storage_key")
    aligned_key = payload.get("aligned_storage_key")
    fft_key = payload.get("fft_plot_key")
    heatmap_key = payload.get("heatmap_key")

    return PredictionResponse(
        id=payload.get("id"),
        image_hash=queried_hash or payload.get("sha256_hash", ""),
        phash=queried_phash or payload.get("phash"),
        prediction=predicted_label,
        is_fake=is_fake,
        confidence=confidence,
        fake_probability=fake_prob,
        raw_logit=float(payload.get("raw_logit") or 0.0),
        threshold=threshold,
        alpha_weight=alpha_weight,
        alpha_gate_std=alpha_std,
        spatial_dominant_ratio=sp_dom_ratio,
        spatial_gating_ratio=alpha_weight,
        frequency_gating_ratio=1.0 - alpha_weight,
        inference_ms=float(payload.get("inference_time_ms", 0.0)),
        batch_inference_ms=payload.get("batch_inference_ms"),
        batch_size_used=int(payload.get("batch_size_used") or 1),
        temperature=temperature,
        model_version=payload.get("model_version", MODEL_VERSION),
        cached=cache_hit,
        cache_hit=cache_hit,
        is_near_duplicate=is_near_duplicate,
        image_url=_resolve_url_from_key(storage, input_key),
        aligned_image_url=_resolve_url_from_key(storage, aligned_key) if aligned_key else None,
        fft_plot_url=_resolve_url_from_key(storage, fft_key),
        heatmap_url=_resolve_url_from_key(storage, heatmap_key),
        fft_plot_key=fft_key,
        heatmap_key=heatmap_key,
        face_detected=bool(payload.get("face_detected", False)),
        face_bbox=payload.get("face_bbox"),
        batch_job_id=payload.get("batch_job_id"),
        stream_breakdown=StreamBreakdown(
            spatial_logit=sp_logit,
            spatial_prob=sp_prob,
            spatial_confidence=sp_conf,
            frequency_logit=fr_logit,
            frequency_prob=fr_prob,
            frequency_confidence=fr_conf,
        ),
        created_at=payload.get("created_at"),
    )


def _log_to_prediction_response(
    row: PredictionLog,
    storage: StorageClient,
    threshold: float,
    cached: bool,
    is_near_duplicate: Optional[bool] = None,
    temperature: float = 1.0,
) -> PredictionResponse:
    """Build a structured PredictionResponse from a stored PredictionLog row."""
    safe_temp = max(float(temperature), 1e-4)
    if row.raw_logit is not None:
        fake_prob = sigmoid_scalar(float(row.raw_logit) / safe_temp)
    else:
        fake_prob = float(row.fake_probability) if row.fake_probability is not None else float(row.confidence_score)
    is_fake = fake_prob >= threshold
    predicted_label = default_config.head.labels[1] if is_fake else default_config.head.labels[0]
    confidence = fake_prob if is_fake else (1.0 - fake_prob)

    sp_logit = float(row.spatial_logit or 0.0)
    sp_prob = (
        sigmoid_scalar(sp_logit / safe_temp)
        if row.spatial_logit is not None
        else (float(row.spatial_prob) if row.spatial_prob is not None else fake_prob)
    )
    sp_conf = sp_prob if sp_prob >= 0.5 else (1.0 - sp_prob)

    fr_logit = float(row.frequency_logit or 0.0)
    fr_prob = (
        sigmoid_scalar(fr_logit / safe_temp)
        if row.frequency_logit is not None
        else (float(row.frequency_prob) if row.frequency_prob is not None else fake_prob)
    )
    fr_conf = fr_prob if fr_prob >= 0.5 else (1.0 - fr_prob)

    alpha_weight = float(row.alpha_gate_mean)
    alpha_std = float(row.alpha_gate_std or 0.0)
    sp_dom_ratio = float(
        row.spatial_dominant_ratio
        if row.spatial_dominant_ratio is not None
        else (1.0 if alpha_weight > 0.5 else 0.0)
    )

    return PredictionResponse(
        id=row.id,
        image_hash=row.image_hash,
        phash=row.phash,
        prediction=predicted_label,
        is_fake=is_fake,
        confidence=confidence,
        fake_probability=fake_prob,
        raw_logit=float(row.raw_logit or 0.0),
        threshold=threshold,
        alpha_weight=alpha_weight,
        alpha_gate_std=alpha_std,
        spatial_dominant_ratio=sp_dom_ratio,
        spatial_gating_ratio=alpha_weight,
        frequency_gating_ratio=1.0 - alpha_weight,
        inference_ms=float(row.inference_time_ms),
        batch_inference_ms=row.batch_inference_ms,
        batch_size_used=int(row.batch_size_used or 1),
        temperature=temperature,
        model_version=row.model_version,
        cached=cached,
        cache_hit=cached,
        is_near_duplicate=bool(row.is_near_duplicate) if is_near_duplicate is None else is_near_duplicate,
        image_url=_resolve_url_from_key(storage, row.input_storage_key, row.image_url),
        aligned_image_url=_resolve_url_from_key(storage, row.aligned_storage_key, row.aligned_image_url),
        fft_plot_url=_resolve_url_from_key(storage, row.fft_plot_key, row.fft_plot_url),
        heatmap_url=_resolve_url_from_key(storage, row.heatmap_key, row.heatmap_url),
        fft_plot_key=row.fft_plot_key,
        heatmap_key=row.heatmap_key,
        face_detected=bool(row.face_detected),
        face_bbox=row.face_bbox,
        batch_job_id=row.batch_job_id,
        stream_breakdown=StreamBreakdown(
            spatial_logit=sp_logit,
            spatial_prob=sp_prob,
            spatial_confidence=sp_conf,
            frequency_logit=fr_logit,
            frequency_prob=fr_prob,
            frequency_confidence=fr_conf,
        ),
        created_at=row.created_at.isoformat() if row.created_at else None,
    )


def _dispatch_celery_task(task_fn: Any, task_uuid: str, args: List[Any], db: Session, job: EvaluationJob) -> None:
    """
    Dispatch a Celery task with explicit UUID, marking the DB job FAILED if the
    broker is unreachable.
    """
    try:
        task_fn.apply_async(args=args, task_id=task_uuid)
    except Exception as exc:
        job.status = "FAILED"
        job.error_message = f"Failed to enqueue Celery task: {exc}"
        db.commit()
        raise HTTPException(
            status_code=503,
            detail=f"Celery/Redis task queue unavailable: {exc}",
        ) from exc


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    FastAPI lifespan handler: initializes DB schema, ModelRegistry calibration,
    storage client, RedisCache, FaceAligner, ONNX Runtime session, and AsyncMicroBatcher.
    """
    init_db()
    storage = get_storage_client()
    cache = get_redis_cache()
    aligner = FaceAligner()

    db = SessionLocal()
    try:
        temperature, optimal_threshold = load_model_calibration(db, MODEL_VERSION)
    finally:
        db.close()

    onnx_path = Path(os.getenv("ONNX_MODEL_PATH", str(DEFAULT_ONNX_PATH)))
    session, input_name, output_names, active_provider = load_onnx_session(onnx_path)

    batcher: Optional[AsyncMicroBatcher] = None
    if session is not None and input_name is not None:
        batcher = AsyncMicroBatcher(
            session=session,
            input_name=input_name,
            output_names=output_names,
            max_batch_wait_ms=DEFAULT_MAX_BATCH_WAIT_MS,
            max_batch_size=DEFAULT_MAX_BATCH_SIZE,
        )
        await batcher.start()

    runtime_state.update(
        {
            "model_path": str(onnx_path),
            "aligner": aligner,
            "storage": storage,
            "cache": cache,
            "session": session,
            "input_name": input_name,
            "output_names": output_names,
            "active_provider": active_provider,
            "batcher": batcher,
            "temperature": temperature,
            "optimal_threshold": optimal_threshold,
        }
    )

    yield

    if batcher is not None:
        await batcher.stop()
    runtime_state["batcher"] = None
    runtime_state["session"] = None
    app_logger.info("GUARD FastAPI inference service shut down cleanly.")


app = FastAPI(
    title="GUARD Forensic Inference API",
    description="Decoupled ONNX Runtime micro-batched inference, Redis cache, fusion analytics, and Celery orchestration API.",
    version="1.3.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount local filesystem fallback storage under /static for direct UI rendering without S3/MinIO
_static_storage_dir = Path(os.getenv("LOCAL_STORAGE_DIR", str(DEFAULT_LOCAL_UPLOAD_DIR)))
_static_storage_dir.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(_static_storage_dir)), name="static")


@app.get("/api/v1/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    """Return ONNX Runtime model status, active provider, DB, storage, Redis, calibration & batcher status."""
    db_ok, db_backend = check_db_health()
    storage: Optional[StorageClient] = runtime_state.get("storage")
    cache: Optional[RedisCache] = runtime_state.get("cache")
    session: Optional[ort.InferenceSession] = runtime_state.get("session")
    batcher: Optional[AsyncMicroBatcher] = runtime_state.get("batcher")

    return HealthResponse(
        status="healthy" if (session is not None and db_ok) else "degraded",
        model_loaded=session is not None,
        model_path=runtime_state["model_path"],
        model_version=MODEL_VERSION,
        active_provider=runtime_state.get("active_provider"),
        available_providers=ort.get_available_providers(),
        db_connected=db_ok,
        db_backend=db_backend,
        storage_backend=storage.backend_name if storage else "uninitialized",
        redis_connected=cache.is_connected() if cache else False,
        temperature=float(runtime_state.get("temperature", 1.0)),
        optimal_threshold=float(runtime_state.get("optimal_threshold", 0.50)),
        batcher_active=bool(batcher and batcher.is_running),
        max_batch_wait_ms=batcher.max_batch_wait_ms if batcher else DEFAULT_MAX_BATCH_WAIT_MS,
        max_batch_size=batcher.max_batch_size if batcher else DEFAULT_MAX_BATCH_SIZE,
    )


@app.post("/api/v1/calibration/reload")
def reload_calibration(db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Reload temperature and optimal threshold from ModelRegistry without restarting."""
    temp, thresh = load_model_calibration(db, MODEL_VERSION)
    runtime_state["temperature"] = temp
    runtime_state["optimal_threshold"] = thresh
    return {
        "model_version": MODEL_VERSION,
        "temperature": temp,
        "optimal_threshold": thresh,
    }


@app.post("/api/v1/predict", response_model=PredictionResponse)
async def predict_image(
    file: UploadFile = File(...),
    force_refresh: bool = Query(False, description="Bypass Redis & DB cache and force re-inference."),
    threshold: Optional[float] = Query(
        None, ge=0.05, le=0.95, description="Fake classification threshold (defaults to ModelRegistry optimal_threshold)."
    ),
    enable_face_crop: bool = Query(True, description="Enable automated face detection & alignment."),
    db: Session = Depends(get_db),
) -> PredictionResponse:
    """
    Execute GUARD forensic inference with:
      1. Sub-5ms Redis lookup (SHA-256 + pHash near-duplicate detection)
      2. DB fallback lookup
      3. AsyncMicroBatcher batched ONNX Runtime inference on cache miss
    """
    session: Optional[ort.InferenceSession] = runtime_state.get("session")
    batcher: Optional[AsyncMicroBatcher] = runtime_state.get("batcher")
    aligner: Optional[FaceAligner] = runtime_state.get("aligner")
    storage: Optional[StorageClient] = runtime_state.get("storage")
    cache: Optional[RedisCache] = runtime_state.get("cache")

    if session is None or batcher is None or aligner is None or storage is None:
        raise HTTPException(
            status_code=503,
            detail=f"ONNX inference engine is not ready. Expected model at {runtime_state['model_path']}.",
        )

    temperature = float(runtime_state.get("temperature", 1.0))
    active_threshold = (
        float(threshold)
        if threshold is not None
        else float(runtime_state.get("optimal_threshold", default_config.head.decision_threshold))
    )

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        with Image.open(io.BytesIO(raw_bytes)) as pil_img:
            from PIL import ImageOps
            rgb_pil = ImageOps.exif_transpose(pil_img).convert("RGB")
            phash = compute_phash(rgb_pil)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc

    image_hash = hashlib.sha256(raw_bytes).hexdigest()

    if not force_refresh:
        if cache is not None:
            redis_hit = cache.get_prediction(MODEL_VERSION, image_hash, phash=phash)
            if redis_hit is not None:
                return _payload_to_prediction_response(
                    payload=redis_hit["payload"],
                    storage=storage,
                    threshold=active_threshold,
                    cache_hit=True,
                    is_near_duplicate=bool(redis_hit["is_near_duplicate"]),
                    queried_hash=image_hash,
                    queried_phash=phash,
                    temperature=temperature,
                )

        cached_row = (
            db.query(PredictionLog)
            .filter(
                PredictionLog.image_hash == image_hash,
                PredictionLog.model_version == MODEL_VERSION,
            )
            .order_by(PredictionLog.created_at.desc(), PredictionLog.id.desc())
            .first()
        )
        near_dup = False
        if cached_row is None:
            cached_row = (
                db.query(PredictionLog)
                .filter(
                    PredictionLog.phash == phash,
                    PredictionLog.model_version == MODEL_VERSION,
                )
                .order_by(PredictionLog.created_at.desc(), PredictionLog.id.desc())
                .first()
            )
            near_dup = cached_row is not None and cached_row.image_hash != image_hash

        if cached_row is not None:
            if cache is not None:
                cache.record_hit()
                cache.set_prediction(
                    MODEL_VERSION,
                    cached_row.image_hash,
                    build_cache_payload_from_log(cached_row),
                    phash=cached_row.phash,
                )
            return _log_to_prediction_response(
                cached_row,
                storage=storage,
                threshold=active_threshold,
                cached=True,
                is_near_duplicate=near_dup,
                temperature=temperature,
            )

    if cache is not None:
        cache.record_miss()

    t_req_start = time.perf_counter()
    prep = await asyncio.to_thread(
        prepare_aligned_tensor,
        raw_bytes,
        aligner,
        enable_face_crop,
    )
    inference_out = await batcher.predict(prep["tensor_chw"])
    end_to_end_ms = (time.perf_counter() - t_req_start) * 1000.0

    log_entry = await asyncio.to_thread(
        persist_inference_result,
        raw_bytes,
        image_hash,
        phash,
        prep["rgb_image"],
        prep["aligned_rgb"],
        prep["face_detected"],
        prep["face_bbox"],
        inference_out,
        file.filename,
        file.content_type,
        storage,
        db,
        active_threshold,
        temperature,
        end_to_end_ms,
        None,
        MODEL_VERSION,
        cache,
    )

    return _log_to_prediction_response(
        log_entry,
        storage=storage,
        threshold=active_threshold,
        cached=False,
        is_near_duplicate=False,
        temperature=temperature,
    )


@app.get("/api/v1/analytics/fusion", response_model=FusionAnalyticsResponse)
def get_fusion_analytics(
    window: Literal["hourly", "daily"] = Query("daily", description="Time bucket granularity."),
    model_version: Optional[str] = Query(None, description="Optional model_version filter."),
    recent_limit: int = Query(50, ge=5, le=500, description="Recent AI predictions window for drift detection."),
    db: Session = Depends(get_db),
) -> FusionAnalyticsResponse:
    """
    Return Dynamic Gated Fusion (alpha) distribution, spatial vs. frequency dominance,
    modality drift alerts, and micro-batching latency/efficiency metrics.
    """
    data = compute_fusion_analytics(
        db=db,
        window=window,
        model_version=model_version,
        recent_drift_window=recent_limit,
    )
    return FusionAnalyticsResponse(**data)


@app.post("/api/v1/jobs/batch-predict", response_model=JobAcceptedResponse, status_code=202)
async def submit_batch_predict_job(
    files: List[UploadFile] = File(...),
    threshold: float = Query(0.50, ge=0.05, le=0.95),
    enable_face_crop: bool = Query(True),
    db: Session = Depends(get_db),
) -> JobAcceptedResponse:
    """
    Stage uploaded batch images in storage, create a PENDING EvaluationJob,
    enqueue Celery run_batch_inference_task, and immediately return 202 Accepted.
    """
    storage: Optional[StorageClient] = runtime_state.get("storage")
    if storage is None:
        raise HTTPException(status_code=503, detail="Storage service not initialized.")

    if not files:
        raise HTTPException(status_code=400, detail="At least one image file is required.")

    task_uuid = str(uuid.uuid4())
    staged_items: List[Dict[str, Any]] = []

    for idx, upload in enumerate(files):
        raw_bytes = await upload.read()
        if not raw_bytes:
            continue
        safe_name = Path(upload.filename or f"image_{idx}.png").name
        storage_key = f"staging/batch/{task_uuid}/{idx:04d}_{safe_name}"
        storage.save_bytes(storage_key, raw_bytes, upload.content_type or "image/png")
        staged_items.append(
            {
                "storage_key": storage_key,
                "filename": safe_name,
                "content_type": upload.content_type or "image/png",
            }
        )

    if not staged_items:
        raise HTTPException(status_code=400, detail="All uploaded files were empty.")

    job = EvaluationJob(
        task_id=task_uuid,
        job_type="batch_predict",
        status="PENDING",
        progress_percent=0.0,
        input_params={
            "file_count": len(staged_items),
            "filenames": [item["filename"] for item in staged_items],
            "threshold": threshold,
            "enable_face_crop": enable_face_crop,
        },
    )
    db.add(job)
    db.commit()
    db.refresh(job)

    _dispatch_celery_task(
        run_batch_inference_task,
        task_uuid,
        [job.id, staged_items, threshold, enable_face_crop],
        db,
        job,
    )

    return JobAcceptedResponse(
        job_id=job.id,
        task_id=job.task_id,
        job_type=job.job_type,
        status=job.status,
        message=f"Queued batch inference job for {len(staged_items)} image(s).",
    )


@app.post("/api/v1/jobs/evaluate", response_model=JobAcceptedResponse, status_code=202)
def submit_evaluation_job(
    request: EvaluateJobRequest,
    db: Session = Depends(get_db),
) -> JobAcceptedResponse:
    """
    Create a PENDING EvaluationJob and dispatch asynchronous evaluation
    (in_distribution, cross_dataset, or degradation_sweep) via Celery.
    """
    task_uuid = str(uuid.uuid4())
    degradation_cfg = {
        "mode": request.mode,
        "benchmarks_dir": request.benchmarks_dir,
        "jpeg_qualities": request.jpeg_qualities,
        "blur_limits": request.blur_limits,
        "downscale_scales": request.downscale_scales,
        "batch_size": request.batch_size,
    }
    job_type = "cross_dataset" if request.mode == "cross_dataset" else "degradation_sweep"

    job = EvaluationJob(
        task_id=task_uuid,
        job_type=job_type,
        status="PENDING",
        progress_percent=0.0,
        input_params={
            "dataset_split": request.dataset_split,
            **degradation_cfg,
        },
    )
    db.add(job)
    db.commit()
    db.refresh(job)

    _dispatch_celery_task(
        run_degradation_sweep_task,
        task_uuid,
        [job.id, request.dataset_split, degradation_cfg],
        db,
        job,
    )

    return JobAcceptedResponse(
        job_id=job.id,
        task_id=job.task_id,
        job_type=job.job_type,
        status=job.status,
        message=f"Queued {request.mode} evaluation job.",
    )


@app.post("/api/v1/jobs/ingest", response_model=JobAcceptedResponse, status_code=202)
def submit_ingest_job(
    request: IngestJobRequest,
    db: Session = Depends(get_db),
) -> JobAcceptedResponse:
    """
    Trigger asynchronous dataset ingestion and face pre-alignment into
    DatasetImage and object storage, returning 202 Accepted.
    """
    task_uuid = str(uuid.uuid4())
    job = EvaluationJob(
        task_id=task_uuid,
        job_type="dataset_ingest",
        status="PENDING",
        progress_percent=0.0,
        input_params=request.model_dump(),
    )
    db.add(job)
    db.commit()
    db.refresh(job)

    _dispatch_celery_task(
        ingest_dataset_task,
        task_uuid,
        [job.id, request.source_dir, request.split, request.source_model, request.source_dataset],
        db,
        job,
    )

    return JobAcceptedResponse(
        job_id=job.id,
        task_id=job.task_id,
        job_type=job.job_type,
        status=job.status,
        message=f"Queued dataset ingestion job for '{request.source_dir}'.",
    )


@app.get("/api/v1/jobs/{job_id}", response_model=JobStatusResponse)
def get_job_status(
    job_id: int,
    db: Session = Depends(get_db),
) -> JobStatusResponse:
    """Return live job status, progress percentage, result summary, and grouped batch predictions."""
    storage: Optional[StorageClient] = runtime_state.get("storage") or get_storage_client()
    job = db.query(EvaluationJob).filter(EvaluationJob.id == job_id).first()
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found.")

    grouped_predictions: List[PredictionResponse] = []
    if job.job_type == "batch_predict":
        rows = (
            db.query(PredictionLog)
            .filter(PredictionLog.batch_job_id == job.id)
            .order_by(PredictionLog.id.asc())
            .all()
        )
        thresh = float((job.input_params or {}).get("threshold", 0.50))
        grouped_predictions = [
            _log_to_prediction_response(r, storage=storage, threshold=thresh, cached=False) for r in rows
        ]

    return JobStatusResponse(
        job_id=job.id,
        task_id=job.task_id,
        job_type=job.job_type,
        status=job.status,
        progress_percent=float(job.progress_percent),
        input_params=job.input_params,
        result_summary=job.result_summary,
        error_message=job.error_message,
        created_at=job.created_at.isoformat() if job.created_at else None,
        completed_at=job.completed_at.isoformat() if job.completed_at else None,
        predictions=grouped_predictions,
    )


@app.get("/api/v1/history", response_model=HistoryResponse)
def get_prediction_history(
    limit: int = Query(20, ge=1, le=100, description="Number of records per page."),
    offset: int = Query(0, ge=0, description="Pagination offset."),
    db: Session = Depends(get_db),
) -> HistoryResponse:
    """Return paginated recent prediction history from prediction_logs."""
    storage: Optional[StorageClient] = runtime_state.get("storage") or get_storage_client()
    total = int(db.query(func.count(PredictionLog.id)).scalar() or 0)
    rows = (
        db.query(PredictionLog)
        .order_by(PredictionLog.created_at.desc(), PredictionLog.id.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )
    items = [
        HistoryItem(
            id=r.id,
            image_hash=r.image_hash,
            phash=r.phash,
            image_url=_resolve_url_from_key(storage, r.input_storage_key, r.image_url),
            predicted_label=r.predicted_label,
            confidence_score=r.confidence_score,
            spatial_confidence=r.spatial_confidence,
            spectral_confidence=r.spectral_confidence,
            alpha_gate_mean=r.alpha_gate_mean,
            alpha_gate_std=r.alpha_gate_std,
            spatial_dominant_ratio=r.spatial_dominant_ratio,
            inference_time_ms=r.inference_time_ms,
            batch_inference_ms=r.batch_inference_ms,
            batch_size_used=int(r.batch_size_used or 1),
            model_version=r.model_version,
            fake_probability=r.fake_probability,
            fft_plot_url=_resolve_url_from_key(storage, r.fft_plot_key, r.fft_plot_url),
            heatmap_url=_resolve_url_from_key(storage, r.heatmap_key, r.heatmap_url),
            aligned_image_url=_resolve_url_from_key(storage, r.aligned_storage_key, r.aligned_image_url),
            original_filename=r.original_filename,
            face_detected=r.face_detected,
            is_near_duplicate=bool(r.is_near_duplicate),
            cache_hit=bool(r.cache_hit),
            batch_job_id=r.batch_job_id,
            created_at=r.created_at.isoformat() if r.created_at else None,
        )
        for r in rows
    ]
    return HistoryResponse(total=total, limit=limit, offset=offset, items=items)


@app.get("/api/v1/stats", response_model=StatsResponse)
def get_system_stats(db: Session = Depends(get_db)) -> StatsResponse:
    """
    Return dataset counts grouped by source_dataset/split/label, average alpha
    gating weights for real vs ai predictions, Redis cache hit telemetry, and
    benchmark metrics queried from EvaluationMetric.
    """
    cache: Optional[RedisCache] = runtime_state.get("cache") or get_redis_cache()

    total_dataset_images = int(db.query(func.count(DatasetImage.id)).scalar() or 0)
    grouped_rows = (
        db.query(
            DatasetImage.source_dataset,
            DatasetImage.split,
            DatasetImage.label,
            func.count(DatasetImage.id),
        )
        .group_by(DatasetImage.source_dataset, DatasetImage.split, DatasetImage.label)
        .order_by(DatasetImage.source_dataset, DatasetImage.split, DatasetImage.label)
        .all()
    )
    dataset_distribution = [
        DatasetGroupCount(
            source_dataset=str(ds),
            split=str(sp),
            label=str(lb),
            count=int(cnt),
        )
        for ds, sp, lb, cnt in grouped_rows
    ]

    total_predictions = int(db.query(func.count(PredictionLog.id)).scalar() or 0)
    near_duplicate_hits = int(
        db.query(func.count(PredictionLog.id))
        .filter(PredictionLog.is_near_duplicate.is_(True))
        .scalar()
        or 0
    )

    real_label = default_config.head.labels[0]
    ai_label = default_config.head.labels[1]
    avg_alpha_real = (
        db.query(func.avg(PredictionLog.alpha_gate_mean))
        .filter(PredictionLog.predicted_label == real_label)
        .scalar()
    )
    avg_alpha_ai = (
        db.query(func.avg(PredictionLog.alpha_gate_mean))
        .filter(PredictionLog.predicted_label == ai_label)
        .scalar()
    )

    metric_rows = (
        db.query(EvaluationMetric)
        .order_by(EvaluationMetric.created_at.desc(), EvaluationMetric.id.desc())
        .limit(50)
        .all()
    )
    evaluation_metrics = [
        EvaluationMetricItem(
            id=m.id,
            job_id=m.job_id,
            dataset_name=m.dataset_name,
            degradation_type=m.degradation_type,
            degradation_level=m.degradation_level,
            auc_roc=m.auc_roc,
            eer=m.eer,
            f1_score=m.f1_score,
            accuracy=m.accuracy,
            sample_count=m.sample_count,
            created_at=m.created_at.isoformat() if m.created_at else None,
        )
        for m in metric_rows
    ]

    return StatsResponse(
        total_dataset_images=total_dataset_images,
        dataset_distribution=dataset_distribution,
        total_predictions=total_predictions,
        near_duplicate_hits=near_duplicate_hits,
        avg_alpha_real=round(float(avg_alpha_real), 4) if avg_alpha_real is not None else None,
        avg_alpha_ai=round(float(avg_alpha_ai), 4) if avg_alpha_ai is not None else None,
        cache_stats=cache.get_stats(),
        evaluation_metrics=evaluation_metrics,
    )


@app.get("/api/v1/artifacts/{artifact_path:path}")
def get_artifact(artifact_path: str) -> Response:
    """Serve stored forensic artifacts from S3/MinIO or local fallback storage."""
    storage: Optional[StorageClient] = runtime_state.get("storage")
    if storage is None:
        raise HTTPException(status_code=503, detail="Storage service not initialized.")

    try:
        data = storage.load_bytes(artifact_path)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if data is None:
        raise HTTPException(status_code=404, detail="Artifact not found.")

    media_type, _ = mimetypes.guess_type(artifact_path)
    return Response(content=data, media_type=media_type or "application/octet-stream")
