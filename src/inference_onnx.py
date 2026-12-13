# ==============================================================================
# File: src/inference_onnx.py
# Description: Shared ONNX Runtime inference, face alignment, pHash computation,
#              temperature calibration lookup, structured artifact storage, and
#              Redis/DB persistence helper.
# ==============================================================================

import hashlib
import io
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps
from sqlalchemy.orm import Session

from configs.config import BASE_DIR, default_config
from src.db.cache import RedisCache, compute_phash
from src.db.models import DatasetImage, ModelRegistry, PredictionLog
from src.db.storage import (
    StorageClient,
    build_artifact_fft_key,
    build_artifact_heatmap_key,
    build_upload_input_key,
)
from src.preprocessing.face_aligner import FaceAligner
from src.ui.visualizations import create_spatial_heatmap_display, create_spectrum_display
from src.utils.logger import app_logger

DEFAULT_ONNX_PATH = BASE_DIR / "checkpoints" / "guard_model.onnx"
DEFAULT_MODEL_VERSION = os.getenv("GUARD_MODEL_VERSION", "guard-onnx-v1")


def select_execution_providers() -> List[str]:
    """Select CUDAExecutionProvider when available, else CPUExecutionProvider."""
    available = ort.get_available_providers()
    if "CUDAExecutionProvider" in available:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def load_onnx_session(
    onnx_path: Optional[Path] = None,
) -> Tuple[Optional[ort.InferenceSession], Optional[str], List[str], Optional[str]]:
    """
    Load an ONNX Runtime InferenceSession with graph optimizations enabled.
    Returns (session, input_name, output_names, active_provider).
    """
    target_path = Path(onnx_path or os.getenv("ONNX_MODEL_PATH", str(DEFAULT_ONNX_PATH)))
    if not target_path.is_file():
        app_logger.warning(
            f"ONNX model not found at {target_path}. Run 'python scripts/export_onnx.py' first."
        )
        return None, None, [], None

    providers = select_execution_providers()
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(str(target_path), sess_options=sess_opts, providers=providers)
    active_providers = session.get_providers()
    input_name = session.get_inputs()[0].name
    output_names = [o.name for o in session.get_outputs()]
    active_provider = active_providers[0] if active_providers else None

    app_logger.info(
        f"ONNX InferenceSession loaded from {target_path} (provider={active_provider})."
    )
    return session, input_name, output_names, active_provider


def load_model_calibration(
    db: Session,
    model_version: str = DEFAULT_MODEL_VERSION,
) -> Tuple[float, float]:
    """
    Load active scalar temperature T and optimal decision threshold from ModelRegistry.
    Defaults to (1.0, default_config.head.decision_threshold) if uncalibrated.
    """
    try:
        reg = (
            db.query(ModelRegistry)
            .filter(
                ModelRegistry.model_version == model_version,
                ModelRegistry.is_active.is_(True),
            )
            .first()
        )
        if reg is not None:
            temp = max(float(reg.temperature), 1e-4)
            thresh = min(max(float(reg.optimal_threshold), 0.05), 0.95)
            app_logger.info(
                f"Loaded ModelRegistry calibration for '{model_version}': T={temp:.4f}, threshold={thresh:.4f}."
            )
            return temp, thresh
    except Exception as exc:
        app_logger.warning(f"Could not load ModelRegistry calibration ({exc}); using defaults.")

    return 1.0, float(default_config.head.decision_threshold)


def sigmoid_scalar(x: float) -> float:
    """Numerically stable scalar sigmoid."""
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def encode_rgb_png(rgb_image: np.ndarray) -> bytes:
    """Encode an RGB uint8 NumPy array into PNG bytes."""
    bgr = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("Failed to encode PNG artifact.")
    return buf.tobytes()


def encode_rgb_jpg(rgb_image: np.ndarray, quality: int = 95) -> bytes:
    """Encode an RGB uint8 NumPy array into JPEG bytes."""
    bgr = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("Failed to encode JPEG artifact.")
    return buf.tobytes()


def prepare_aligned_tensor(
    raw_bytes: bytes,
    aligner: FaceAligner,
    enable_face_crop: bool = True,
) -> Dict[str, Any]:
    """
    Decode image bytes (honoring EXIF orientation), run FaceAligner (or center-crop
    fallback), resize to 380x380, scale to [0.0, 1.0], and transpose to (3, 380, 380)
    float32. ImageNet normalization is applied in-graph inside SpatialStream.normalize.
    """
    with Image.open(io.BytesIO(raw_bytes)) as opened:
        pil_img = ImageOps.exif_transpose(opened).convert("RGB")
    rgb_image = np.array(pil_img)

    if enable_face_crop:
        proc_result = aligner.process(rgb_image)
        aligned_rgb = proc_result["aligned_image"]
        face_detected = bool(proc_result["face_detected"])
        raw_bbox = proc_result.get("bbox")
        face_bbox = [int(v) for v in raw_bbox] if raw_bbox is not None else None
    else:
        aligned_rgb = aligner.fallback_center_crop(rgb_image)
        face_detected = False
        face_bbox = None

    tensor_chw = np.ascontiguousarray(
        (aligned_rgb.astype(np.float32) / 255.0).transpose(2, 0, 1),
        dtype=np.float32,
    )
    return {
        "rgb_image": rgb_image,
        "aligned_rgb": aligned_rgb,
        "face_detected": face_detected,
        "face_bbox": face_bbox,
        "tensor_chw": tensor_chw,
        "phash": compute_phash(pil_img),
    }


def build_cache_payload_from_log(log_entry: PredictionLog) -> Dict[str, Any]:
    """Build a compact JSON-serializable prediction payload for Redis storage."""
    return {
        "id": log_entry.id,
        "sha256_hash": log_entry.image_hash,
        "phash": log_entry.phash,
        "predicted_label": log_entry.predicted_label,
        "fake_probability": log_entry.fake_probability,
        "confidence_score": log_entry.confidence_score,
        "raw_logit": log_entry.raw_logit,
        "spatial_logit": log_entry.spatial_logit,
        "spatial_prob": log_entry.spatial_prob,
        "spatial_confidence": log_entry.spatial_confidence,
        "frequency_logit": log_entry.frequency_logit,
        "frequency_prob": log_entry.frequency_prob,
        "spectral_confidence": log_entry.spectral_confidence,
        "alpha_gate_mean": log_entry.alpha_gate_mean,
        "alpha_gate_std": log_entry.alpha_gate_std,
        "spatial_dominant_ratio": log_entry.spatial_dominant_ratio,
        "inference_time_ms": log_entry.inference_time_ms,
        "batch_inference_ms": log_entry.batch_inference_ms,
        "batch_size_used": log_entry.batch_size_used,
        "model_version": log_entry.model_version,
        "face_detected": log_entry.face_detected,
        "face_bbox": log_entry.face_bbox,
        "input_storage_key": log_entry.input_storage_key,
        "aligned_storage_key": log_entry.aligned_storage_key,
        "fft_plot_key": log_entry.fft_plot_key,
        "heatmap_key": log_entry.heatmap_key,
        "created_at": log_entry.created_at.isoformat() if log_entry.created_at else None,
    }


def persist_inference_result(
    raw_bytes: bytes,
    image_hash: str,
    phash: str,
    rgb_image: np.ndarray,
    aligned_rgb: np.ndarray,
    face_detected: bool,
    face_bbox: Optional[List[int]],
    inference_out: Dict[str, Any],
    filename: Optional[str],
    content_type: Optional[str],
    storage: StorageClient,
    db: Session,
    threshold: float = 0.50,
    temperature: float = 1.0,
    end_to_end_ms: Optional[float] = None,
    batch_job_id: Optional[int] = None,
    model_version: str = DEFAULT_MODEL_VERSION,
    cache: Optional[RedisCache] = None,
) -> PredictionLog:
    """
    Apply temperature scaling, generate diagnostic FFT/heatmap visualizations,
    persist artifacts to StorageClient, insert PredictionLog + DatasetImage rows,
    and warm RedisCache.
    """
    raw_logit = float(inference_out["logit"])
    safe_temp = max(float(temperature), 1e-4)
    fake_prob = sigmoid_scalar(raw_logit / safe_temp)

    alpha_weight = float(inference_out["alpha_weight"])
    alpha_gate_std = float(inference_out.get("alpha_gate_std", 0.0))
    spatial_dominant_ratio = float(
        inference_out.get("spatial_dominant_ratio", 1.0 if alpha_weight > 0.5 else 0.0)
    )
    spatial_logit = float(inference_out["spatial_logit"])
    frequency_logit = float(inference_out["frequency_logit"])

    spatial_prob = sigmoid_scalar(spatial_logit / safe_temp)
    frequency_prob = sigmoid_scalar(frequency_logit / safe_temp)
    spatial_conf = spatial_prob if spatial_prob >= 0.5 else (1.0 - spatial_prob)
    spectral_conf = frequency_prob if frequency_prob >= 0.5 else (1.0 - frequency_prob)

    is_fake = fake_prob >= threshold
    predicted_label = default_config.head.labels[1] if is_fake else default_config.head.labels[0]
    confidence = fake_prob if is_fake else (1.0 - fake_prob)

    spectrum_rgb = create_spectrum_display(inference_out["spectrum"])
    heatmap_rgb = create_spatial_heatmap_display(
        image_rgb=aligned_rgb,
        heatmap_tensor=inference_out["spatial_heatmap"],
        alpha=0.50,
    )

    now = datetime.now(timezone.utc)
    orig_suffix = Path(filename or "input.jpg").suffix.lstrip(".").lower() or "jpg"
    if orig_suffix not in {"png", "jpg", "jpeg", "webp", "bmp"}:
        orig_suffix = "jpg"
    orig_content_type = content_type or ("image/png" if orig_suffix == "png" else "image/jpeg")

    input_key = build_upload_input_key(image_hash, dt=now, ext=orig_suffix)
    aligned_key = f"uploads/{now:%Y}/{now:%m}/{now:%d}/{image_hash}_aligned.jpg"
    fft_key = build_artifact_fft_key(image_hash, dt=now)
    heatmap_key = build_artifact_heatmap_key(image_hash, dt=now)

    image_url = storage.save_bytes(input_key, raw_bytes, orig_content_type)
    aligned_image_url = storage.save_bytes(aligned_key, encode_rgb_jpg(aligned_rgb), "image/jpeg")
    fft_plot_url = storage.save_bytes(fft_key, encode_rgb_png(spectrum_rgb), "image/png")
    heatmap_url = storage.save_bytes(heatmap_key, encode_rgb_png(heatmap_rgb), "image/png")

    batch_ms = float(inference_out.get("batch_inference_ms", 0.0))
    batch_size_used = int(inference_out.get("batch_size_used", 1))
    latency_ms = float(end_to_end_ms) if end_to_end_ms is not None else batch_ms

    log_entry = PredictionLog(
        image_hash=image_hash,
        phash=phash,
        image_url=image_url,
        predicted_label=predicted_label,
        confidence_score=confidence,
        spatial_confidence=spatial_conf,
        spectral_confidence=spectral_conf,
        alpha_gate_mean=alpha_weight,
        alpha_gate_std=alpha_gate_std,
        spatial_dominant_ratio=spatial_dominant_ratio,
        inference_time_ms=round(latency_ms, 3),
        batch_inference_ms=round(batch_ms, 3),
        batch_size_used=batch_size_used,
        model_version=model_version,
        input_storage_key=input_key,
        aligned_storage_key=aligned_key,
        fft_plot_key=fft_key,
        heatmap_key=heatmap_key,
        fake_probability=fake_prob,
        raw_logit=raw_logit,
        decision_threshold=threshold,
        spatial_logit=spatial_logit,
        spatial_prob=spatial_prob,
        frequency_logit=frequency_logit,
        frequency_prob=frequency_prob,
        face_detected=face_detected,
        face_bbox=face_bbox,
        aligned_image_url=aligned_image_url,
        fft_plot_url=fft_plot_url,
        heatmap_url=heatmap_url,
        original_filename=filename,
        is_near_duplicate=False,
        cache_hit=False,
        batch_job_id=batch_job_id,
    )
    db.add(log_entry)

    existing_img = (
        db.query(DatasetImage).filter(DatasetImage.sha256_hash == image_hash).first()
    )
    if existing_img is None:
        h, w = rgb_image.shape[:2]
        db.add(
            DatasetImage(
                sha256_hash=image_hash,
                phash=phash,
                raw_storage_key=input_key,
                aligned_storage_key=aligned_key,
                label="ai" if is_fake else "real",
                generator_family="diffusion" if is_fake else "camera",
                source_dataset="custom",
                split="upload",
                filename=filename or f"{image_hash[:12]}.{orig_suffix}",
                width=int(w),
                height=int(h),
                face_detected=face_detected,
            )
        )

    db.commit()
    db.refresh(log_entry)

    if cache is not None:
        cache.set_prediction(
            model_version=model_version,
            sha256_hash=image_hash,
            payload=build_cache_payload_from_log(log_entry),
            phash=phash,
        )

    return log_entry


def run_single_image_inference(
    raw_bytes: bytes,
    filename: Optional[str],
    content_type: Optional[str],
    session: ort.InferenceSession,
    input_name: str,
    output_names: List[str],
    aligner: FaceAligner,
    storage: StorageClient,
    db: Session,
    threshold: float = 0.50,
    enable_face_crop: bool = True,
    batch_job_id: Optional[int] = None,
    model_version: str = DEFAULT_MODEL_VERSION,
    cache: Optional[RedisCache] = None,
    phash: Optional[str] = None,
    temperature: float = 1.0,
) -> PredictionLog:
    """
    Synchronous single-image ONNX inference helper (used by Celery workers).
    """
    t_start = time.perf_counter()
    image_hash = hashlib.sha256(raw_bytes).hexdigest()
    prep = prepare_aligned_tensor(raw_bytes, aligner, enable_face_crop=enable_face_crop)
    tensor_bchw = np.ascontiguousarray(prep["tensor_chw"][None, ...], dtype=np.float32)

    t_ort = time.perf_counter()
    ort_outputs = session.run(output_names, {input_name: tensor_bchw})
    batch_ms = (time.perf_counter() - t_ort) * 1000.0
    out_map = dict(zip(output_names, ort_outputs))

    alpha_mean = float(np.mean(out_map["alpha_weight"][0]))
    alpha_std = (
        float(np.asarray(out_map["alpha_gate_std"][0]).item())
        if "alpha_gate_std" in out_map
        else 0.0
    )
    sp_dom_ratio = (
        float(np.asarray(out_map["spatial_dominant_ratio"][0]).item())
        if "spatial_dominant_ratio" in out_map
        else (1.0 if alpha_mean > 0.5 else 0.0)
    )

    inference_out = {
        "logit": float(out_map["logits"][0, 0]),
        "probability": float(out_map["probabilities"][0, 0]),
        "alpha_weight": alpha_mean,
        "alpha_gate_std": alpha_std,
        "spatial_dominant_ratio": sp_dom_ratio,
        "spatial_logit": float(out_map["spatial_logit"][0, 0]),
        "frequency_logit": float(out_map["frequency_logit"][0, 0]),
        "spectrum": out_map["spectrum"],
        "spatial_heatmap": out_map["spatial_heatmap"],
        "batch_size_used": 1,
        "batch_inference_ms": round(batch_ms, 3),
    }

    end_to_end_ms = (time.perf_counter() - t_start) * 1000.0
    return persist_inference_result(
        raw_bytes=raw_bytes,
        image_hash=image_hash,
        phash=phash or prep["phash"],
        rgb_image=prep["rgb_image"],
        aligned_rgb=prep["aligned_rgb"],
        face_detected=prep["face_detected"],
        face_bbox=prep["face_bbox"],
        inference_out=inference_out,
        filename=filename,
        content_type=content_type,
        storage=storage,
        db=db,
        threshold=threshold,
        temperature=temperature,
        end_to_end_ms=end_to_end_ms,
        batch_job_id=batch_job_id,
        model_version=model_version,
        cache=cache,
    )
