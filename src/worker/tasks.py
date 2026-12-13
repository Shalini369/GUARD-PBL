# ==============================================================================
# File: src/worker/tasks.py
# Description: Celery background tasks for GUARD:
#   - run_batch_inference_task: Batch image alignment + ONNX inference + artifacts
#   - run_degradation_sweep_task: Robustness evaluation sweeps storing structured
#     EvaluationMetric rows in PostgreSQL/SQLite
#   - ingest_dataset_task: Directory walk, face pre-alignment, structured S3/local
#     upload & conflict-safe DatasetImage catalog insertion
# ==============================================================================

import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from PIL import Image

from configs.config import BASE_DIR, default_config
from src.data.dataset import GUARDDataset, create_dataloader
from src.db.cache import compute_phash
from src.db.database import SessionLocal
from src.db.models import DatasetImage, EvaluationJob, EvaluationMetric
from src.db.storage import (
    StorageClient,
    build_dataset_aligned_key,
    build_dataset_raw_key,
)
from src.engine.evaluator import GUARDEvaluator
from src.inference_onnx import (
    DEFAULT_MODEL_VERSION,
    encode_rgb_jpg,
    load_model_calibration,
    run_single_image_inference,
)
from src.models.guard_model import load_guard_checkpoint
from src.utils.logger import app_logger
from src.worker.celery_app import celery_app, get_worker_resources

VALID_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


class _OnnxEvaluatorAdapter:
    """
    Lightweight adapter allowing GUARDEvaluator (src/engine/evaluator.py) to run
    evaluation dataloaders using the Celery worker's preloaded ONNX Runtime session.
    """

    def __init__(self, session: Any, input_name: str, output_names: List[str]):
        self.session = session
        self.input_name = input_name
        self.output_names = output_names
        self._prob_idx = output_names.index("probabilities")

    def to(self, device: Any) -> "_OnnxEvaluatorAdapter":
        return self

    def eval(self) -> "_OnnxEvaluatorAdapter":
        return self

    def __call__(self, images: torch.Tensor) -> Dict[str, torch.Tensor]:
        np_input = np.ascontiguousarray(images.detach().cpu().numpy(), dtype=np.float32)
        ort_out = self.session.run([self.output_names[self._prob_idx]], {self.input_name: np_input})
        probs = torch.from_numpy(ort_out[0])
        return {"probabilities": probs}


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _update_job(
    db: Any,
    job_id: int,
    *,
    status: Optional[str] = None,
    progress_percent: Optional[float] = None,
    result_summary: Optional[Dict[str, Any]] = None,
    error_message: Optional[str] = None,
    completed: bool = False,
) -> None:
    """Safely update EvaluationJob state in the database."""
    job = db.query(EvaluationJob).filter(EvaluationJob.id == job_id).first()
    if job is None:
        return
    if status is not None:
        job.status = status
    if progress_percent is not None:
        job.progress_percent = round(min(max(float(progress_percent), 0.0), 100.0), 2)
    if result_summary is not None:
        job.result_summary = result_summary
    if error_message is not None:
        job.error_message = error_message
    if completed:
        job.completed_at = _utcnow()
    db.commit()


def _load_item_bytes(
    item: Union[str, Dict[str, Any]],
    storage: StorageClient,
) -> Tuple[bytes, str, Optional[str]]:
    """
    Resolve raw bytes from a staged storage key, local filesystem path, or item dict.
    """
    if isinstance(item, dict):
        key = item.get("storage_key") or item.get("path") or item.get("url") or ""
        filename = item.get("filename") or Path(key).name or "image.png"
        content_type = item.get("content_type")
    else:
        key = str(item)
        filename = Path(key).name or "image.png"
        content_type = None

    for prefix in ("/static/", "/api/v1/artifacts/"):
        if key.startswith(prefix):
            storage_key = key[len(prefix):]
            data = storage.load_bytes(storage_key)
            if data is not None:
                return data, filename, content_type

    data = None
    try:
        data = storage.load_bytes(key)
    except ValueError:
        data = None
    if data is not None:
        return data, filename, content_type

    local_path = Path(key)
    if local_path.is_file():
        return local_path.read_bytes(), filename, content_type

    raise FileNotFoundError(f"Could not resolve batch image input: {key}")


def _bulk_insert_dataset_images(db: Any, rows: List[Dict[str, Any]]) -> int:
    """
    Insert DatasetImage dicts using SQLAlchemy dialect-specific ON CONFLICT DO NOTHING
    on sha256_hash, returning the number of inserted rows.
    """
    if not rows:
        return 0
    dialect_name = db.bind.dialect.name if db.bind is not None else "sqlite"
    if dialect_name == "postgresql":
        from sqlalchemy.dialects.postgresql import insert as pg_insert

        stmt = pg_insert(DatasetImage).values(rows).on_conflict_do_nothing(
            index_elements=["sha256_hash"]
        )
    else:
        from sqlalchemy.dialects.sqlite import insert as sqlite_insert

        stmt = sqlite_insert(DatasetImage).values(rows).on_conflict_do_nothing(
            index_elements=["sha256_hash"]
        )
    res = db.execute(stmt)
    db.commit()
    return int(res.rowcount or 0) if res.rowcount is not None and res.rowcount >= 0 else len(rows)


def _persist_evaluation_metrics(
    db: Any,
    job_id: int,
    dataset_name: str,
    report: Dict[str, Any],
) -> int:
    """Persist structured EvaluationMetric rows for an evaluation or degradation sweep job."""
    metric_rows: List[EvaluationMetric] = []
    mode = report.get("mode", "degradation_sweep")

    if mode == "degradation_sweep":
        sweep_mapping = [
            ("jpeg_sweep", "jpeg"),
            ("blur_sweep", "blur"),
            ("downscale_sweep", "downscale"),
        ]
        for sweep_key, deg_type in sweep_mapping:
            for level, m in (report.get(sweep_key) or {}).items():
                metric_rows.append(
                    EvaluationMetric(
                        job_id=job_id,
                        dataset_name=dataset_name,
                        degradation_type=deg_type,
                        degradation_level=str(level),
                        auc_roc=float(m.get("auc_roc", 0.0)),
                        eer=float(m.get("eer", 0.0)),
                        f1_score=float(m.get("f1_score", 0.0)),
                        accuracy=float(m.get("accuracy", 0.0)),
                        sample_count=int(m.get("total_samples", 0)),
                    )
                )
    elif mode == "cross_dataset":
        for ds_name, m in (report.get("benchmarks") or {}).items():
            metric_rows.append(
                EvaluationMetric(
                    job_id=job_id,
                    dataset_name=str(ds_name),
                    degradation_type="none",
                    degradation_level="baseline",
                    auc_roc=float(m.get("auc_roc", 0.0)),
                    eer=float(m.get("eer", 0.0)),
                    f1_score=float(m.get("f1_score", 0.0)),
                    accuracy=float(m.get("accuracy", 0.0)),
                    sample_count=int(m.get("total_samples", 0)),
                )
            )
    elif mode == "in_distribution":
        m = report.get("metrics") or {}
        metric_rows.append(
            EvaluationMetric(
                job_id=job_id,
                dataset_name=str(m.get("dataset_name", dataset_name)),
                degradation_type="none",
                degradation_level="baseline",
                auc_roc=float(m.get("auc_roc", 0.0)),
                eer=float(m.get("eer", 0.0)),
                f1_score=float(m.get("f1_score", 0.0)),
                accuracy=float(m.get("accuracy", 0.0)),
                sample_count=int(m.get("total_samples", 0)),
            )
        )

    if metric_rows:
        db.add_all(metric_rows)
        db.commit()
    return len(metric_rows)


@celery_app.task(name="guard.run_batch_inference", bind=True)
def run_batch_inference_task(
    self: Any,
    job_id: int,
    file_paths_or_urls: List[Union[str, Dict[str, Any]]],
    threshold: float = 0.50,
    enable_face_crop: bool = True,
) -> Dict[str, Any]:
    """
    Execute face alignment, ONNX Runtime inference, and artifact generation across
    a batch of staged/local images, logging each PredictionLog with batch_job_id.
    """
    resources = get_worker_resources()
    session = resources["session"]
    input_name = resources["input_name"]
    output_names = resources["output_names"]
    aligner = resources["aligner"]
    storage: StorageClient = resources["storage"]
    cache = resources.get("cache")

    db = SessionLocal()
    try:
        if session is None:
            raise RuntimeError("ONNX InferenceSession is not loaded in Celery worker.")

        _update_job(db, job_id, status="RUNNING", progress_percent=0.0)
        temperature, _ = load_model_calibration(db, DEFAULT_MODEL_VERSION)

        total = len(file_paths_or_urls)
        if total == 0:
            summary = {
                "total_images": 0,
                "processed": 0,
                "failed": 0,
                "fake_count": 0,
                "real_count": 0,
                "mean_confidence": 0.0,
                "mean_inference_ms": 0.0,
            }
            _update_job(
                db,
                job_id,
                status="COMPLETED",
                progress_percent=100.0,
                result_summary=summary,
                completed=True,
            )
            return summary

        processed = 0
        failed = 0
        fake_count = 0
        real_count = 0
        confidences: List[float] = []
        latencies: List[float] = []
        errors: List[Dict[str, str]] = []

        for idx, item in enumerate(file_paths_or_urls, start=1):
            try:
                raw_bytes, filename, content_type = _load_item_bytes(item, storage)
                log_entry = run_single_image_inference(
                    raw_bytes=raw_bytes,
                    filename=filename,
                    content_type=content_type,
                    session=session,
                    input_name=input_name,
                    output_names=output_names,
                    aligner=aligner,
                    storage=storage,
                    db=db,
                    threshold=threshold,
                    enable_face_crop=enable_face_crop,
                    batch_job_id=job_id,
                    model_version=DEFAULT_MODEL_VERSION,
                    cache=cache,
                    temperature=temperature,
                )
                processed += 1
                is_fake = (log_entry.fake_probability or 0.0) >= threshold
                if is_fake:
                    fake_count += 1
                else:
                    real_count += 1
                confidences.append(float(log_entry.confidence_score))
                latencies.append(float(log_entry.inference_time_ms))
            except Exception as item_exc:
                failed += 1
                errors.append({"item": str(item), "error": str(item_exc)})
                app_logger.warning(f"Batch job {job_id} item failed ({item}): {item_exc}")

            _update_job(db, job_id, progress_percent=(idx / total) * 100.0)

        summary = {
            "total_images": total,
            "processed": processed,
            "failed": failed,
            "fake_count": fake_count,
            "real_count": real_count,
            "mean_confidence": round(float(np.mean(confidences)), 4) if confidences else 0.0,
            "mean_inference_ms": round(float(np.mean(latencies)), 3) if latencies else 0.0,
            "errors": errors[:20],
        }
        _update_job(
            db,
            job_id,
            status="COMPLETED",
            progress_percent=100.0,
            result_summary=summary,
            completed=True,
        )
        return summary

    except Exception as exc:
        app_logger.exception(f"Batch inference job {job_id} failed: {exc}")
        _update_job(
            db,
            job_id,
            status="FAILED",
            error_message=str(exc),
            completed=True,
        )
        raise
    finally:
        db.close()


def _resolve_dataset_dir(dataset_split: str) -> Path:
    """Resolve a dataset split alias ('train', 'test', 'val') or path into a directory."""
    candidate = Path(dataset_split)
    if candidate.is_dir():
        return candidate
    rel = BASE_DIR / dataset_split
    if rel.is_dir():
        return rel
    for prefix in [BASE_DIR / "data", BASE_DIR / "data" / "processed"]:
        p = prefix / dataset_split
        if p.is_dir():
            return p
    return rel


@celery_app.task(name="guard.run_degradation_sweep", bind=True)
def run_degradation_sweep_task(
    self: Any,
    job_id: int,
    dataset_split: str = "data/train",
    degradations: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Execute evaluation benchmarks (`degradation_sweep`, `in_distribution`, or
    `cross_dataset`) in the background via GUARDEvaluator and persist structured
    EvaluationMetric rows in PostgreSQL/SQLite.
    """
    resources = get_worker_resources()
    session = resources["session"]
    input_name = resources["input_name"]
    output_names = resources["output_names"]

    db = SessionLocal()
    try:
        _update_job(db, job_id, status="RUNNING", progress_percent=0.0)
        temperature, _ = load_model_calibration(db, DEFAULT_MODEL_VERSION)

        cfg = dict(degradations or {})
        mode = str(cfg.get("mode", "degradation_sweep")).lower()
        batch_size = int(cfg.get("batch_size", 8))

        if session is not None:
            eval_model = _OnnxEvaluatorAdapter(session, input_name, output_names)
            backend_used = "onnxruntime"
        else:
            pt_model, _, _ = load_guard_checkpoint(
                checkpoint_path=default_config.paths.checkpoints_dir / "guard_best.pth",
                config=default_config,
            )
            eval_model = pt_model
            backend_used = "pytorch"

        evaluator = GUARDEvaluator(model=eval_model, config=default_config, device=torch.device("cpu"))

        def on_progress(pct: float, stage: str) -> None:
            _update_job(db, job_id, progress_percent=pct)

        if mode == "cross_dataset":
            bench_dir = _resolve_dataset_dir(cfg.get("benchmarks_dir", "data/benchmarks"))
            benchmarks = {
                "FaceForensics++": bench_dir / "FaceForensics++",
                "Celeb-DF-v2": bench_dir / "Celeb-DF-v2",
                "DFDC": bench_dir / "DFDC",
                "DiffusionForensics": bench_dir / "DiffusionForensics",
            }
            if not any(p.is_dir() for p in benchmarks.values()):
                ds_dir = _resolve_dataset_dir(dataset_split)
                benchmarks = {ds_dir.name: ds_dir}
            dataset_label = "cross_dataset"
            report = {
                "mode": "cross_dataset",
                "backend": backend_used,
                "benchmarks": evaluator.run_cross_dataset_evaluation(
                    benchmarks,
                    batch_size=batch_size,
                    num_workers=0,
                    progress_callback=on_progress,
                ),
            }
        elif mode == "in_distribution":
            ds_dir = _resolve_dataset_dir(dataset_split)
            if not ds_dir.is_dir():
                raise FileNotFoundError(f"Dataset directory not found: {ds_dir}")
            dataset = GUARDDataset(data_dir=ds_dir, mode="test", target_size=(380, 380))
            if len(dataset) == 0:
                raise ValueError(f"No valid images found in dataset directory: {ds_dir}")
            loader = create_dataloader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
            metrics = evaluator.evaluate_dataloader(loader, dataset_name=ds_dir.name)
            dataset_label = ds_dir.name
            report = {
                "mode": "in_distribution",
                "backend": backend_used,
                "dataset_dir": str(ds_dir),
                "metrics": metrics,
            }
        else:
            ds_dir = _resolve_dataset_dir(dataset_split)
            if not ds_dir.is_dir():
                raise FileNotFoundError(f"Dataset directory not found: {ds_dir}")
            dataset = GUARDDataset(data_dir=ds_dir, mode="test", target_size=(380, 380))
            if len(dataset) == 0:
                raise ValueError(f"No valid images found in dataset directory: {ds_dir}")

            jpeg_qualities = cfg.get("jpeg_qualities", [90, 70, 50, 30])
            blur_limits = cfg.get("blur_limits", [3, 5, 7])
            downscale_scales = cfg.get("downscale_scales", [0.75, 0.5])

            sweep = evaluator.run_degradation_sweep(
                dataset=dataset,
                jpeg_qualities=jpeg_qualities,
                blur_limits=blur_limits,
                downscale_scales=downscale_scales,
                batch_size=batch_size,
                num_workers=0,
                progress_callback=on_progress,
            )
            dataset_label = ds_dir.name
            report = {
                "mode": "degradation_sweep",
                "backend": backend_used,
                "dataset_dir": str(ds_dir),
                "total_samples": len(dataset),
                **sweep,
            }

        metrics_count = _persist_evaluation_metrics(db, job_id, dataset_label, report)
        report["persisted_metrics_count"] = metrics_count

        _update_job(
            db,
            job_id,
            status="COMPLETED",
            progress_percent=100.0,
            result_summary=report,
            completed=True,
        )
        return report

    except Exception as exc:
        app_logger.exception(f"Evaluation job {job_id} failed: {exc}")
        _update_job(
            db,
            job_id,
            status="FAILED",
            error_message=str(exc),
            completed=True,
        )
        raise
    finally:
        db.close()


def _infer_label_and_family(file_path: Path, source_model: Optional[str] = None) -> Tuple[str, str]:
    """Infer normalized label ('real' | 'ai') and generator_family from path/hints."""
    parts = {p.lower() for p in file_path.parts}
    is_ai = any(k in parts for k in ("fake", "ai", "manipulated", "synthetic", "diffusion", "gan"))
    label = "ai" if is_ai else "real"

    if source_model:
        fam_lower = source_model.lower()
        if "gan" in fam_lower:
            return label, "gan"
        if "diff" in fam_lower or "sd" in fam_lower or "midjourney" in fam_lower:
            return label, "diffusion"
        if "deepfake" in fam_lower or "swap" in fam_lower:
            return label, "deepfake"
        if "cam" in fam_lower or "real" in fam_lower:
            return label, "camera"
        return label, fam_lower[:64]

    if "gan" in parts:
        return label, "gan"
    if "diffusion" in parts:
        return label, "diffusion"
    return label, ("deepfake" if is_ai else "camera")


def _infer_source_dataset(file_path: Path, default_name: str = "custom") -> str:
    """Infer known benchmark dataset family from path components."""
    joined = str(file_path).lower()
    if "faceforensics" in joined or "ff++" in joined:
        return "FF++"
    if "celeb-df" in joined or "celebdf" in joined:
        return "Celeb-DF"
    if "dfdc" in joined:
        return "DFDC"
    return default_name


@celery_app.task(name="guard.ingest_dataset", bind=True)
def ingest_dataset_task(
    self: Any,
    job_id: int,
    source_dir: str,
    split: str = "train",
    source_model: Optional[str] = None,
    source_dataset: str = "custom",
) -> Dict[str, Any]:
    """
    Walk a dataset directory, compute SHA-256 + pHash, run FaceAligner once,
    upload raw and aligned JPEG images under structured S3/local prefixes, and
    bulk-insert metadata into dataset_images with ON CONFLICT DO NOTHING.
    """
    resources = get_worker_resources()
    aligner = resources["aligner"]
    storage: StorageClient = resources["storage"]

    db = SessionLocal()
    try:
        _update_job(db, job_id, status="RUNNING", progress_percent=0.0)
        temperature, _ = load_model_calibration(db, DEFAULT_MODEL_VERSION)

        root_dir = Path(source_dir)
        if not root_dir.is_dir():
            rel_dir = BASE_DIR / source_dir
            if rel_dir.is_dir():
                root_dir = rel_dir
            else:
                raise FileNotFoundError(f"Ingestion source directory not found: {source_dir}")

        image_files = sorted(
            p for p in root_dir.rglob("*") if p.is_file() and p.suffix.lower() in VALID_IMAGE_EXTENSIONS
        )
        total = len(image_files)
        if total == 0:
            summary = {
                "source_dir": str(root_dir),
                "split": split,
                "source_dataset": source_dataset,
                "total_discovered": 0,
                "inserted": 0,
                "skipped_duplicates": 0,
                "failed": 0,
                "faces_detected": 0,
            }
            _update_job(
                db,
                job_id,
                status="COMPLETED",
                progress_percent=100.0,
                result_summary=summary,
                completed=True,
            )
            return summary

        existing_hashes = {row[0] for row in db.query(DatasetImage.sha256_hash).all()}
        existing_phashes = {row[0] for row in db.query(DatasetImage.phash).all() if row[0]}

        pending_rows: List[Dict[str, Any]] = []
        inserted_total = 0
        skipped_duplicates = 0
        failed = 0
        faces_detected = 0

        for idx, file_path in enumerate(image_files, start=1):
            try:
                raw_bytes = file_path.read_bytes()
                sha256_hash = hashlib.sha256(raw_bytes).hexdigest()
                if sha256_hash in existing_hashes:
                    skipped_duplicates += 1
                    _update_job(db, job_id, progress_percent=(idx / total) * 100.0)
                    continue

                with Image.open(file_path) as pil_img:
                    rgb_pil = pil_img.convert("RGB")
                    phash = compute_phash(rgb_pil)
                    if phash in existing_phashes:
                        skipped_duplicates += 1
                        _update_job(db, job_id, progress_percent=(idx / total) * 100.0)
                        continue
                    rgb_image = np.array(rgb_pil)

                h, w = rgb_image.shape[:2]
                proc = aligner.process(rgb_image)
                aligned_rgb = proc["aligned_image"]
                has_face = bool(proc["face_detected"])
                if has_face:
                    faces_detected += 1

                label, gen_family = _infer_label_and_family(file_path, source_model=source_model)
                ds_name = _infer_source_dataset(file_path, default_name=source_dataset)

                raw_key = build_dataset_raw_key(ds_name, split, label, sha256_hash, ext="jpg")
                aligned_key = build_dataset_aligned_key(ds_name, split, label, sha256_hash, ext="jpg")

                storage.save_bytes(raw_key, encode_rgb_jpg(rgb_image), "image/jpeg")
                storage.save_bytes(aligned_key, encode_rgb_jpg(aligned_rgb), "image/jpeg")

                pending_rows.append(
                    {
                        "sha256_hash": sha256_hash,
                        "phash": phash,
                        "raw_storage_key": raw_key,
                        "aligned_storage_key": aligned_key,
                        "label": label,
                        "generator_family": gen_family,
                        "source_dataset": ds_name,
                        "split": split,
                        "filename": file_path.name,
                        "width": int(w),
                        "height": int(h),
                        "face_detected": has_face,
                        "created_at": _utcnow(),
                    }
                )
                existing_hashes.add(sha256_hash)
                existing_phashes.add(phash)
            except Exception as img_exc:
                failed += 1
                app_logger.warning(f"Ingestion failed for {file_path}: {img_exc}")

            if len(pending_rows) >= 50:
                inserted_total += _bulk_insert_dataset_images(db, pending_rows)
                pending_rows.clear()

            _update_job(db, job_id, progress_percent=(idx / total) * 100.0)

        if pending_rows:
            inserted_total += _bulk_insert_dataset_images(db, pending_rows)

        summary = {
            "source_dir": str(root_dir),
            "split": split,
            "source_dataset": source_dataset,
            "total_discovered": total,
            "inserted": inserted_total,
            "skipped_duplicates": skipped_duplicates,
            "failed": failed,
            "faces_detected": faces_detected,
        }
        _update_job(
            db,
            job_id,
            status="COMPLETED",
            progress_percent=100.0,
            result_summary=summary,
            completed=True,
        )
        return summary

    except Exception as exc:
        app_logger.exception(f"Dataset ingestion job {job_id} failed: {exc}")
        _update_job(
            db,
            job_id,
            status="FAILED",
            error_message=str(exc),
            completed=True,
        )
        raise
    finally:
        db.close()
