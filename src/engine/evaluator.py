# ==============================================================================
# File: src/engine/evaluator.py
# Description: Rigorous Evaluation Protocol Engine for GUARD.
#
# Protocols Implemented:
#   1. In-Distribution Evaluation (FaceForensics++ test partition).
#   2. Cross-Dataset Generalization Testing (Celeb-DF-v2, DFDC, DiffusionForensics).
#   3. Robustness Degradation Sweeps (Quantization JPEG 90-30, Optical Blurs, Downsampling).
# ==============================================================================

import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Dict, Any, List, Union, Callable, Sequence
import json
import uuid
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from configs.config import GuardConfig, default_config
from src.models.guard_model import GUARDModel
from src.data.dataset import DatabaseManifestLoader, GuardDataset, GUARDDataset, create_dataloader
from src.data.augmentations import get_degradation_sweep_pipeline
from src.db.database import SessionLocal, init_db
from src.db.models import DatasetImage, EvaluationJob, EvaluationMetric
from src.utils.device import get_device
from src.utils.logger import app_logger
from src.utils.metrics import evaluate_predictions


class GUARDEvaluator:
    """
    Standardized benchmark evaluation suite for deepfake and generative image detection.
    Executes in-distribution validation, cross-dataset generalization testing,
    and single-factor degradation robustness sweeps.
    """

    def __init__(
        self,
        model: GUARDModel,
        checkpoint_path: Optional[Union[str, Path]] = None,
        config: Optional[GuardConfig] = None,
        device: Optional[torch.device] = None,
    ):
        """
        Parameters:
            model (GUARDModel): Model instance to evaluate.
            checkpoint_path (Optional[Union[str, Path]]): Optional weights file to load.
            config (Optional[GuardConfig]): Master configuration.
            device (Optional[torch.device]): Evaluation device (CUDA/CPU).
        """
        self.config = config or default_config
        self.device = device or get_device()
        self.model = model.to(self.device)

        # If a pre-trained checkpoint path is provided, load weights
        if checkpoint_path is not None:
            self.load_checkpoint(Path(checkpoint_path))

        self.model.eval()

    def load_checkpoint(self, checkpoint_path: Path) -> None:
        """
        Loads saved model weights from disk.

        Parameters:
            checkpoint_path (Path): Path to saved .pth file.
        """
        if not checkpoint_path.exists():
            app_logger.warning(f"Checkpoint not found at: {checkpoint_path}. Using current model weights.")
            return

        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        if "model_state_dict" in checkpoint:
            self.model.load_state_dict(checkpoint["model_state_dict"])
        else:
            self.model.load_state_dict(checkpoint)

        app_logger.info(f"Loaded checkpoint weights from: {checkpoint_path}")

    @torch.no_grad()
    def evaluate_dataloader(
        self,
        data_loader: DataLoader,
        dataset_name: str = "Test-Set"
    ) -> Dict[str, Any]:
        """
        Runs evaluation over a PyTorch DataLoader and computes complete metrics.

        Parameters:
            data_loader (DataLoader): DataLoader instance.
            dataset_name (str): Human-readable name for the benchmark dataset.

        Returns:
            Dict[str, Any]: Comprehensive metrics dictionary.
        """
        self.model.eval()
        all_labels = []
        all_probs = []
        all_paths = []

        app_logger.info(f"Evaluating benchmark: {dataset_name} ({len(data_loader.dataset)} samples)...")

        for batch in tqdm(data_loader, desc=f"Evaluating {dataset_name}"):
            images = batch["image"].to(self.device, non_blocking=True)
            labels = batch["label"].to(self.device, non_blocking=True)

            outputs = self.model(images)
            probs = outputs["probabilities"]

            all_labels.append(labels.detach().cpu().numpy())
            all_probs.append(probs.detach().cpu().numpy())
            all_paths.extend(batch["path"])

        y_true = np.vstack(all_labels).flatten()
        y_scores = np.vstack(all_probs).flatten()

        metrics = evaluate_predictions(y_true, y_scores)
        metrics["dataset_name"] = dataset_name
        metrics["total_samples"] = len(y_true)

        app_logger.info(
            f"[{dataset_name}] Accuracy: {metrics['accuracy'] * 100:.2f}% | "
            f"AUC-ROC: {metrics['auc_roc']:.4f} | "
            f"EER: {metrics['eer'] * 100:.2f}% | "
            f"F1: {metrics['f1_score']:.4f}"
        )

        return metrics

    def run_cross_dataset_evaluation(
        self,
        dataset_paths: Dict[str, Union[str, Path]],
        batch_size: int = 16,
        num_workers: int = 2,
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """
        Executes cross-dataset evaluation across multiple independent benchmark datasets
        (e.g., FaceForensics++, Celeb-DF-v2, DFDC, DiffusionForensics) to measure
        the cross-domain generalization gap.

        Parameters:
            dataset_paths (Dict[str, Path]): Dict mapping benchmark names to their folder paths.
            batch_size (int): Evaluation batch size.
            num_workers (int): DataLoader worker count (use 0 inside background worker processes).
            progress_callback (Optional[Callable]): Callback invoked with (progress_percent, stage_name).

        Returns:
            Dict[str, Dict[str, Any]]: Evaluation results keyed by dataset name.
        """
        results = {}
        total_ds = max(len(dataset_paths), 1)

        for idx, (ds_name, ds_path) in enumerate(dataset_paths.items(), start=1):
            path_obj = Path(ds_path)
            if not path_obj.exists():
                app_logger.warning(f"Benchmark path does not exist, skipping: {path_obj}")
                if progress_callback:
                    progress_callback((idx / total_ds) * 100.0, ds_name)
                continue

            # Instantiate dataset in validation mode (deterministic resizing, no random augmentations)
            ds = GUARDDataset(data_dir=path_obj, mode="val", target_size=(380, 380))
            if len(ds) == 0:
                app_logger.warning(f"Benchmark directory is empty: {path_obj}")
                if progress_callback:
                    progress_callback((idx / total_ds) * 100.0, ds_name)
                continue

            loader = create_dataloader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
            metrics = self.evaluate_dataloader(loader, dataset_name=ds_name)
            results[ds_name] = metrics
            if progress_callback:
                progress_callback((idx / total_ds) * 100.0, ds_name)

        return results

    def run_db_cross_dataset_evaluation(
        self,
        split: str = "benchmark",
        source_datasets: Optional[Sequence[str]] = None,
        batch_size: int = 16,
        num_workers: int = 0,
        cache_dir: Optional[str] = None,
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """
        Query DatasetImage for `split` (e.g. 'benchmark') grouped by `source_dataset`,
        stream pre-aligned face crops via GuardDataset, and compute metrics per dataset.
        """
        init_db()
        db = SessionLocal()
        try:
            q = db.query(DatasetImage.source_dataset).filter(DatasetImage.split == split).distinct()
            if source_datasets:
                q = q.filter(DatasetImage.source_dataset.in_(list(source_datasets)))
            dataset_names = [row[0] for row in q.all()]
        finally:
            db.close()

        results: Dict[str, Dict[str, Any]] = {}
        total_ds = max(len(dataset_names), 1)
        for idx, ds_name in enumerate(dataset_names, start=1):
            manifest = DatabaseManifestLoader(split=split, source_datasets=[ds_name])
            if len(manifest) == 0:
                continue
            ds = GuardDataset(
                manifest=manifest,
                mode="val",
                enable_face_align=False,
                target_size=(380, 380),
                cache_dir=cache_dir,
            )
            loader = create_dataloader(
                ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, drop_last=False
            )
            results[ds_name] = self.evaluate_dataloader(loader, dataset_name=ds_name)
            if progress_callback:
                progress_callback((idx / total_ds) * 100.0, ds_name)

        return results

    def persist_metrics_to_db(
        self,
        mode: str,
        report_data: Dict[str, Any],
        dataset_name: str = "guard_eval",
        input_params: Optional[Dict[str, Any]] = None,
    ) -> int:
        """
        Create a COMPLETED EvaluationJob record and write structured EvaluationMetric
        rows into PostgreSQL/SQLite. Returns the created job_id.
        """
        init_db()
        db = SessionLocal()
        try:
            now = datetime.now(timezone.utc)
            job = EvaluationJob(
                task_id=str(uuid.uuid4()),
                job_type="cross_dataset" if mode == "cross_dataset" else "degradation_sweep",
                status="COMPLETED",
                progress_percent=100.0,
                input_params=input_params or {"mode": mode, "dataset_name": dataset_name},
                result_summary=report_data,
                completed_at=now,
            )
            db.add(job)
            db.flush()

            metric_rows: List[EvaluationMetric] = []
            if mode == "in_distribution":
                metric_rows.append(
                    EvaluationMetric(
                        job_id=job.id,
                        dataset_name=str(report_data.get("dataset_name", dataset_name)),
                        degradation_type="none",
                        degradation_level="baseline",
                        auc_roc=float(report_data.get("auc_roc", 0.0)),
                        eer=float(report_data.get("eer", 0.0)),
                        f1_score=float(report_data.get("f1_score", 0.0)),
                        accuracy=float(report_data.get("accuracy", 0.0)),
                        sample_count=int(report_data.get("total_samples", 0)),
                    )
                )
            elif mode == "cross_dataset":
                for ds_name, m in report_data.items():
                    if not isinstance(m, dict):
                        continue
                    metric_rows.append(
                        EvaluationMetric(
                            job_id=job.id,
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
            else:
                for sweep_key, deg_type in [
                    ("jpeg_sweep", "jpeg"),
                    ("blur_sweep", "blur"),
                    ("downscale_sweep", "downscale"),
                ]:
                    for level, m in (report_data.get(sweep_key) or {}).items():
                        metric_rows.append(
                            EvaluationMetric(
                                job_id=job.id,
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

            if metric_rows:
                db.add_all(metric_rows)
            db.commit()
            app_logger.info(
                f"Persisted {len(metric_rows)} EvaluationMetric row(s) under EvaluationJob #{job.id}."
            )
            return int(job.id)
        finally:
            db.close()

    def run_degradation_sweep(
        self,
        dataset: GUARDDataset,
        jpeg_qualities: Optional[List[int]] = None,
        blur_limits: Optional[List[int]] = None,
        downscale_scales: Optional[List[float]] = None,
        batch_size: int = 16,
        num_workers: int = 2,
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ) -> Dict[str, Any]:
        """
        Sweeps through controlled single-factor degradations (JPEG compression levels,
        blur kernels, and downscaling ratios) to evaluate model resilience.

        Parameters:
            dataset (GUARDDataset): Source evaluation dataset.
            jpeg_qualities (Optional[List[int]]): List of JPEG quality factors (e.g. [90, 70, 50, 30]).
            blur_limits (Optional[List[int]]): List of blur kernel limits (e.g. [3, 5, 7]).
            downscale_scales (Optional[List[float]]): Optional downscale factors (e.g. [0.75, 0.5, 0.25]).
            batch_size (int): Batch size.
            num_workers (int): DataLoader worker count (use 0 inside background worker processes).
            progress_callback (Optional[Callable]): Callback invoked with (progress_percent, stage_name).

        Returns:
            Dict[str, Any]: Mapping of degradation factors to resulting performance metrics.
        """
        sweep_results: Dict[str, Any] = {
            "jpeg_sweep": {},
            "blur_sweep": {},
            "downscale_sweep": {},
        }

        qualities = self.config.evaluation.jpeg_sweep_qualities if jpeg_qualities is None else jpeg_qualities
        blurs = [3, 5, 7] if blur_limits is None else blur_limits
        scales = [] if downscale_scales is None else downscale_scales

        total_steps = max(len(qualities) + len(blurs) + len(scales), 1)
        completed_steps = 0

        # 1. JPEG Compression Sweep
        if qualities:
            app_logger.info(f"Starting JPEG Degradation Sweep across qualities: {qualities}")
            for q in qualities:
                dataset.augmentation.transform = get_degradation_sweep_pipeline(
                    jpeg_quality=q,
                    target_size=dataset.target_size
                )
                loader = create_dataloader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
                metrics = self.evaluate_dataloader(loader, dataset_name=f"JPEG-Q{q}")
                sweep_results["jpeg_sweep"][f"Q_{q}"] = metrics
                completed_steps += 1
                if progress_callback:
                    progress_callback((completed_steps / total_steps) * 100.0, f"JPEG-Q{q}")

        # 2. Blur Sweep
        if blurs:
            app_logger.info(f"Starting Blur Degradation Sweep across kernel limits: {blurs}")
            for b in blurs:
                dataset.augmentation.transform = get_degradation_sweep_pipeline(
                    blur_limit=b,
                    target_size=dataset.target_size
                )
                loader = create_dataloader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
                metrics = self.evaluate_dataloader(loader, dataset_name=f"Blur-K{b}")
                sweep_results["blur_sweep"][f"Kernel_{b}"] = metrics
                completed_steps += 1
                if progress_callback:
                    progress_callback((completed_steps / total_steps) * 100.0, f"Blur-K{b}")

        # 3. Downscale Sweep
        if scales:
            app_logger.info(f"Starting Downscale Degradation Sweep across scales: {scales}")
            for s in scales:
                dataset.augmentation.transform = get_degradation_sweep_pipeline(
                    downscale_scale=s,
                    target_size=dataset.target_size
                )
                loader = create_dataloader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
                metrics = self.evaluate_dataloader(loader, dataset_name=f"Downscale-{s}")
                sweep_results["downscale_sweep"][f"Scale_{s}"] = metrics
                completed_steps += 1
                if progress_callback:
                    progress_callback((completed_steps / total_steps) * 100.0, f"Downscale-{s}")

        return sweep_results

    def save_report(
        self,
        report_data: Dict[str, Any],
        output_filepath: Union[str, Path]
    ) -> None:
        """
        Exports evaluation metrics to a structured JSON file on disk.

        Parameters:
            report_data (Dict[str, Any]): Metrics report dictionary.
            output_filepath (Union[str, Path]): Target output file path.
        """
        out_path = Path(output_filepath)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report_data, f, indent=4)

        app_logger.info(f"Saved evaluation report to: {out_path}")
