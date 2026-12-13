# ==============================================================================
# File: scripts/calibrate_model.py
# Description: Post-training temperature scaling & EER threshold calibration.
#              Evaluates the validation split from PostgreSQL/SQLite via ONNX
#              Runtime, fits scalar temperature T minimizing Expected Calibration
#              Error (ECE) / NLL, computes optimal EER decision threshold, and
#              persists calibration metadata to ModelRegistry.
#
# Usage:
#   python scripts/calibrate_model.py
#   python scripts/calibrate_model.py --split val --model-version guard-onnx-v1
# ==============================================================================

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import (
    DEFAULT_EPOCH_CACHE_DIR,
    DatabaseManifestLoader,
    GuardDataset,
    create_dataloader,
)
from src.db.database import SessionLocal, init_db
from src.db.models import ModelRegistry
from src.inference_onnx import DEFAULT_MODEL_VERSION, DEFAULT_ONNX_PATH, load_onnx_session
from src.utils.logger import app_logger
from src.utils.metrics import compute_eer


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    x_clipped = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x_clipped))


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
    """Compute 15-bin Expected Calibration Error (ECE)."""
    y_true = np.asarray(y_true, dtype=np.float64).flatten()
    y_prob = np.asarray(y_prob, dtype=np.float64).flatten()
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(1, len(y_true))

    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        if np.any(mask):
            bin_acc = float(np.mean(y_true[mask]))
            bin_conf = float(np.mean(y_prob[mask]))
            ece += (float(np.sum(mask)) / n) * abs(bin_acc - bin_conf)
    return float(ece)


def fit_temperature_and_threshold(
    logits: np.ndarray,
    labels: np.ndarray,
) -> Dict[str, float]:
    """
    Fit scalar temperature T minimizing NLL + ECE on raw logits, and compute the
    optimal EER threshold on temperature-scaled probabilities.
    Guards against T -> 0 collapse on small or trivially separable validation sets.
    """
    logits = np.asarray(logits, dtype=np.float64).flatten()
    labels = np.asarray(labels, dtype=np.float64).flatten()

    probs_before = _sigmoid_np(logits)
    ece_before = compute_ece(labels, probs_before)

    has_both_classes = len(np.unique(labels)) > 1
    real_mask = labels < 0.5
    fake_mask = labels >= 0.5
    is_perfectly_separable = bool(
        has_both_classes and np.max(logits[real_mask]) < np.min(logits[fake_mask])
    )

    if not has_both_classes or (len(labels) < 30 and is_perfectly_separable):
        # Avoid overfitting T -> 0 on small/trivially separable calibration sets
        best_temp = 1.0
    else:
        def objective(temp: float) -> float:
            scaled_probs = np.clip(_sigmoid_np(logits / temp), 1e-7, 1.0 - 1e-7)
            nll = -float(
                np.mean(labels * np.log(scaled_probs) + (1.0 - labels) * np.log(1.0 - scaled_probs))
            )
            ece = compute_ece(labels, scaled_probs)
            reg = 0.05 * ((temp - 1.0) ** 2)
            return nll + 0.5 * ece + reg

        opt = minimize_scalar(objective, bounds=(0.5, 5.0), method="bounded")
        best_temp = float(opt.x) if opt.success else 1.0

    probs_after = _sigmoid_np(logits / best_temp)
    ece_after = compute_ece(labels, probs_after)

    if has_both_classes:
        val_auc = float(roc_auc_score(labels, probs_after))
        val_eer, eer_thresh = compute_eer(labels.astype(int), probs_after)
        if val_eer == 0.0 and is_perfectly_separable:
            max_real_prob = float(np.max(probs_after[real_mask]))
            min_fake_prob = float(np.min(probs_after[fake_mask]))
            optimal_threshold = float(np.clip(0.5 * (max_real_prob + min_fake_prob), 0.10, 0.90))
        else:
            optimal_threshold = float(np.clip(eer_thresh, 0.10, 0.90))
    else:
        val_auc = 0.0
        val_eer = 0.0
        optimal_threshold = 0.50

    return {
        "temperature": round(best_temp, 6),
        "optimal_threshold": round(optimal_threshold, 6),
        "ece_before": round(ece_before, 6),
        "ece_after": round(ece_after, 6),
        "val_eer": round(val_eer, 6),
        "val_auc_roc": round(val_auc, 6),
    }


def calibrate_and_register(
    split: str = "val",
    fallback_split: str = "train",
    source_datasets: Optional[Sequence[str]] = None,
    model_version: str = DEFAULT_MODEL_VERSION,
    onnx_path: Path = DEFAULT_ONNX_PATH,
    batch_size: int = 16,
    cache_dir: str = DEFAULT_EPOCH_CACHE_DIR,
) -> Dict[str, Any]:
    """
    Evaluate validation manifest with ONNX Runtime, fit temperature scaling +
    EER threshold, and upsert active row into ModelRegistry.
    """
    init_db()
    manifest = DatabaseManifestLoader(split=split, source_datasets=source_datasets)
    if len(manifest) == 0 and fallback_split:
        app_logger.warning(
            f"No DatasetImage rows found for split='{split}'; using stratified validation split from '{fallback_split}'."
        )
        base_manifest = DatabaseManifestLoader(split=fallback_split, source_datasets=source_datasets)
        if len(base_manifest) > 0:
            _, manifest = base_manifest.stratified_split(val_fraction=0.25, seed=42)
            if len(manifest) == 0:
                manifest = base_manifest

    if len(manifest) == 0:
        raise RuntimeError(
            "No validation samples available in DatasetImage. Run 'python scripts/migrate_local_data.py' first."
        )

    session, input_name, output_names, provider = load_onnx_session(onnx_path)
    if session is None or input_name is None:
        raise RuntimeError(f"ONNX model not found at {onnx_path}. Run 'python scripts/export_onnx.py' first.")

    logit_idx = output_names.index("logits")
    ds = GuardDataset(
        manifest=manifest,
        mode="val",
        enable_face_align=False,
        target_size=(380, 380),
        cache_dir=cache_dir,
    )
    loader = create_dataloader(ds, batch_size=batch_size, shuffle=False, num_workers=0, drop_last=False)

    all_logits = []
    all_labels = []
    for batch in loader:
        np_in = np.ascontiguousarray(batch["image"].numpy(), dtype=np.float32)
        ort_out = session.run([output_names[logit_idx]], {input_name: np_in})
        all_logits.append(ort_out[0].flatten())
        all_labels.append(batch["label"].numpy().flatten())

    logits_arr = np.concatenate(all_logits, axis=0)
    labels_arr = np.concatenate(all_labels, axis=0)

    metrics = fit_temperature_and_threshold(logits_arr, labels_arr)

    db = SessionLocal()
    try:
        now = datetime.now(timezone.utc)
        existing = (
            db.query(ModelRegistry)
            .filter(ModelRegistry.model_version == model_version)
            .first()
        )
        if existing is None:
            reg = ModelRegistry(
                model_version=model_version,
                temperature=metrics["temperature"],
                optimal_threshold=metrics["optimal_threshold"],
                ece_before=metrics["ece_before"],
                ece_after=metrics["ece_after"],
                val_eer=metrics["val_eer"],
                val_auc_roc=metrics["val_auc_roc"],
                sample_count=int(len(labels_arr)),
                is_active=True,
                created_at=now,
                updated_at=now,
            )
            db.add(reg)
        else:
            existing.temperature = metrics["temperature"]
            existing.optimal_threshold = metrics["optimal_threshold"]
            existing.ece_before = metrics["ece_before"]
            existing.ece_after = metrics["ece_after"]
            existing.val_eer = metrics["val_eer"]
            existing.val_auc_roc = metrics["val_auc_roc"]
            existing.sample_count = int(len(labels_arr))
            existing.is_active = True
            existing.updated_at = now
        db.commit()
    finally:
        db.close()

    result = {
        "model_version": model_version,
        "provider": provider,
        "sample_count": int(len(labels_arr)),
        **metrics,
    }
    app_logger.info(f"Calibration saved to ModelRegistry: {result}")
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calibrate GUARD temperature T and optimal EER threshold into ModelRegistry."
    )
    parser.add_argument("--split", type=str, default="val", help="Primary DatasetImage split.")
    parser.add_argument(
        "--fallback-split",
        type=str,
        default="train",
        help="Fallback split for stratified validation when primary split has 0 rows.",
    )
    parser.add_argument("--source-datasets", nargs="+", default=None, help="Optional source_dataset filters.")
    parser.add_argument("--model-version", type=str, default=DEFAULT_MODEL_VERSION, help="Registry model_version.")
    parser.add_argument("--onnx-path", type=Path, default=DEFAULT_ONNX_PATH, help="Path to ONNX model.")
    parser.add_argument("--batch-size", type=int, default=16, help="Validation batch size.")
    parser.add_argument("--cache-dir", type=str, default=DEFAULT_EPOCH_CACHE_DIR, help="Local disk LRU cache.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    calibrate_and_register(
        split=args.split,
        fallback_split=args.fallback_split,
        source_datasets=args.source_datasets,
        model_version=args.model_version,
        onnx_path=args.onnx_path,
        batch_size=args.batch_size,
        cache_dir=args.cache_dir,
    )


if __name__ == "__main__":
    main()
