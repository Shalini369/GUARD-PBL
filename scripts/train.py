# ==============================================================================
# File: scripts/train.py
# Description: Scalable Multi-Generator Training Engine for GUARD Deepfake Detector.
#
# Supports:
#   - Streaming from PostgreSQL/S3 (`db_stream`), WebDataset shards (`webdataset`),
#     or local multi-split directories (`data/train`, `data/val`).
#   - Mixed-precision training (`torch.amp.autocast` + `GradScaler`) on CUDA.
#   - Gradient accumulation (`--grad-accum-steps`) for large effective batch sizes.
#   - OS-aware DataLoader `--num-workers` auto-tuning for Windows/Linux.
#   - Robustness augmentations (random JPEG quality 60-100, blur, noise, flips).
#   - Linear warmup + cosine annealing LR schedule.
#   - Validation ROC-AUC, F1, Accuracy, Precision, Recall, EER evaluation and
#     early stopping checkpointing to `checkpoints/guard_best.pth`.
#
# Usage:
#   python scripts/train.py --data-backend local --epochs 15 --batch-size 16
#   python scripts/train.py --data-backend db_stream --epochs 20 --amp
# ==============================================================================

import argparse
import copy
import math
import os
import platform
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs import default_config
from src.data import DatabaseManifestLoader, GuardDataset, GuardWebDataset, create_dataloader
from src.data.augmentations import AugmentationPipeline
from src.data.dataset import DEFAULT_EPOCH_CACHE_DIR
from src.model import GUARDModel
from src.utils import app_logger, get_device, print_device_summary, set_seed
from src.utils.metrics import evaluate_predictions


def resolve_num_workers(requested: int, has_cuda: bool) -> int:
    """Tune DataLoader worker count cleanly across Windows and Linux."""
    if requested >= 0:
        return requested
    cores = os.cpu_count() or 2
    if platform.system().lower() == "windows":
        return min(2, max(0, cores // 4)) if has_cuda else 0
    return min(4, max(1, cores // 2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="GUARD: Scalable Multi-Generator Training Engine",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data-backend",
        type=str,
        default="local",
        choices=["local", "db_stream", "webdataset"],
        help="Training data source backend.",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/train",
        help="Local training folder containing 'real' and 'fake' subdirectories.",
    )
    parser.add_argument(
        "--val-dir",
        type=str,
        default="data/val",
        help="Optional dedicated validation folder containing 'real' and 'fake' subdirectories.",
    )
    parser.add_argument(
        "--val-split",
        type=float,
        default=0.15,
        help="Validation split fraction used only if --val-dir does not exist/is empty.",
    )
    parser.add_argument(
        "--source-datasets",
        nargs="+",
        default=None,
        help="Filter DatasetImage rows by source_dataset (db_stream backend).",
    )
    parser.add_argument(
        "--generator-family",
        type=str,
        default=None,
        help="Optional generator_family filter (db_stream backend).",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=DEFAULT_EPOCH_CACHE_DIR,
        help="Local disk LRU cache directory for streamed S3/MinIO objects.",
    )
    parser.add_argument(
        "--shards-prefix",
        type=str,
        default="shards",
        help="Storage key prefix for WebDataset .tar shards.",
    )
    parser.add_argument("--epochs", type=int, default=15, help="Maximum training epochs.")
    parser.add_argument("--batch-size", type=int, default=16, help="Micro-batch size per step.")
    parser.add_argument(
        "--grad-accum-steps",
        type=int,
        default=1,
        help="Number of gradient accumulation steps before each optimizer update.",
    )
    parser.add_argument("--lr", type=float, default=1e-4, help="Peak learning rate for AdamW.")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay.")
    parser.add_argument("--warmup-epochs", type=int, default=2, help="Linear warmup epochs.")
    parser.add_argument("--min-lr", type=float, default=1e-6, help="Minimum cosine LR.")
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=5,
        help="Stop early if monitored validation metric does not improve for N epochs (0 disables).",
    )
    parser.add_argument(
        "--monitor-metric",
        type=str,
        default="auc_roc",
        choices=["auc_roc", "f1_score"],
        help="Validation metric used for checkpoint selection and early stopping.",
    )
    parser.add_argument(
        "--amp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable mixed-precision training (automatically active when CUDA is available).",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=-1,
        help="DataLoader worker count (-1 auto-tunes for OS/hardware).",
    )
    parser.add_argument(
        "--jpeg-quality-min",
        type=int,
        default=60,
        help="Minimum random JPEG compression quality during training.",
    )
    parser.add_argument(
        "--jpeg-quality-max",
        type=int,
        default=100,
        help="Maximum random JPEG compression quality during training.",
    )
    parser.add_argument(
        "--blur-prob",
        type=float,
        default=0.25,
        help="Probability of slight Gaussian/Motion/Median blur augmentation.",
    )
    parser.add_argument(
        "--noise-prob",
        type=float,
        default=0.25,
        help="Probability of ISO sensor Gaussian noise augmentation.",
    )
    parser.add_argument(
        "--runtime-face-align",
        action="store_true",
        help="Run FaceAligner inside DataLoader for raw unaligned local images.",
    )
    parser.add_argument(
        "--balanced-sampling",
        action="store_true",
        help="Use WeightedRandomSampler for class-balanced sampling.",
    )
    parser.add_argument(
        "--max-train-samples",
        type=int,
        default=0,
        help="Optional cap on training samples per epoch (0 uses all available).",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        default="checkpoints/guard_best.pth",
        help="Output checkpoint path (checkpoints/guard_best.pth is always updated for best model).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def _configure_augmentations(args: argparse.Namespace) -> AugmentationPipeline:
    aug_cfg = copy.deepcopy(default_config.augmentation)
    q_min = max(30, min(100, int(args.jpeg_quality_min)))
    q_max = max(q_min, min(100, int(args.jpeg_quality_max)))
    aug_cfg.jpeg_quality_range = (q_min, q_max)
    aug_cfg.jpeg_compression_prob = 0.60
    aug_cfg.blur_prob = float(args.blur_prob)
    aug_cfg.noise_prob = float(args.noise_prob)
    aug_cfg.horizontal_flip_prob = 0.50
    return AugmentationPipeline(mode="train", config=aug_cfg, target_size=default_config.spatial.image_size)


def _scan_split_dir(dir_path: Path) -> List[Tuple[Path, int]]:
    valid_extensions = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    samples: List[Tuple[Path, int]] = []
    real_dir = dir_path / "real"
    fake_dir = dir_path / "fake"
    if real_dir.is_dir():
        for p in sorted(real_dir.rglob("*")):
            if p.is_file() and p.suffix.lower() in valid_extensions:
                samples.append((p, 0))
    if fake_dir.is_dir():
        for p in sorted(fake_dir.rglob("*")):
            if p.is_file() and p.suffix.lower() in valid_extensions:
                samples.append((p, 1))
    return samples


def _build_dataloaders(
    args: argparse.Namespace,
    num_workers: int,
    train_aug: AugmentationPipeline,
) -> Tuple[DataLoader, DataLoader, int, int]:
    real_count = 0
    fake_count = 0
    target_size = default_config.spatial.image_size

    if args.data_backend == "db_stream":
        train_manifest = DatabaseManifestLoader(
            split="train",
            source_datasets=args.source_datasets,
            generator_family=args.generator_family,
        )
        val_manifest = DatabaseManifestLoader(
            split="val",
            source_datasets=args.source_datasets,
            generator_family=args.generator_family,
        )
        if len(train_manifest) == 0:
            raise RuntimeError(
                "No DatasetImage rows for split='train'. Run scripts/prepare_large_dataset.py first or use --data-backend local."
            )
        if len(val_manifest) == 0:
            train_manifest, val_manifest = train_manifest.stratified_split(
                val_fraction=args.val_split, seed=args.seed
            )

        all_labels = train_manifest.labels + val_manifest.labels
        real_count = sum(1 for lbl in all_labels if lbl == 0)
        fake_count = sum(1 for lbl in all_labels if lbl == 1)

        train_dataset = GuardDataset(
            manifest=train_manifest,
            mode="train",
            enable_face_align=False,
            target_size=target_size,
            cache_dir=args.cache_dir,
        )
        train_dataset.augmentation = train_aug
        val_dataset = GuardDataset(
            manifest=val_manifest,
            mode="val",
            enable_face_align=False,
            target_size=target_size,
            cache_dir=args.cache_dir,
        )
        sampler = train_manifest.build_weighted_sampler() if args.balanced_sampling else None

    elif args.data_backend == "webdataset":
        train_dataset = GuardWebDataset.from_storage(
            split="train",
            shards_prefix=args.shards_prefix,
            mode="train",
            target_size=target_size,
        )
        train_dataset.augmentation = train_aug
        try:
            val_dataset = GuardWebDataset.from_storage(
                split="val",
                shards_prefix=args.shards_prefix,
                mode="val",
                target_size=target_size,
            )
        except FileNotFoundError:
            val_dataset = GuardWebDataset.from_storage(
                split="train",
                shards_prefix=args.shards_prefix,
                mode="val",
                target_size=target_size,
            )
        sampler = None

    else:
        train_dir = Path(args.data_dir)
        if not train_dir.is_absolute():
            train_dir = PROJECT_ROOT / train_dir
        val_dir = Path(args.val_dir)
        if not val_dir.is_absolute():
            val_dir = PROJECT_ROOT / val_dir

        train_samples = _scan_split_dir(train_dir)
        val_samples = _scan_split_dir(val_dir) if val_dir.is_dir() else []

        if not train_samples:
            raise RuntimeError(
                f"No images found in {train_dir}/{{real,fake}}. Run scripts/prepare_large_dataset.py first."
            )

        if len(val_samples) < 2:
            rng = random.Random(args.seed)
            rng.shuffle(train_samples)
            n_val = max(4, int(len(train_samples) * args.val_split))
            val_samples = train_samples[:n_val]
            train_samples = train_samples[n_val:]

        if args.max_train_samples and len(train_samples) > args.max_train_samples:
            real_s = [s for s in train_samples if s[1] == 0]
            fake_s = [s for s in train_samples if s[1] == 1]
            rng = random.Random(args.seed)
            rng.shuffle(real_s)
            rng.shuffle(fake_s)
            half = max(1, args.max_train_samples // 2)
            train_samples = real_s[:half] + fake_s[:half]
            rng.shuffle(train_samples)

        real_count = sum(1 for _, l in (train_samples + val_samples) if l == 0)
        fake_count = sum(1 for _, l in (train_samples + val_samples) if l == 1)

        train_dataset = GuardDataset(
            samples=train_samples,
            mode="train",
            enable_face_align=args.runtime_face_align,
            target_size=target_size,
        )
        train_dataset.augmentation = train_aug
        val_dataset = GuardDataset(
            samples=val_samples,
            mode="val",
            enable_face_align=args.runtime_face_align,
            target_size=target_size,
        )
        sampler = None

    train_bs = min(args.batch_size, max(1, len(train_dataset)))
    val_bs = min(args.batch_size, max(1, len(val_dataset)))
    train_loader = create_dataloader(
        dataset=train_dataset,
        batch_size=train_bs,
        shuffle=(sampler is None),
        num_workers=num_workers,
        sampler=sampler,
        drop_last=False,
    )
    val_loader = create_dataloader(
        dataset=val_dataset,
        batch_size=val_bs,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False,
    )
    return train_loader, val_loader, real_count, fake_count


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    use_amp: bool,
    device: torch.device,
    epoch: int,
    total_epochs: int,
    grad_accum_steps: int,
) -> Tuple[float, float]:
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    accum = max(1, int(grad_accum_steps))

    optimizer.zero_grad(set_to_none=True)
    pbar = tqdm(loader, desc=f"Epoch {epoch:02d}/{total_epochs:02d} [Train]", leave=False)

    for step_idx, batch in enumerate(pbar, start=1):
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=use_amp):
            outputs = model(images)
            logits = outputs["logits"]
            raw_loss = criterion(logits, labels)
            scaled_loss = raw_loss / float(accum)

        scaler.scale(scaled_loss).backward()

        should_step = (step_idx % accum == 0) or (step_idx == len(loader))
        if should_step:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=default_config.training.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        bs = images.size(0)
        running_loss += float(raw_loss.item()) * bs
        probs = torch.sigmoid(logits.detach().float())
        preds = (probs >= 0.50).float()
        correct += int((preds == labels).sum().item())
        total += bs

        pbar.set_postfix(
            {
                "Loss": f"{running_loss / max(1, total):.4f}",
                "Acc": f"{(correct / max(1, total)) * 100.0:.1f}%",
            }
        )

    return running_loss / max(1, total), (correct / max(1, total)) * 100.0


@torch.no_grad()
def evaluate_validation(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    use_amp: bool,
    device: torch.device,
    epoch: int,
    total_epochs: int,
) -> Dict[str, float]:
    model.eval()
    running_loss = 0.0
    total = 0
    all_labels: List[np.ndarray] = []
    all_probs: List[np.ndarray] = []

    pbar = tqdm(loader, desc=f"Epoch {epoch:02d}/{total_epochs:02d} [Val]  ", leave=False)
    for batch in pbar:
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=use_amp):
            outputs = model(images)
            logits = outputs["logits"]
            probs = outputs["probabilities"]
            loss = criterion(logits, labels)

        bs = images.size(0)
        running_loss += float(loss.item()) * bs
        total += bs
        all_labels.append(labels.detach().cpu().numpy())
        all_probs.append(probs.detach().float().cpu().numpy())

    y_true = np.vstack(all_labels).flatten()
    y_scores = np.vstack(all_probs).flatten()
    metrics = evaluate_predictions(y_true, y_scores)
    metrics["val_loss"] = running_loss / max(1, total)
    return metrics


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    print_device_summary()
    device = get_device()
    has_cuda = device.type == "cuda"
    use_amp = bool(args.amp and has_cuda)
    num_workers = resolve_num_workers(args.num_workers, has_cuda=has_cuda)

    app_logger.info(
        f"Training configuration: device={device}, amp={use_amp}, num_workers={num_workers}, "
        f"batch_size={args.batch_size}, grad_accum={args.grad_accum_steps}, "
        f"jpeg_range=({args.jpeg_quality_min}, {args.jpeg_quality_max}), monitor={args.monitor_metric}"
    )

    train_aug = _configure_augmentations(args)
    train_loader, val_loader, real_count, fake_count = _build_dataloaders(args, num_workers, train_aug)
    app_logger.info(
        f"DataLoaders ready: train_batches={len(train_loader)}, val_batches={len(val_loader)}, "
        f"real={real_count}, fake={fake_count}."
    )

    model = GUARDModel(config=default_config).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    warmup = max(0, int(args.warmup_epochs))
    min_lr_ratio = max(1e-4, float(args.min_lr) / max(float(args.lr), 1e-12))

    def lr_lambda(epoch_idx: int) -> float:
        if warmup > 0 and epoch_idx < warmup:
            return float(epoch_idx + 1) / float(warmup)
        denom = float(max(1, args.epochs - warmup))
        progress = min(1.0, float(epoch_idx - warmup) / denom)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    output_file = Path(args.output_path)
    if not output_file.is_absolute():
        output_file = PROJECT_ROOT / output_file
    output_file.parent.mkdir(parents=True, exist_ok=True)
    best_file = output_file.parent / "guard_best.pth"

    best_score = -1.0
    best_metrics: Dict[str, float] = {}
    epochs_without_improvement = 0
    patience = int(args.early_stopping_patience)

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            use_amp=use_amp,
            device=device,
            epoch=epoch,
            total_epochs=args.epochs,
            grad_accum_steps=args.grad_accum_steps,
        )

        val_metrics = evaluate_validation(
            model=model,
            loader=val_loader,
            criterion=criterion,
            use_amp=use_amp,
            device=device,
            epoch=epoch,
            total_epochs=args.epochs,
        )
        scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]

        val_loss = val_metrics.get("val_loss", 0.0)
        val_acc = val_metrics.get("accuracy", 0.0) * 100.0
        val_auc = val_metrics.get("auc_roc", 0.0)
        val_f1 = val_metrics.get("f1_score", 0.0)
        val_eer = val_metrics.get("eer", 0.0)
        monitored = val_metrics.get(args.monitor_metric, 0.0)

        is_best = monitored > best_score
        if is_best:
            best_score = monitored
            best_metrics = dict(val_metrics)
            epochs_without_improvement = 0
            payload = {
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "loss": train_loss,
                "accuracy": train_acc,
                "val_loss": val_loss,
                "val_accuracy": val_acc,
                "metrics": val_metrics,
                "sample_counts": {"real": real_count, "fake": fake_count},
            }
            torch.save(payload, output_file)
            if best_file.resolve() != output_file.resolve():
                torch.save(payload, best_file)
        else:
            epochs_without_improvement += 1

        marker = " [BEST]" if is_best else ""
        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.1f}% | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.1f}% AUC: {val_auc:.4f} F1: {val_f1:.4f} EER: {val_eer:.4f} | "
            f"LR: {current_lr:.2e}{marker}"
        )

        if patience > 0 and epochs_without_improvement >= patience:
            print(
                f"[*] Early stopping triggered after {epoch} epochs "
                f"(no {args.monitor_metric} improvement for {patience} epochs)."
            )
            break

    print("\n" + "=" * 80)
    print(f"[SUCCESS] Training complete. Best {args.monitor_metric}: {best_score:.4f}")
    if best_metrics:
        print(
            f"[+] Best Val Metrics -> Acc: {best_metrics.get('accuracy', 0.0)*100:.2f}%, "
            f"AUC-ROC: {best_metrics.get('auc_roc', 0.0):.4f}, "
            f"F1: {best_metrics.get('f1_score', 0.0):.4f}, "
            f"EER: {best_metrics.get('eer', 0.0):.4f}"
        )
    print(f"[+] Best checkpoint saved at: {best_file.resolve()}")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
