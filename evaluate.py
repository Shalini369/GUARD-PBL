# ==============================================================================
# File: evaluate.py
# Description: Command-Line Evaluation Protocol Entry Point for GUARD.
#
# Protocols:
#   1. In-Distribution Evaluation (split='test').
#   2. Cross-Dataset Generalization (split='benchmark' across FF++, Celeb-DF, DFDC).
#   3. Degradation Sweeps (JPEG compression 90-30, Gaussian blur, downscaling).
#
# Streams pre-aligned images directly from PostgreSQL + S3/MinIO (db_stream)
# and writes structured benchmark results to EvaluationMetric.
# ==============================================================================

import argparse
import sys
from pathlib import Path

from configs.config import default_config
from src.data.dataset import (
    DEFAULT_EPOCH_CACHE_DIR,
    DatabaseManifestLoader,
    GuardDataset,
    create_dataloader,
)
from src.engine.evaluator import GUARDEvaluator
from src.models.guard_model import GUARDModel
from src.utils.device import get_device, print_device_summary
from src.utils.logger import app_logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="GUARD: Standardized Evaluation and Robustness Benchmark Protocol",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="in_distribution",
        choices=["in_distribution", "cross_dataset", "degradation_sweep"],
        help="Evaluation protocol mode to execute.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/guard_best.pth",
        help="Path to saved model checkpoint weights (.pth).",
    )
    parser.add_argument(
        "--data-backend",
        type=str,
        default="db_stream",
        choices=["db_stream", "local"],
        help="Stream pre-aligned images from DatasetImage/S3 or legacy local folders.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default=None,
        help="DatasetImage split filter (defaults to 'test', or 'benchmark' for cross_dataset).",
    )
    parser.add_argument(
        "--source-datasets",
        nargs="+",
        default=None,
        help="Optional source_dataset filter (e.g., FF++ Celeb-DF DFDC).",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=DEFAULT_EPOCH_CACHE_DIR,
        help="Local disk LRU cache directory for S3/MinIO streaming.",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/processed/test",
        help="Local evaluation directory (used only when --data-backend local).",
    )
    parser.add_argument(
        "--benchmarks-dir",
        type=str,
        default="data/benchmarks",
        help="Local benchmarks directory (used only when --data-backend local).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Batch size for evaluation.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="PyTorch DataLoader worker count.",
    )
    parser.add_argument(
        "--output-report",
        type=str,
        default=None,
        help="Optional JSON report path in addition to EvaluationMetric DB persistence.",
    )
    return parser.parse_args()


def _build_db_dataset(split: str, source_datasets, cache_dir: str) -> GuardDataset:
    manifest = DatabaseManifestLoader(split=split, source_datasets=source_datasets)
    if len(manifest) == 0:
        app_logger.warning(
            f"No DatasetImage rows found for split='{split}' (sources={source_datasets}). "
            "Run 'python scripts/migrate_local_data.py' first."
        )
        sys.exit(0)
    return GuardDataset(
        manifest=manifest,
        mode="test",
        enable_face_align=False,
        target_size=(380, 380),
        cache_dir=cache_dir,
    )


def main() -> None:
    args = parse_args()
    print_device_summary()
    device = get_device()

    model = GUARDModel()
    evaluator = GUARDEvaluator(
        model=model,
        checkpoint_path=args.checkpoint,
        device=device,
    )

    dataset_label = ",".join(args.source_datasets) if args.source_datasets else "all_sources"

    if args.mode == "in_distribution":
        if args.data_backend == "db_stream":
            target_split = args.split or "test"
            dataset = _build_db_dataset(target_split, args.source_datasets, args.cache_dir)
            dataset_label = f"{dataset_label}:{target_split}"
        else:
            data_path = Path(args.data_dir)
            if not data_path.exists():
                app_logger.warning(f"Evaluation dataset directory not found: {data_path}")
                sys.exit(0)
            dataset = GuardDataset(data_dir=data_path, mode="test", target_size=(380, 380))
            if len(dataset) == 0:
                app_logger.warning(f"No valid images discovered in: {data_path}")
                sys.exit(0)
            dataset_label = data_path.name

        loader = create_dataloader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            drop_last=False,
        )
        results = evaluator.evaluate_dataloader(loader, dataset_name=dataset_label)
        evaluator.persist_metrics_to_db(
            mode="in_distribution",
            report_data=results,
            dataset_name=dataset_label,
            input_params=vars(args),
        )

    elif args.mode == "cross_dataset":
        if args.data_backend == "db_stream":
            target_split = args.split or "benchmark"
            results = evaluator.run_db_cross_dataset_evaluation(
                split=target_split,
                source_datasets=args.source_datasets,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                cache_dir=args.cache_dir,
            )
            if not results:
                app_logger.warning(f"No benchmark datasets found in DatasetImage for split='{target_split}'.")
                sys.exit(0)
        else:
            bench_path = Path(args.benchmarks_dir)
            benchmarks = {
                "FaceForensics++": bench_path / "FaceForensics++",
                "Celeb-DF-v2": bench_path / "Celeb-DF-v2",
                "DFDC": bench_path / "DFDC",
                "DiffusionForensics": bench_path / "DiffusionForensics",
            }
            results = evaluator.run_cross_dataset_evaluation(
                benchmarks, batch_size=args.batch_size, num_workers=args.num_workers
            )

        evaluator.persist_metrics_to_db(
            mode="cross_dataset",
            report_data=results,
            dataset_name=dataset_label,
            input_params=vars(args),
        )

    elif args.mode == "degradation_sweep":
        if args.data_backend == "db_stream":
            target_split = args.split or "test"
            dataset = _build_db_dataset(target_split, args.source_datasets, args.cache_dir)
            dataset_label = f"{dataset_label}:{target_split}"
        else:
            data_path = Path(args.data_dir)
            if not data_path.exists():
                app_logger.warning(f"Dataset path for degradation sweep not found: {data_path}")
                sys.exit(0)
            dataset = GuardDataset(data_dir=data_path, mode="test", target_size=(380, 380))
            if len(dataset) == 0:
                app_logger.warning(f"No images found for sweep in: {data_path}")
                sys.exit(0)
            dataset_label = data_path.name

        results = evaluator.run_degradation_sweep(
            dataset,
            downscale_scales=[0.75, 0.5],
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )
        evaluator.persist_metrics_to_db(
            mode="degradation_sweep",
            report_data=results,
            dataset_name=dataset_label,
            input_params=vars(args),
        )

    if args.output_report:
        evaluator.save_report(results, Path(args.output_report))


if __name__ == "__main__":
    main()
