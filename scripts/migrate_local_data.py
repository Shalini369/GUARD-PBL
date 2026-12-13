# ==============================================================================
# File: scripts/migrate_local_data.py
# Description: CLI tool to migrate local datasets (data/processed, data/benchmarks,
#              data/train) into S3/MinIO (or local /static fallback) with
#              SHA-256 + perceptual hash deduplication, FaceAligner cropping,
#              and SQLAlchemy ON CONFLICT DO NOTHING bulk inserts.
#
# Usage:
#   python scripts/migrate_local_data.py
#   python scripts/migrate_local_data.py --dirs data/processed data/benchmarks --batch-size 50
# ==============================================================================

import argparse
import hashlib
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.db.cache import compute_phash
from src.db.database import SessionLocal, init_db
from src.db.models import DatasetImage
from src.db.storage import (
    StorageClient,
    build_dataset_aligned_key,
    build_dataset_raw_key,
    get_storage_client,
)
from src.inference_onnx import encode_rgb_jpg
from src.preprocessing.face_aligner import FaceAligner
from src.utils.logger import app_logger

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def infer_provenance(file_path: Path, root_dir: Path, default_source: str = "custom") -> Tuple[str, str, str, str]:
    """
    Infer (source_dataset, split, label, generator_family) from directory layout.
    """
    rel_parts = [p.lower() for p in file_path.relative_to(root_dir).parts]
    all_parts = [p.lower() for p in file_path.parts]

    # Source dataset
    joined = str(file_path).lower()
    if "faceforensics" in joined or "ff++" in joined:
        source_dataset = "FF++"
    elif "celeb-df" in joined or "celebdf" in joined:
        source_dataset = "Celeb-DF"
    elif "dfdc" in joined:
        source_dataset = "DFDC"
    else:
        source_dataset = default_source

    # Split
    if "benchmark" in all_parts or "benchmarks" in all_parts:
        split = "benchmark"
    elif "val" in all_parts or "valid" in all_parts or "validation" in all_parts:
        split = "val"
    elif "test" in all_parts:
        split = "test"
    else:
        split = "train"

    # Label & generator family
    is_ai = any(k in rel_parts for k in ("fake", "ai", "manipulated", "synthetic", "gan", "diffusion"))
    label = "ai" if is_ai else "real"
    if "gan" in rel_parts:
        gen_family = "gan"
    elif "diffusion" in rel_parts:
        gen_family = "diffusion"
    else:
        gen_family = "deepfake" if is_ai else "camera"

    return source_dataset, split, label, gen_family


def bulk_insert_ignore_conflicts(db: Any, rows: List[Dict[str, Any]]) -> int:
    """
    Bulk-insert DatasetImage rows using SQLAlchemy insert().on_conflict_do_nothing().
    """
    if not rows:
        return 0
    dialect = db.bind.dialect.name if db.bind is not None else "sqlite"
    if dialect == "postgresql":
        from sqlalchemy.dialects.postgresql import insert as pg_insert

        stmt = pg_insert(DatasetImage).values(rows).on_conflict_do_nothing(
            index_elements=["sha256_hash"]
        )
    else:
        from sqlalchemy.dialects.sqlite import insert as sqlite_insert

        stmt = sqlite_insert(DatasetImage).values(rows).on_conflict_do_nothing(
            index_elements=["sha256_hash"]
        )
    result = db.execute(stmt)
    db.commit()
    return int(result.rowcount or 0) if result.rowcount is not None and result.rowcount >= 0 else len(rows)


def migrate_directories(
    target_dirs: List[Path],
    default_source_dataset: str = "custom",
    batch_size: int = 50,
    dry_run: bool = False,
) -> Dict[str, int]:
    """
    Scan target directories, deduplicate via SHA-256 and pHash, run FaceAligner,
    upload raw & aligned JPEG crops to storage, and bulk-insert into dataset_images.
    """
    init_db()
    storage: StorageClient = get_storage_client()
    aligner = FaceAligner()
    db = SessionLocal()

    stats = {
        "discovered": 0,
        "inserted": 0,
        "skipped_duplicates": 0,
        "faces_detected": 0,
        "failed": 0,
    }

    try:
        known_sha256: Set[str] = {r[0] for r in db.query(DatasetImage.sha256_hash).all()}
        known_phash: Set[str] = {r[0] for r in db.query(DatasetImage.phash).all() if r[0]}
        pending_rows: List[Dict[str, Any]] = []

        for raw_dir in target_dirs:
            dir_path = raw_dir if raw_dir.is_absolute() else (PROJECT_ROOT / raw_dir)
            if not dir_path.is_dir():
                app_logger.info(f"Skipping absent directory: {dir_path}")
                continue

            image_files = sorted(
                p for p in dir_path.rglob("*") if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS
            )
            app_logger.info(f"Scanning {dir_path}: found {len(image_files)} image(s).")

            for file_path in image_files:
                stats["discovered"] += 1
                try:
                    raw_bytes = file_path.read_bytes()
                    sha256_hash = hashlib.sha256(raw_bytes).hexdigest()
                    if sha256_hash in known_sha256:
                        stats["skipped_duplicates"] += 1
                        continue

                    with Image.open(file_path) as pil_img:
                        rgb_pil = pil_img.convert("RGB")
                        phash = compute_phash(rgb_pil)
                        if phash in known_phash:
                            stats["skipped_duplicates"] += 1
                            continue
                        rgb_image = np.array(rgb_pil)

                    h, w = rgb_image.shape[:2]
                    proc = aligner.process(rgb_image)
                    aligned_rgb = proc["aligned_image"]
                    has_face = bool(proc["face_detected"])
                    if has_face:
                        stats["faces_detected"] += 1

                    source_dataset, split, label, gen_family = infer_provenance(
                        file_path, dir_path, default_source=default_source_dataset
                    )
                    raw_key = build_dataset_raw_key(source_dataset, split, label, sha256_hash, ext="jpg")
                    aligned_key = build_dataset_aligned_key(source_dataset, split, label, sha256_hash, ext="jpg")

                    if not dry_run:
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
                            "source_dataset": source_dataset,
                            "split": split,
                            "filename": file_path.name,
                            "width": int(w),
                            "height": int(h),
                            "face_detected": has_face,
                            "created_at": datetime.now(timezone.utc),
                        }
                    )
                    known_sha256.add(sha256_hash)
                    known_phash.add(phash)

                    if not dry_run and len(pending_rows) >= batch_size:
                        stats["inserted"] += bulk_insert_ignore_conflicts(db, pending_rows)
                        pending_rows.clear()
                except Exception as exc:
                    stats["failed"] += 1
                    app_logger.warning(f"Failed migrating '{file_path}': {exc}")

        if pending_rows:
            if dry_run:
                stats["inserted"] += len(pending_rows)
            else:
                stats["inserted"] += bulk_insert_ignore_conflicts(db, pending_rows)
    finally:
        db.close()

    app_logger.info(f"Local dataset migration complete: {stats}")
    return stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Migrate local GUARD datasets into S3/MinIO and PostgreSQL/SQLite."
    )
    parser.add_argument(
        "--dirs",
        nargs="+",
        type=Path,
        default=[Path("data/processed"), Path("data/benchmarks"), Path("data/train")],
        help="Dataset directories to scan and migrate.",
    )
    parser.add_argument(
        "--source-dataset",
        type=str,
        default="custom",
        help="Default source_dataset provenance label when not inferred from path.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=50,
        help="Bulk insert batch size.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Scan and compute hashes without uploading or writing to the database.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    migrate_directories(
        target_dirs=args.dirs,
        default_source_dataset=args.source_dataset,
        batch_size=args.batch_size,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
