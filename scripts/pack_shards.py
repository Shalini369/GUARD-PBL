# ==============================================================================
# File: scripts/pack_shards.py
# Description: Exports PostgreSQL/SQLite DatasetImage splits into sequential
#              WebDataset .tar shards (shards/{split}/shard-{000000..}.tar)
#              containing {sha256}.jpg and {sha256}.json metadata, uploaded to
#              S3/MinIO (or local fallback storage).
#
# Usage:
#   python scripts/pack_shards.py --split train --samples-per-shard 1000
#   python scripts/pack_shards.py --split train --source-datasets FF++ Celeb-DF
# ==============================================================================

import argparse
import io
import json
import sys
import tarfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import DatabaseManifestLoader
from src.db.storage import StorageClient, get_storage_client
from src.utils.logger import app_logger


def _write_tar_shard(
    storage: StorageClient,
    shard_key: str,
    items: List[tuple],
) -> str:
    """Serialize (sha256, img_bytes, meta_dict) items into an in-memory .tar and upload."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for sha256, img_bytes, meta in items:
            jpg_info = tarfile.TarInfo(name=f"{sha256}.jpg")
            jpg_info.size = len(img_bytes)
            tar.addfile(jpg_info, io.BytesIO(img_bytes))

            meta_bytes = json.dumps(meta).encode("utf-8")
            json_info = tarfile.TarInfo(name=f"{sha256}.json")
            json_info.size = len(meta_bytes)
            tar.addfile(json_info, io.BytesIO(meta_bytes))

    return storage.save_bytes(shard_key, buf.getvalue(), "application/x-tar")


def pack_dataset_shards(
    split: str = "train",
    source_datasets: Optional[Sequence[str]] = None,
    generator_family: Optional[str] = None,
    samples_per_shard: int = 1000,
    shards_prefix: str = "shards",
) -> Dict[str, Any]:
    """
    Stream pre-aligned images from StorageClient for the requested DatasetImage split
    and upload sequential WebDataset .tar shards to S3/MinIO or local storage.
    """
    manifest = DatabaseManifestLoader(
        split=split,
        source_datasets=source_datasets,
        generator_family=generator_family,
    )
    storage = get_storage_client()

    if len(manifest) == 0:
        app_logger.warning(f"No DatasetImage rows found for split='{split}'.")
        return {"split": split, "shards_created": 0, "samples_packed": 0, "shard_keys": []}

    shard_idx = 0
    packed_total = 0
    missing_objects = 0
    shard_keys: List[str] = []
    current_items: List[tuple] = []

    prefix = f"{shards_prefix.strip('/')}/{split.strip('/')}"

    for rec in manifest.records:
        key = rec.preferred_key
        img_bytes = storage.load_bytes(key)
        if img_bytes is None and rec.raw_storage_key and rec.raw_storage_key != key:
            img_bytes = storage.load_bytes(rec.raw_storage_key)

        if img_bytes is None:
            missing_objects += 1
            app_logger.warning(f"Missing storage object for record {rec.id}: {key}")
            continue

        meta = {
            "id": rec.id,
            "sha256_hash": rec.sha256_hash,
            "label": rec.label,
            "binary_label": rec.binary_label,
            "source_dataset": rec.source_dataset,
            "split": rec.split,
            "face_detected": rec.face_detected,
        }
        current_items.append((rec.sha256_hash, img_bytes, meta))
        packed_total += 1

        if len(current_items) >= samples_per_shard:
            shard_key = f"{prefix}/shard-{shard_idx:06d}.tar"
            _write_tar_shard(storage, shard_key, current_items)
            shard_keys.append(shard_key)
            shard_idx += 1
            current_items.clear()

    if current_items:
        shard_key = f"{prefix}/shard-{shard_idx:06d}.tar"
        _write_tar_shard(storage, shard_key, current_items)
        shard_keys.append(shard_key)

    summary = {
        "split": split,
        "shards_created": len(shard_keys),
        "samples_packed": packed_total,
        "missing_objects": missing_objects,
        "shard_keys": shard_keys,
        "storage_backend": storage.backend_name,
    }
    app_logger.info(f"Packed WebDataset shards: {summary}")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pack GUARD PostgreSQL DatasetImage splits into WebDataset .tar shards."
    )
    parser.add_argument("--split", type=str, default="train", help="Dataset split to pack.")
    parser.add_argument(
        "--source-datasets",
        nargs="+",
        default=None,
        help="Optional list of source_dataset filters (e.g., FF++ Celeb-DF).",
    )
    parser.add_argument(
        "--generator-family",
        type=str,
        default=None,
        help="Optional generator_family filter.",
    )
    parser.add_argument(
        "--samples-per-shard",
        type=int,
        default=1000,
        help="Maximum number of samples per .tar shard.",
    )
    parser.add_argument(
        "--shards-prefix",
        type=str,
        default="shards",
        help="Storage key prefix for output shards.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pack_dataset_shards(
        split=args.split,
        source_datasets=args.source_datasets,
        generator_family=args.generator_family,
        samples_per_shard=args.samples_per_shard,
        shards_prefix=args.shards_prefix,
    )


if __name__ == "__main__":
    main()
