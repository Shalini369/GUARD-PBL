# ==============================================================================
# File: scripts/prepare_large_dataset.py
# Description: Automated, resumable, multi-generator forensic dataset ingestion
#              and hygiene pipeline for GUARD.
#
# Combines open-access (non-gated) Hugging Face benchmarks spanning:
#   - Real photography & faces: CelebA-HQ, Tiny-GenImage (Real), Hemg Real
#   - Modern Diffusion & Proprietary AI: Flux.1-dev, SDXL, SD1.4/1.5, Midjourney,
#     DALL-E 3, ADM, GLIDE, VQDM, Wukong
#   - GANs & Facial Deepfakes: FaceSwap, Deepfake-and-Real-Images, BigGAN
#   - Optional local benchmarks (--local-ffpp-dir, --local-genimage-dir, etc.)
#
# Enforces SHA-256 + perceptual hash (pHash) deduplication across splits,
# archives legacy bootstrap_* samples, applies FaceAligner on portraits and
# aspect-safe center-cropping on non-face scenes, partitions into deterministic
# 80/10/10 (train/val/test) splits, and optionally syncs metadata to DatasetImage.
#
# Usage:
#   python scripts/prepare_large_dataset.py --quick-test --apply-face-align
#   python scripts/prepare_large_dataset.py --samples-per-class 10000 --apply-face-align
# ==============================================================================

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import cv2
import imagehash
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image, ImageOps
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import default_config
from src.db.cache import compute_phash
from src.db.database import SessionLocal, init_db
from src.db.models import DatasetImage
from src.db.storage import build_dataset_aligned_key, build_dataset_raw_key, get_storage_client
from src.inference_onnx import encode_rgb_jpg
from src.preprocessing.face_aligner import FaceAligner
from src.utils.logger import app_logger

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
DEFAULT_TARGET_SIZE = (380, 380)


@dataclass(frozen=True)
class HFSourceSpec:
    name: str
    repo_id: str
    source_dataset: str
    target_role: str  # "real", "ai", or "mixed"
    default_generator_family: str
    is_face: bool
    weight: float
    shard_order: str = "head"  # "head", "tail", "interleaved"
    image_col: str = "image"
    label_col: Optional[str] = None
    generator_col: Optional[str] = None
    real_label_values: Tuple[Any, ...] = (0, "real", "Real", "RealArt")
    ai_label_values: Tuple[Any, ...] = (1, "fake", "Fake", "ai", "AiArtData")


# Verified open-access (non-gated) Hugging Face sources covering faces, scenes,
# GANs, face-swap deepfakes, SD1.4/1.5/SDXL, Midjourney, Flux.1-dev, and DALL-E 3.
DEFAULT_REAL_SOURCES: Tuple[HFSourceSpec, ...] = (
    HFSourceSpec(
        name="celeba_hq_real",
        repo_id="bitmind/celeb-a-hq",
        source_dataset="CelebA-HQ",
        target_role="real",
        default_generator_family="camera",
        is_face=True,
        weight=0.35,
        shard_order="head",
    ),
    HFSourceSpec(
        name="tiny_genimage_real",
        repo_id="TheKernel01/Tiny-GenImage",
        source_dataset="GenImage-Real",
        target_role="real",
        default_generator_family="camera",
        is_face=False,
        weight=0.40,
        shard_order="head",
        label_col="label",
        generator_col="generator",
        real_label_values=(0, "real"),
        ai_label_values=(1, "fake"),
    ),
    HFSourceSpec(
        name="ffhq_real",
        repo_id="bitmind/ffhq-256",
        source_dataset="FFHQ",
        target_role="real",
        default_generator_family="camera",
        is_face=True,
        weight=0.25,
        shard_order="head",
    ),
)

DEFAULT_AI_SOURCES: Tuple[HFSourceSpec, ...] = (
    HFSourceSpec(
        name="flux_dev_faces",
        repo_id="bitmind/celeb-a-hq___FLUX.1-dev",
        source_dataset="FLUX.1-dev",
        target_role="ai",
        default_generator_family="flux",
        is_face=True,
        weight=0.20,
        shard_order="head",
    ),
    HFSourceSpec(
        name="sdxl_faces",
        repo_id="bitmind/celeb-a-hq___stable-diffusion-xl-base-1.0",
        source_dataset="SDXL-1.0",
        target_role="ai",
        default_generator_family="sdxl",
        is_face=True,
        weight=0.15,
        shard_order="head",
    ),
    HFSourceSpec(
        name="face_swap_deepfakes",
        repo_id="bitmind/face-swap",
        source_dataset="FaceSwap",
        target_role="ai",
        default_generator_family="deepfake",
        is_face=True,
        weight=0.20,
        shard_order="head",
    ),
    HFSourceSpec(
        name="tiny_genimage_ai",
        repo_id="TheKernel01/Tiny-GenImage",
        source_dataset="GenImage",
        target_role="ai",
        default_generator_family="diffusion",
        is_face=False,
        weight=0.30,
        shard_order="head",
        label_col="label",
        generator_col="generator",
        real_label_values=(0, "real"),
        ai_label_values=(1, "fake"),
    ),
    HFSourceSpec(
        name="dalle3_general",
        repo_id="OpenDatasets/dalle-3-dataset",
        source_dataset="DALL-E-3",
        target_role="ai",
        default_generator_family="dalle3",
        is_face=False,
        weight=0.15,
        shard_order="head",
    ),
)

TINY_GENIMAGE_GENERATOR_NAMES = (
    "camera",
    "adm",
    "biggan",
    "glide",
    "midjourney",
    "sd14",
    "sd15",
    "vqdm",
    "wukong",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="GUARD Large-Scale Multi-Generator Forensic Dataset Builder",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "data",
        help="Root data directory where train/val/test splits will be created.",
    )
    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=10000,
        help="Target total images per class (real and fake combined across train/val/test).",
    )
    parser.add_argument(
        "--quick-test",
        action="store_true",
        help="Quick verification mode: overrides --samples-per-class to 1000 per class (2,000 total).",
    )
    parser.add_argument(
        "--apply-face-align",
        action="store_true",
        help="Run FaceAligner on face/deepfake datasets and aspect-safe square crop on scene datasets.",
    )
    parser.add_argument(
        "--phash-threshold",
        type=int,
        default=4,
        help="Maximum Hamming distance on 64-bit pHash considered a near-duplicate across/within splits.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic seed.",
    )
    parser.add_argument(
        "--local-ffpp-dir",
        type=Path,
        default=None,
        help="Optional local FaceForensics++ folder containing real/fake subdirectories.",
    )
    parser.add_argument(
        "--local-genimage-dir",
        type=Path,
        default=None,
        help="Optional local GenImage folder containing 0_real/1_fake or real/fake subdirectories.",
    )
    parser.add_argument(
        "--local-dfdc-dir",
        type=Path,
        default=None,
        help="Optional local DFDC folder containing real/fake subdirectories.",
    )
    parser.add_argument(
        "--local-custom-dir",
        type=Path,
        default=None,
        help="Optional local custom real/fake folder to merge into the dataset.",
    )
    parser.add_argument(
        "--sync-db",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Register generated splits into DatasetImage table and clean archived bootstrap DB rows.",
    )
    parser.add_argument(
        "--hf-cache-dir",
        type=Path,
        default=None,
        help="Optional custom Hugging Face download cache directory.",
    )
    return parser.parse_args()


def sanitize_token(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", value.strip()).strip("_").lower() or "unknown"


def archive_bootstrap_samples(data_root: Path, sync_db: bool = True) -> int:
    """
    Move legacy synthetic bootstrap_* images into data/_archive_bootstrap/ so they
    do not contaminate real-world validation/test metrics.
    """
    archive_root = data_root / "_archive_bootstrap"
    moved = 0
    for split_name in ("train", "val", "test"):
        for label_dir_name in ("real", "fake"):
            src_dir = data_root / split_name / label_dir_name
            if not src_dir.is_dir():
                continue
            for p in list(src_dir.glob("bootstrap_*")):
                if p.is_file():
                    dest_dir = archive_root / split_name / label_dir_name
                    dest_dir.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(p), str(dest_dir / p.name))
                    moved += 1

    if moved > 0:
        app_logger.info(f"Archived {moved} legacy bootstrap_* file(s) to {archive_root}.")

    if sync_db:
        try:
            init_db()
            db = SessionLocal()
            try:
                deleted = (
                    db.query(DatasetImage)
                    .filter(DatasetImage.raw_storage_key.like("%bootstrap_%"))
                    .delete(synchronize_session=False)
                )
                db.commit()
                if deleted:
                    app_logger.info(f"Removed {deleted} legacy bootstrap DatasetImage row(s).")
            finally:
                db.close()
        except Exception as err:
            app_logger.warning(f"Could not clean bootstrap DB rows: {err}")

    return moved


def aspect_safe_crop_and_resize(
    rgb_image: np.ndarray,
    target_size: Tuple[int, int] = DEFAULT_TARGET_SIZE,
) -> np.ndarray:
    """
    Center-crop the largest square from non-face general scenes and resize cleanly
    with bicubic interpolation to preserve geometric proportions without stretching.
    """
    h, w = rgb_image.shape[:2]
    if h <= 0 or w <= 0:
        raise ValueError(f"Invalid image dimensions: {h}x{w}")

    side = min(h, w)
    y0 = (h - side) // 2
    x0 = (w - side) // 2
    square = rgb_image[y0 : y0 + side, x0 : x0 + side]

    target_h, target_w = target_size
    if square.shape[0] != target_h or square.shape[1] != target_w:
        interp = cv2.INTER_AREA if side > target_h else cv2.INTER_CUBIC
        square = cv2.resize(square, (target_w, target_h), interpolation=interp)
    return square


def decode_parquet_image_cell(cell: Any) -> Optional[Image.Image]:
    """Decode HF Parquet image cell (dict with bytes/path or raw bytes) to RGB PIL Image."""
    if cell is None:
        return None
    raw_bytes: Optional[bytes] = None
    if isinstance(cell, dict):
        raw_bytes = cell.get("bytes")
        if raw_bytes is None and cell.get("path") and os.path.isfile(cell["path"]):
            raw_bytes = Path(cell["path"]).read_bytes()
    elif isinstance(cell, (bytes, bytearray, memoryview)):
        raw_bytes = bytes(cell)

    if not raw_bytes:
        return None

    with Image.open(io.BytesIO(raw_bytes)) as img:
        rgb = ImageOps.exif_transpose(img).convert("RGB")
        return rgb.copy()


def _resolve_generator_family(spec: HFSourceSpec, row_dict: Dict[str, Any]) -> str:
    if spec.generator_col and spec.generator_col in row_dict and row_dict[spec.generator_col] is not None:
        val = row_dict[spec.generator_col]
        if spec.repo_id == "TheKernel01/Tiny-GenImage" and isinstance(val, (int, np.integer)):
            idx = int(val)
            if 0 <= idx < len(TINY_GENIMAGE_GENERATOR_NAMES):
                return TINY_GENIMAGE_GENERATOR_NAMES[idx]
        return sanitize_token(str(val))
    return spec.default_generator_family


def _matches_role(spec: HFSourceSpec, row_dict: Dict[str, Any]) -> bool:
    if spec.label_col is None or spec.label_col not in row_dict:
        return True
    raw_lbl = row_dict[spec.label_col]
    if spec.target_role == "real":
        return raw_lbl in spec.real_label_values or str(raw_lbl).lower() in {
            str(v).lower() for v in spec.real_label_values
        }
    return raw_lbl in spec.ai_label_values or str(raw_lbl).lower() in {
        str(v).lower() for v in spec.ai_label_values
    }


def _list_repo_parquet_shards(api: HfApi, spec: HFSourceSpec) -> List[str]:
    info = api.dataset_info(spec.repo_id)
    parquets = sorted(
        f.rfilename
        for f in (info.siblings or [])
        if f.rfilename.endswith(".parquet") and ("train" in f.rfilename or "validation" in f.rfilename or "test" in f.rfilename)
    )
    if not parquets:
        parquets = sorted(f.rfilename for f in (info.siblings or []) if f.rfilename.endswith(".parquet"))
    if spec.shard_order == "tail":
        parquets = list(reversed(parquets))
    return parquets


class HygieneDatasetWriter:
    """
    Deduplicates images across SHA-256 and perceptual hash (pHash), applies optional
    FaceAligner / aspect-safe cropping, and routes samples into deterministic 80/10/10
    (train/val/test) splits cleanly across generator families.
    """

    def __init__(
        self,
        output_root: Path,
        apply_face_align: bool = False,
        phash_threshold: int = 4,
        seed: int = 42,
    ):
        self.output_root = output_root
        self.apply_face_align = apply_face_align
        self.phash_threshold = int(phash_threshold)
        self.aligner = FaceAligner() if apply_face_align else None

        self.manifest_path = self.output_root / ".prepare_manifest.jsonl"
        self.seen_sha256: Set[str] = set()
        self.seen_phash_buckets: Dict[str, List[imagehash.ImageHash]] = defaultdict(list)
        self.seen_phashes_exact: Set[str] = set()

        self.class_counts: Counter = Counter()  # "real" or "ai"
        self.source_counts: Counter = Counter()  # source name -> count
        self.split_group_counters: Counter = Counter()  # (class_dir, generator_family) -> idx
        self.composition: Counter = Counter()  # (split, class_dir, generator_family, source_dataset)
        self.manifest_records: List[Dict[str, Any]] = []

        self._ensure_split_dirs()
        self._load_existing_state(seed=seed)

    def _ensure_split_dirs(self) -> None:
        for split in ("train", "val", "test"):
            for cls in ("real", "fake"):
                (self.output_root / split / cls).mkdir(parents=True, exist_ok=True)

    def _phash_prefix_key(self, phash_obj: imagehash.ImageHash) -> str:
        return str(phash_obj)[:2]

    def _is_near_duplicate(self, phash_obj: imagehash.ImageHash) -> bool:
        h_hex = str(phash_obj)
        if h_hex in self.seen_phashes_exact:
            return True
        if self.phash_threshold <= 0:
            return False
        bucket = self.seen_phash_buckets.get(h_hex[:2], ())
        for existing in bucket:
            if (phash_obj - existing) <= self.phash_threshold:
                return True
        return False

    def _register_hashes(self, sha256_hash: str, phash_obj: imagehash.ImageHash) -> None:
        self.seen_sha256.add(sha256_hash)
        h_hex = str(phash_obj)
        self.seen_phashes_exact.add(h_hex)
        self.seen_phash_buckets[h_hex[:2]].append(phash_obj)

    def _load_existing_state(self, seed: int) -> None:
        del seed
        if self.manifest_path.is_file():
            with open(self.manifest_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    rel_path = rec.get("rel_path")
                    if not rel_path or not (self.output_root / rel_path).is_file():
                        continue
                    sha = rec["sha256_hash"]
                    ph = rec.get("phash")
                    self.seen_sha256.add(sha)
                    if ph:
                        try:
                            ph_obj = imagehash.hex_to_hash(ph)
                            self._register_hashes(sha, ph_obj)
                        except Exception:
                            pass
                    cls_dir = "fake" if rec["label"] == "ai" else "real"
                    gen = rec["generator_family"]
                    src = rec["source_dataset"]
                    split = rec["split"]
                    self.class_counts[rec["label"]] += 1
                    self.source_counts[rec.get("source_name", src)] += 1
                    self.split_group_counters[(cls_dir, gen)] += 1
                    self.composition[(split, cls_dir, gen, src)] += 1
                    self.manifest_records.append(rec)

        # Also scan split folders directly in case manual/untracked images exist
        for split in ("train", "val", "test"):
            for cls_dir in ("real", "fake"):
                label = "ai" if cls_dir == "fake" else "real"
                folder = self.output_root / split / cls_dir
                for p in folder.glob("*"):
                    if not p.is_file() or p.suffix.lower() not in VALID_EXTENSIONS:
                        continue
                    rel_str = p.relative_to(self.output_root).as_posix()
                    if any(r.get("rel_path") == rel_str for r in self.manifest_records):
                        continue
                    raw = p.read_bytes()
                    sha = hashlib.sha256(raw).hexdigest()
                    if sha in self.seen_sha256:
                        continue
                    try:
                        with Image.open(io.BytesIO(raw)) as img:
                            ph_str = compute_phash(img.convert("RGB"))
                        ph_obj = imagehash.hex_to_hash(ph_str)
                        self._register_hashes(sha, ph_obj)
                    except Exception:
                        ph_str = ""
                        self.seen_sha256.add(sha)
                    rec = {
                        "rel_path": rel_str,
                        "sha256_hash": sha,
                        "phash": ph_str,
                        "label": label,
                        "generator_family": "deepfake" if label == "ai" else "camera",
                        "source_dataset": "custom",
                        "source_name": "existing",
                        "split": split,
                        "width": DEFAULT_TARGET_SIZE[1],
                        "height": DEFAULT_TARGET_SIZE[0],
                        "face_detected": False,
                    }
                    self.class_counts[label] += 1
                    self.split_group_counters[(cls_dir, rec["generator_family"])] += 1
                    self.composition[(split, cls_dir, rec["generator_family"], "custom")] += 1
                    self.manifest_records.append(rec)

        if self.manifest_records:
            app_logger.info(
                f"Resumed existing dataset state: {len(self.manifest_records)} samples "
                f"(real={self.class_counts['real']}, ai={self.class_counts['ai']})."
            )

    def _assign_split(self, cls_dir: str, generator_family: str) -> str:
        idx = self.split_group_counters[(cls_dir, generator_family)]
        self.split_group_counters[(cls_dir, generator_family)] = idx + 1
        bucket = idx % 10
        if bucket < 8:
            return "train"
        if bucket == 8:
            return "val"
        return "test"

    def try_ingest_image(
        self,
        pil_image: Image.Image,
        label: str,  # "real" or "ai"
        generator_family: str,
        source_dataset: str,
        source_name: str,
        is_face: bool,
    ) -> bool:
        rgb = ImageOps.exif_transpose(pil_image).convert("RGB")
        if rgb.width < 64 or rgb.height < 64:
            return False

        ph_hex = compute_phash(rgb)
        ph_obj = imagehash.hex_to_hash(ph_hex)
        if self._is_near_duplicate(ph_obj):
            return False

        rgb_arr = np.array(rgb)
        face_detected = False
        if self.apply_face_align and self.aligner is not None and is_face:
            aligned_res = self.aligner.process(rgb_arr)
            processed = aligned_res["aligned_image"]
            face_detected = bool(aligned_res["face_detected"])
        else:
            processed = aspect_safe_crop_and_resize(rgb_arr, DEFAULT_TARGET_SIZE)

        jpg_bytes = encode_rgb_jpg(processed, quality=95)
        sha256_hash = hashlib.sha256(jpg_bytes).hexdigest()
        if sha256_hash in self.seen_sha256:
            return False

        cls_dir = "fake" if label == "ai" else "real"
        split = self._assign_split(cls_dir, generator_family)
        fname = f"{sanitize_token(source_name)}_{sanitize_token(generator_family)}_{sha256_hash[:16]}.jpg"
        dest_path = self.output_root / split / cls_dir / fname
        dest_path.write_bytes(jpg_bytes)

        self._register_hashes(sha256_hash, ph_obj)
        rel_path = dest_path.relative_to(self.output_root).as_posix()
        rec = {
            "rel_path": rel_path,
            "sha256_hash": sha256_hash,
            "phash": ph_hex,
            "label": label,
            "generator_family": generator_family,
            "source_dataset": source_dataset,
            "source_name": source_name,
            "split": split,
            "width": int(processed.shape[1]),
            "height": int(processed.shape[0]),
            "face_detected": face_detected,
        }
        with open(self.manifest_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

        self.class_counts[label] += 1
        self.source_counts[source_name] += 1
        self.composition[(split, cls_dir, generator_family, source_dataset)] += 1
        self.manifest_records.append(rec)
        return True


def ingest_hf_source(
    api: HfApi,
    spec: HFSourceSpec,
    writer: HygieneDatasetWriter,
    target_source_total: int,
    class_limit: int,
    hf_cache_dir: Optional[Path] = None,
) -> int:
    """Download and extract Parquet shards incrementally until source or class quota is reached."""
    already = writer.source_counts[spec.name]
    if already >= target_source_total or writer.class_counts[spec.target_role] >= class_limit:
        app_logger.info(
            f"Skipping HF source '{spec.name}' (already={already}/{target_source_total}, "
            f"class={writer.class_counts[spec.target_role]}/{class_limit})."
        )
        return 0

    try:
        shards = _list_repo_parquet_shards(api, spec)
    except Exception as err:
        app_logger.warning(f"Failed listing shards for {spec.repo_id}: {err}")
        return 0

    if not shards:
        app_logger.warning(f"No Parquet shards found for {spec.repo_id}; skipping.")
        return 0

    added = 0
    needed_from_source = target_source_total - already
    pbar = tqdm(total=needed_from_source, desc=f"HF [{spec.name}]", unit="img")

    for shard_file in shards:
        if writer.source_counts[spec.name] >= target_source_total or writer.class_counts[spec.target_role] >= class_limit:
            break

        try:
            local_parquet = hf_hub_download(
                repo_id=spec.repo_id,
                filename=shard_file,
                repo_type="dataset",
                cache_dir=str(hf_cache_dir) if hf_cache_dir else None,
            )
        except Exception as err:
            app_logger.warning(f"Failed downloading {spec.repo_id}/{shard_file}: {err}")
            continue

        try:
            pf = pq.ParquetFile(local_parquet)
            cols = [spec.image_col]
            if spec.label_col and spec.label_col in pf.schema_arrow.names:
                cols.append(spec.label_col)
            if spec.generator_col and spec.generator_col in pf.schema_arrow.names:
                cols.append(spec.generator_col)

            for batch in pf.iter_batches(batch_size=128, columns=cols):
                rows = batch.to_pylist()
                for row in rows:
                    if (
                        writer.source_counts[spec.name] >= target_source_total
                        or writer.class_counts[spec.target_role] >= class_limit
                    ):
                        break
                    if not _matches_role(spec, row):
                        continue
                    pil_img = decode_parquet_image_cell(row.get(spec.image_col))
                    if pil_img is None:
                        continue
                    gen_family = _resolve_generator_family(spec, row)
                    if writer.try_ingest_image(
                        pil_image=pil_img,
                        label=spec.target_role,
                        generator_family=gen_family,
                        source_dataset=spec.source_dataset,
                        source_name=spec.name,
                        is_face=spec.is_face,
                    ):
                        added += 1
                        pbar.update(1)
        except Exception as err:
            app_logger.warning(f"Error reading Parquet {local_parquet}: {err}")

    pbar.close()
    return added


def ingest_local_directory(
    dir_path: Optional[Path],
    source_dataset: str,
    writer: HygieneDatasetWriter,
    samples_per_class: int,
    is_face: bool,
) -> int:
    if dir_path is None or not dir_path.is_dir():
        return 0
    files = sorted(p for p in dir_path.rglob("*") if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS)
    added = 0
    for p in tqdm(files, desc=f"Local [{source_dataset}]", unit="img"):
        parts = [part.lower() for part in p.relative_to(dir_path).parts]
        is_ai = any(tok in parts for tok in ("fake", "1_fake", "ai", "manipulated", "deepfake", "diffusion", "gan"))
        label = "ai" if is_ai else "real"
        if writer.class_counts[label] >= samples_per_class:
            continue
        gen_family = "deepfake" if is_ai else "camera"
        if "midjourney" in str(p).lower():
            gen_family = "midjourney"
        elif "flux" in str(p).lower():
            gen_family = "flux"
        elif "sdxl" in str(p).lower() or "stable" in str(p).lower():
            gen_family = "sdxl"
        elif "dalle" in str(p).lower():
            gen_family = "dalle3"
        try:
            with Image.open(p) as img:
                if writer.try_ingest_image(
                    pil_image=img,
                    label=label,
                    generator_family=gen_family,
                    source_dataset=source_dataset,
                    source_name=f"local_{sanitize_token(source_dataset)}",
                    is_face=is_face,
                ):
                    added += 1
        except Exception:
            continue
    return added


def sync_manifest_to_database(data_root: Path, records: List[Dict[str, Any]]) -> int:
    """
    Sync curated DatasetImage metadata into PostgreSQL/SQLite using idempotent upserts
    so scripts/calibrate_model.py and evaluate.py operate on the multi-generator splits.
    """
    if not records:
        return 0
    init_db()
    storage = get_storage_client()
    db = SessionLocal()
    inserted = 0
    try:
        known_hashes = {r[0] for r in db.query(DatasetImage.sha256_hash).all()}
        batch_rows: List[Dict[str, Any]] = []
        for rec in tqdm(records, desc="Syncing DatasetImage DB", unit="row"):
            sha = rec["sha256_hash"]
            if sha in known_hashes:
                continue
            img_path = data_root / rec["rel_path"]
            if not img_path.is_file():
                continue
            raw_bytes = img_path.read_bytes()
            raw_key = build_dataset_raw_key(rec["source_dataset"], rec["split"], rec["label"], sha)
            aligned_key = build_dataset_aligned_key(rec["source_dataset"], rec["split"], rec["label"], sha)
            storage.upload_bytes(raw_key, raw_bytes, content_type="image/jpeg")
            storage.upload_bytes(aligned_key, raw_bytes, content_type="image/jpeg")
            batch_rows.append(
                {
                    "sha256_hash": sha,
                    "phash": rec.get("phash") or None,
                    "raw_storage_key": raw_key,
                    "aligned_storage_key": aligned_key,
                    "label": rec["label"],
                    "generator_family": rec["generator_family"],
                    "source_dataset": rec["source_dataset"],
                    "split": rec["split"],
                    "width": rec.get("width", DEFAULT_TARGET_SIZE[1]),
                    "height": rec.get("height", DEFAULT_TARGET_SIZE[0]),
                    "face_detected": bool(rec.get("face_detected", False)),
                }
            )
            known_hashes.add(sha)

        if batch_rows:
            dialect = db.bind.dialect.name if db.bind is not None else "sqlite"
            for i in range(0, len(batch_rows), 200):
                chunk = batch_rows[i : i + 200]
                if dialect == "postgresql":
                    from sqlalchemy.dialects.postgresql import insert as pg_insert
                    stmt = pg_insert(DatasetImage).values(chunk).on_conflict_do_nothing(
                        index_elements=["sha256_hash"]
                    )
                else:
                    from sqlalchemy.dialects.sqlite import insert as sqlite_insert
                    stmt = sqlite_insert(DatasetImage).values(chunk).on_conflict_do_nothing(
                        index_elements=["sha256_hash"]
                    )
                res = db.execute(stmt)
                db.commit()
                inserted += int(res.rowcount or len(chunk)) if res.rowcount and res.rowcount >= 0 else len(chunk)
    finally:
        db.close()
    return inserted


def print_and_save_summary(data_root: Path, writer: HygieneDatasetWriter, db_inserted: int) -> Dict[str, Any]:
    by_split: Dict[str, Dict[str, int]] = {}
    by_generator: Dict[str, Dict[str, int]] = {}
    by_source: Dict[str, Dict[str, int]] = {}

    for (split, cls_dir, gen, src), count in sorted(writer.composition.items()):
        by_split.setdefault(split, {"real": 0, "fake": 0, "total": 0})
        by_split[split][cls_dir] += count
        by_split[split]["total"] += count

        by_generator.setdefault(gen, {"real": 0, "fake": 0, "total": 0})
        by_generator[gen][cls_dir] += count
        by_generator[gen]["total"] += count

        by_source.setdefault(src, {"real": 0, "fake": 0, "total": 0})
        by_source[src][cls_dir] += count
        by_source[src]["total"] += count

    summary = {
        "total_samples": len(writer.manifest_records),
        "real_total": int(writer.class_counts["real"]),
        "ai_total": int(writer.class_counts["ai"]),
        "db_rows_inserted": db_inserted,
        "by_split": by_split,
        "by_generator_family": by_generator,
        "by_source_dataset": by_source,
    }
    summary_path = data_root / "dataset_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n" + "=" * 78)
    print(" GUARD MULTI-GENERATOR DATASET COMPOSITION SUMMARY")
    print("=" * 78)
    print(f" Total Samples : {summary['total_samples']} (Real={summary['real_total']} | AI={summary['ai_total']})")
    print(f" DB Synced New : {db_inserted}")
    print("\n Split Breakdown:")
    for s, counts in by_split.items():
        print(f"   - {s:<6}: real={counts['real']:>5}, fake={counts['fake']:>5}, total={counts['total']:>5}")
    print("\n Generator Family Breakdown:")
    for g, counts in sorted(by_generator.items(), key=lambda x: -x[1]["total"]):
        print(f"   - {g:<14}: real={counts['real']:>5}, fake={counts['fake']:>5}, total={counts['total']:>5}")
    print("\n Source Dataset Breakdown:")
    for src, counts in sorted(by_source.items(), key=lambda x: -x[1]["total"]):
        print(f"   - {src:<20}: real={counts['real']:>5}, fake={counts['fake']:>5}, total={counts['total']:>5}")
    print(f"\n Summary saved to: {summary_path}")
    print("=" * 78 + "\n")
    return summary


def main() -> None:
    args = parse_args()
    samples_per_class = 1000 if args.quick_test else int(args.samples_per_class)
    data_root = args.output_dir if args.output_dir.is_absolute() else (PROJECT_ROOT / args.output_dir)
    data_root.mkdir(parents=True, exist_ok=True)

    app_logger.info(
        f"Preparing GUARD large-scale dataset: target={samples_per_class}/class "
        f"(quick_test={args.quick_test}, apply_face_align={args.apply_face_align}, output={data_root})."
    )

    archive_bootstrap_samples(data_root, sync_db=args.sync_db)

    writer = HygieneDatasetWriter(
        output_root=data_root,
        apply_face_align=args.apply_face_align,
        phash_threshold=args.phash_threshold,
        seed=args.seed,
    )

    # 1. Ingest optional local benchmarks first
    ingest_local_directory(args.local_ffpp_dir, "FF++", writer, samples_per_class, is_face=True)
    ingest_local_directory(args.local_dfdc_dir, "DFDC", writer, samples_per_class, is_face=True)
    ingest_local_directory(args.local_genimage_dir, "GenImage", writer, samples_per_class, is_face=False)
    ingest_local_directory(args.local_custom_dir, "custom", writer, samples_per_class, is_face=True)

    # 2. Ingest open-access Hugging Face multi-generator benchmarks
    api = HfApi()
    for role_sources, role_name in [(DEFAULT_REAL_SOURCES, "real"), (DEFAULT_AI_SOURCES, "ai")]:
        for idx, spec in enumerate(role_sources):
            if writer.class_counts[role_name] >= samples_per_class:
                break
            quota = max(1, int(round(samples_per_class * spec.weight)))
            if idx == len(role_sources) - 1:
                remaining_for_class = max(0, samples_per_class - writer.class_counts[role_name])
                target_total = writer.source_counts[spec.name] + remaining_for_class
            else:
                target_total = quota
            ingest_hf_source(
                api=api,
                spec=spec,
                writer=writer,
                target_source_total=target_total,
                class_limit=samples_per_class,
                hf_cache_dir=args.hf_cache_dir,
            )

    db_inserted = 0
    if args.sync_db:
        db_inserted = sync_manifest_to_database(data_root, writer.manifest_records)

    print_and_save_summary(data_root, writer, db_inserted=db_inserted)


if __name__ == "__main__":
    main()
