# ==============================================================================
# File: src/data/dataset.py
# Description: High-throughput PyTorch Dataset & DataLoader abstractions for GUARD.
# Supports:
#   1. DatabaseManifestLoader: Single bulk SQLAlchemy manifest load into PyArrow
#      Table + stratified split & WeightedRandomSampler generation.
#   2. GuardDataset (alias GUARDDataset): Worker-safe S3/MinIO & local storage
#      streaming of pre-aligned face crops with local disk LRU epoch cache.
#   3. GuardWebDataset: IterableDataset streaming sequential .tar shards via
#      webdataset for large-scale distributed training.
# ==============================================================================

import io
import json
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import pyarrow as pa
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, IterableDataset, WeightedRandomSampler

from src.data.augmentations import AugmentationPipeline
from src.db.database import SessionLocal, init_db
from src.db.models import DatasetImage
from src.db.storage import StorageClient
from src.preprocessing.face_aligner import FaceAligner
from src.utils.logger import app_logger

DEFAULT_EPOCH_CACHE_DIR = os.path.join(tempfile.gettempdir(), "guard_epoch_cache")
DEFAULT_MAX_CACHE_BYTES = int(os.getenv("GUARD_EPOCH_CACHE_MAX_BYTES", str(2 * 1024 * 1024 * 1024)))


@dataclass(frozen=True)
class ManifestRecord:
    """Lightweight immutable sample descriptor cached in memory."""

    id: int
    sha256_hash: str
    aligned_storage_key: Optional[str]
    raw_storage_key: str
    label: str
    binary_label: int
    source_dataset: str
    split: str
    face_detected: bool

    @property
    def preferred_key(self) -> str:
        return self.aligned_storage_key or self.raw_storage_key


def _label_to_binary(label: str) -> int:
    norm = (label or "").strip().lower()
    return 1 if norm in {"ai", "fake", "1", "manipulated"} else 0


class DatabaseManifestLoader:
    """
    Executes a single bulk SQLAlchemy query at initialization to cache dataset
    provenance and object keys in memory as a PyArrow Table (zero DB queries
    inside DataLoader worker __getitem__).
    """

    def __init__(
        self,
        split: Optional[Union[str, Sequence[str]]] = None,
        source_datasets: Optional[Sequence[str]] = None,
        generator_family: Optional[str] = None,
        records: Optional[List[ManifestRecord]] = None,
    ):
        self.split = split
        self.source_datasets = list(source_datasets) if source_datasets else None
        self.generator_family = generator_family

        if records is not None:
            self._records = list(records)
        else:
            self._records = self._load_from_db()

        self.table: pa.Table = self._build_arrow_table(self._records)
        app_logger.info(
            f"DatabaseManifestLoader ready: {len(self._records)} records "
            f"(split={self.split}, sources={self.source_datasets}, family={self.generator_family})."
        )

    def _load_from_db(self) -> List[ManifestRecord]:
        init_db()
        db = SessionLocal()
        try:
            query = db.query(
                DatasetImage.id,
                DatasetImage.sha256_hash,
                DatasetImage.aligned_storage_key,
                DatasetImage.raw_storage_key,
                DatasetImage.label,
                DatasetImage.source_dataset,
                DatasetImage.split,
                DatasetImage.face_detected,
            )

            if self.split:
                if isinstance(self.split, (list, tuple, set)):
                    query = query.filter(DatasetImage.split.in_(list(self.split)))
                else:
                    query = query.filter(DatasetImage.split == str(self.split))

            if self.source_datasets:
                query = query.filter(DatasetImage.source_dataset.in_(self.source_datasets))

            if self.generator_family:
                query = query.filter(DatasetImage.generator_family == self.generator_family)

            rows = query.order_by(DatasetImage.id.asc()).all()
            return [
                ManifestRecord(
                    id=int(r.id),
                    sha256_hash=str(r.sha256_hash),
                    aligned_storage_key=r.aligned_storage_key,
                    raw_storage_key=str(r.raw_storage_key),
                    label=str(r.label),
                    binary_label=_label_to_binary(str(r.label)),
                    source_dataset=str(r.source_dataset),
                    split=str(r.split),
                    face_detected=bool(r.face_detected),
                )
                for r in rows
            ]
        finally:
            db.close()

    @staticmethod
    def _build_arrow_table(records: List[ManifestRecord]) -> pa.Table:
        return pa.table(
            {
                "id": pa.array([r.id for r in records], type=pa.int64()),
                "sha256_hash": pa.array([r.sha256_hash for r in records], type=pa.string()),
                "aligned_storage_key": pa.array([r.aligned_storage_key for r in records], type=pa.string()),
                "raw_storage_key": pa.array([r.raw_storage_key for r in records], type=pa.string()),
                "label": pa.array([r.label for r in records], type=pa.string()),
                "binary_label": pa.array([r.binary_label for r in records], type=pa.int8()),
                "source_dataset": pa.array([r.source_dataset for r in records], type=pa.string()),
                "split": pa.array([r.split for r in records], type=pa.string()),
                "face_detected": pa.array([r.face_detected for r in records], type=pa.bool_()),
            }
        )

    def __len__(self) -> int:
        return self.table.num_rows

    @property
    def records(self) -> List[ManifestRecord]:
        return self._records

    @property
    def labels(self) -> List[int]:
        return self.table.column("binary_label").to_pylist()

    def get_record(self, idx: int) -> ManifestRecord:
        return self._records[idx]

    def build_weighted_sampler(self) -> Optional[WeightedRandomSampler]:
        """
        Compute inverse-frequency sample weights from manifest labels ('real' vs 'ai')
        and return a WeightedRandomSampler for class-balanced training.
        """
        if len(self._records) == 0:
            return None
        labels = np.asarray(self.labels, dtype=np.int64)
        counts = np.bincount(labels, minlength=2)
        class_weights = np.where(counts > 0, 1.0 / np.maximum(counts, 1), 0.0)
        sample_weights = torch.as_tensor(class_weights[labels], dtype=torch.double)
        return WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True,
        )

    def stratified_split(
        self,
        val_fraction: float = 0.20,
        seed: int = 42,
    ) -> Tuple["DatabaseManifestLoader", "DatabaseManifestLoader"]:
        """
        Deterministically partition the manifest into (train_manifest, val_manifest)
        preserving class proportions across 'real' (0) and 'ai' (1).
        """
        rng = np.random.default_rng(seed)
        real_idx = [i for i, r in enumerate(self._records) if r.binary_label == 0]
        ai_idx = [i for i, r in enumerate(self._records) if r.binary_label == 1]

        rng.shuffle(real_idx)
        rng.shuffle(ai_idx)

        def _split_bucket(indices: List[int]) -> Tuple[List[int], List[int]]:
            if len(indices) <= 1:
                return indices, []
            n_val = max(1, int(round(len(indices) * val_fraction)))
            n_val = min(n_val, len(indices) - 1)
            return indices[n_val:], indices[:n_val]

        tr_real, va_real = _split_bucket(real_idx)
        tr_ai, va_ai = _split_bucket(ai_idx)

        train_records = [self._records[i] for i in (tr_real + tr_ai)]
        val_records = [self._records[i] for i in (va_real + va_ai)]

        return (
            DatabaseManifestLoader(
                split=self.split,
                source_datasets=self.source_datasets,
                generator_family=self.generator_family,
                records=train_records,
            ),
            DatabaseManifestLoader(
                split=self.split,
                source_datasets=self.source_datasets,
                generator_family=self.generator_family,
                records=val_records,
            ),
        )


class _LocalDiskLRUCache:
    """
    Lightweight local filesystem LRU cache for S3/MinIO object bytes so epochs 2..N
    read directly from fast local disk/NVMe after epoch 1 populates the cache.
    """

    def __init__(self, cache_dir: Union[str, Path], max_bytes: int = DEFAULT_MAX_CACHE_BYTES):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_bytes = int(max_bytes)

    def _entry_path(self, key: str) -> Path:
        safe = key.replace("\\", "/").lstrip("/")
        return self.cache_dir / safe

    def get(self, key: str) -> Optional[bytes]:
        path = self._entry_path(key)
        if not path.is_file():
            return None
        try:
            now = time.time()
            os.utime(path, (now, now))
            return path.read_bytes()
        except OSError:
            return None

    def put(self, key: str, data: bytes) -> None:
        path = self._entry_path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(f"{path.suffix}.tmp.{os.getpid()}")
        try:
            tmp_path.write_bytes(data)
            os.replace(tmp_path, path)
            self._evict_if_needed()
        except OSError:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    def _evict_if_needed(self) -> None:
        if self.max_bytes <= 0:
            return
        files: List[Tuple[float, int, Path]] = []
        total_size = 0
        for p in self.cache_dir.rglob("*"):
            if p.is_file() and ".tmp." not in p.name:
                try:
                    st = p.stat()
                    total_size += st.st_size
                    files.append((st.st_mtime, st.st_size, p))
                except OSError:
                    continue
        if total_size <= self.max_bytes:
            return
        files.sort(key=lambda item: item[0])  # oldest mtime first (LRU)
        for _, size, p in files:
            if total_size <= self.max_bytes:
                break
            try:
                p.unlink(missing_ok=True)
                total_size -= size
            except OSError:
                continue


def worker_init_storage(worker_id: int) -> None:
    """
    DataLoader worker_init_fn resetting inherited storage/cache handles so each
    worker process lazily creates its own boto3 S3 client safely.
    """
    worker_info = torch.utils.data.get_worker_info()
    if worker_info is not None and hasattr(worker_info.dataset, "_reset_worker_handles"):
        worker_info.dataset._reset_worker_handles()


class GuardDataset(Dataset):
    """
    Production PyTorch Dataset for GUARD supporting:
      - Database manifest + S3/MinIO object streaming (with local disk LRU cache)
      - Legacy local filesystem directories / explicit sample lists
    """

    def __init__(
        self,
        manifest: Optional[DatabaseManifestLoader] = None,
        split: Optional[str] = None,
        source_datasets: Optional[Sequence[str]] = None,
        generator_family: Optional[str] = None,
        samples: Optional[List[Tuple[Union[str, Path], int]]] = None,
        data_dir: Optional[Union[str, Path]] = None,
        mode: str = "train",
        enable_face_align: Optional[bool] = None,
        target_size: Tuple[int, int] = (380, 380),
        cache_dir: Optional[Union[str, Path]] = DEFAULT_EPOCH_CACHE_DIR,
        max_cache_bytes: int = DEFAULT_MAX_CACHE_BYTES,
        storage_kwargs: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()
        self.mode = mode.lower()
        self.target_size = target_size
        self.cache_dir = str(cache_dir) if cache_dir else None
        self.max_cache_bytes = int(max_cache_bytes)
        self.storage_kwargs = dict(storage_kwargs or {})

        # Lazily initialized per DataLoader worker process to stay fork/spawn safe
        self._worker_pid: Optional[int] = None
        self._worker_storage: Optional[StorageClient] = None
        self._worker_lru: Optional[_LocalDiskLRUCache] = None

        self.manifest: Optional[DatabaseManifestLoader] = None
        self.samples: List[Tuple[str, int]] = []

        if manifest is not None:
            self.manifest = manifest
            self.backend = "db_stream"
        elif split is not None or source_datasets is not None or generator_family is not None:
            self.manifest = DatabaseManifestLoader(
                split=split,
                source_datasets=source_datasets,
                generator_family=generator_family,
            )
            self.backend = "db_stream"
        elif samples is not None:
            self.samples = [(str(p), int(lbl)) for p, lbl in samples]
            self.backend = "local"
        elif data_dir is not None:
            self.samples = self._load_samples_from_dir(Path(data_dir))
            self.backend = "local"
        else:
            self.backend = "local"

        # Pre-aligned DB/S3 crops skip FaceAligner at runtime by default
        if enable_face_align is None:
            self.enable_face_align = (self.backend == "local")
        else:
            self.enable_face_align = enable_face_align

        self.aligner = FaceAligner() if self.enable_face_align else None
        self.augmentation = AugmentationPipeline(mode=self.mode, target_size=self.target_size)

        app_logger.info(
            f"GuardDataset initialized: Backend={self.backend}, Mode={self.mode}, "
            f"TotalSamples={len(self)}, FaceAlign={self.enable_face_align}, CacheDir={self.cache_dir}"
        )

    def _reset_worker_handles(self) -> None:
        self._worker_pid = None
        self._worker_storage = None
        self._worker_lru = None

    def _ensure_worker_resources(self) -> Tuple[StorageClient, Optional[_LocalDiskLRUCache]]:
        pid = os.getpid()
        if self._worker_pid != pid or self._worker_storage is None:
            self._worker_storage = StorageClient(**self.storage_kwargs)
            self._worker_lru = (
                _LocalDiskLRUCache(self.cache_dir, self.max_cache_bytes)
                if self.cache_dir
                else None
            )
            self._worker_pid = pid
        return self._worker_storage, self._worker_lru

    @staticmethod
    def _load_samples_from_dir(data_dir: Path) -> List[Tuple[str, int]]:
        valid_extensions = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
        samples: List[Tuple[str, int]] = []
        real_dir = data_dir / "real"
        fake_dir = data_dir / "fake"

        if real_dir.is_dir():
            for p in real_dir.rglob("*"):
                if p.suffix.lower() in valid_extensions:
                    samples.append((str(p), 0))
        if fake_dir.is_dir():
            for p in fake_dir.rglob("*"):
                if p.suffix.lower() in valid_extensions:
                    samples.append((str(p), 1))
        return samples

    def __len__(self) -> int:
        if self.manifest is not None:
            return len(self.manifest)
        return len(self.samples)

    def _fetch_storage_rgb(self, object_key: str) -> np.ndarray:
        storage, lru = self._ensure_worker_resources()
        raw_bytes = lru.get(object_key) if lru is not None else None
        if raw_bytes is None:
            raw_bytes = storage.load_bytes(object_key)
            if raw_bytes is None:
                raise FileNotFoundError(f"Object key not found in storage: {object_key}")
            if lru is not None:
                lru.put(object_key, raw_bytes)

        with Image.open(io.BytesIO(raw_bytes)) as pil_img:
            return np.array(pil_img.convert("RGB"))

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        if self.manifest is not None:
            rec = self.manifest.get_record(idx)
            key = rec.preferred_key
            try:
                img_rgb = self._fetch_storage_rgb(key)
            except FileNotFoundError:
                if rec.raw_storage_key and rec.raw_storage_key != key:
                    img_rgb = self._fetch_storage_rgb(rec.raw_storage_key)
                else:
                    raise
            label = rec.binary_label
            path_ref = key
            face_detected = rec.face_detected
        else:
            img_path, label = self.samples[idx]
            if self.enable_face_align and self.aligner is not None:
                processed = self.aligner.process(img_path)
                img_rgb = processed["aligned_image"]
                face_detected = processed["face_detected"]
            else:
                img_rgb = FaceAligner().load_image(img_path)
                face_detected = False
            path_ref = img_path

        tensor_img = self.augmentation(img_rgb)
        label_tensor = torch.tensor([float(label)], dtype=torch.float32)

        return {
            "image": tensor_img,
            "label": label_tensor,
            "path": path_ref,
            "face_detected": face_detected,
        }


# Backward-compatible alias
GUARDDataset = GuardDataset


class GuardWebDataset(IterableDataset):
    """
    High-throughput IterableDataset powered by `webdataset` streaming sequential
    .tar shards (shards/{split}/shard-{000000..}.tar) from S3/MinIO presigned URLs
    or local storage.
    """

    def __init__(
        self,
        shard_urls: Sequence[str],
        mode: str = "train",
        target_size: Tuple[int, int] = (380, 380),
        shuffle_buffer: int = 256,
        estimated_length: Optional[int] = None,
    ):
        super().__init__()
        self.shard_urls = list(shard_urls)
        self.mode = mode.lower()
        self.target_size = target_size
        self.shuffle_buffer = int(shuffle_buffer)
        self.estimated_length = estimated_length
        self.augmentation = AugmentationPipeline(mode=self.mode, target_size=self.target_size)

    @classmethod
    def from_storage(
        cls,
        split: str = "train",
        shards_prefix: str = "shards",
        mode: str = "train",
        target_size: Tuple[int, int] = (380, 380),
        shuffle_buffer: int = 256,
        storage: Optional[StorageClient] = None,
    ) -> "GuardWebDataset":
        """
        Discover sequential .tar shards under `{shards_prefix}/{split}/` in S3/MinIO
        or local fallback directory and resolve presigned / local file URLs.
        """
        active_storage = storage or StorageClient()
        prefix = f"{shards_prefix.strip('/')}/{split.strip('/')}/"
        shard_urls: List[str] = []

        if active_storage._s3_client is not None:
            paginator = active_storage._s3_client.get_paginator("list_objects_v2")
            keys: List[str] = []
            for page in paginator.paginate(Bucket=active_storage.bucket_name, Prefix=prefix):
                for obj in page.get("Contents", []):
                    k = obj["Key"]
                    if k.endswith(".tar"):
                        keys.append(k)
            for k in sorted(keys):
                shard_urls.append(active_storage.generate_presigned_url(k, expires_in=86400))
        else:
            local_shard_dir = active_storage.local_dir / prefix
            if local_shard_dir.is_dir():
                for p in sorted(local_shard_dir.glob("*.tar")):
                    # Avoid Windows drive-letter 'C:' being parsed as a URL scheme by webdataset.gopen
                    try:
                        shard_ref = Path(os.path.relpath(p, Path.cwd())).as_posix()
                    except ValueError:
                        shard_ref = p.resolve().as_posix()
                    shard_urls.append(shard_ref)

        if not shard_urls:
            raise FileNotFoundError(
                f"No WebDataset .tar shards found under '{prefix}'. Run 'python scripts/pack_shards.py' first."
            )

        return cls(
            shard_urls=shard_urls,
            mode=mode,
            target_size=target_size,
            shuffle_buffer=shuffle_buffer,
        )

    def __len__(self) -> int:
        if self.estimated_length is not None:
            return self.estimated_length
        return max(1, len(self.shard_urls))

    def _decode_sample(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        img_bytes = sample.get("jpg") or sample.get("png") or sample.get("jpeg")
        if img_bytes is None:
            raise KeyError(f"Shard sample missing image payload: {list(sample.keys())}")

        meta_raw = sample.get("json") or b"{}"
        meta = json.loads(meta_raw.decode("utf-8") if isinstance(meta_raw, (bytes, bytearray)) else meta_raw)

        with Image.open(io.BytesIO(img_bytes)) as pil_img:
            img_rgb = np.array(pil_img.convert("RGB"))

        tensor_img = self.augmentation(img_rgb)
        bin_label = int(meta.get("binary_label", _label_to_binary(str(meta.get("label", "real")))))
        label_tensor = torch.tensor([float(bin_label)], dtype=torch.float32)

        return {
            "image": tensor_img,
            "label": label_tensor,
            "path": str(meta.get("sha256_hash") or sample.get("__key__", "")),
            "face_detected": bool(meta.get("face_detected", False)),
        }

    def __iter__(self) -> Iterable[Dict[str, Any]]:
        import webdataset as wds

        pipeline = wds.WebDataset(
            self.shard_urls,
            shardshuffle=(100 if self.mode == "train" else False),
            nodesplitter=wds.split_by_node,
            workersplitter=wds.split_by_worker,
        )
        if self.mode == "train" and self.shuffle_buffer > 0:
            pipeline = pipeline.shuffle(self.shuffle_buffer)

        for sample in pipeline:
            yield self._decode_sample(sample)


def create_dataloader(
    dataset: Union[GuardDataset, GuardWebDataset],
    batch_size: int = 16,
    shuffle: Optional[bool] = None,
    num_workers: int = 4,
    pin_memory: bool = True,
    sampler: Optional[Any] = None,
    drop_last: Optional[bool] = None,
) -> DataLoader:
    """
    Factory creating high-throughput PyTorch DataLoader supporting both map-style
    GuardDataset (with worker-safe lazy S3 init & optional WeightedRandomSampler)
    and IterableDataset GuardWebDataset.
    """
    is_iterable = isinstance(dataset, IterableDataset)
    mode = getattr(dataset, "mode", "train")

    if is_iterable:
        active_shuffle = False
        active_sampler = None
    else:
        active_sampler = sampler
        active_shuffle = (mode == "train") if (shuffle is None and active_sampler is None) else bool(
            shuffle and active_sampler is None
        )

    active_drop_last = (mode == "train") if drop_last is None else bool(drop_last)

    return DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=active_shuffle,
        sampler=active_sampler,
        num_workers=num_workers,
        pin_memory=pin_memory and torch.cuda.is_available(),
        drop_last=active_drop_last,
        worker_init_fn=worker_init_storage if (num_workers > 0 and not is_iterable) else None,
        persistent_workers=(num_workers > 0 and not is_iterable),
    )
