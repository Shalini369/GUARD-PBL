# ==============================================================================
# File: src/db/storage.py
# Description: Structured S3 / MinIO object storage client with presigned URLs
#              and automatic local filesystem fallback (/static/ under outputs/uploads/).
#
# Key Hierarchy:
#   - datasets/{source_dataset}/{split}/{label}/{sha256_hash}_raw.jpg
#   - datasets/{source_dataset}/{split}/{label}/{sha256_hash}_aligned.jpg
#   - uploads/{YYYY}/{MM}/{DD}/{sha256_hash}_input.jpg
#   - artifacts/{YYYY}/{MM}/{DD}/{sha256_hash}_fft.png
#   - artifacts/{YYYY}/{MM}/{DD}/{sha256_hash}_heatmap.png
# ==============================================================================

import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import boto3
from botocore.client import Config as BotoConfig
from botocore.exceptions import BotoCoreError, ClientError

from configs.config import BASE_DIR
from src.utils.logger import app_logger

DEFAULT_LOCAL_UPLOAD_DIR = BASE_DIR / "outputs" / "uploads"
DEFAULT_PRESIGN_EXPIRY = int(os.getenv("S3_PRESIGN_EXPIRY_SECONDS", "3600"))


def _clean_segment(value: str, fallback: str = "custom") -> str:
    cleaned = "".join(c if c.isalnum() or c in {"-", "_", ".", "+"} else "_" for c in (value or "").strip())
    return cleaned.strip("_") or fallback


def build_dataset_raw_key(
    source_dataset: str,
    split: str,
    label: str,
    sha256_hash: str,
    ext: str = "jpg",
) -> str:
    ds = _clean_segment(source_dataset, "custom")
    sp = _clean_segment(split, "train")
    lb = _clean_segment(label, "real")
    ext_clean = ext.lstrip(".") or "jpg"
    return f"datasets/{ds}/{sp}/{lb}/{sha256_hash}_raw.{ext_clean}"


def build_dataset_aligned_key(
    source_dataset: str,
    split: str,
    label: str,
    sha256_hash: str,
    ext: str = "jpg",
) -> str:
    ds = _clean_segment(source_dataset, "custom")
    sp = _clean_segment(split, "train")
    lb = _clean_segment(label, "real")
    ext_clean = ext.lstrip(".") or "jpg"
    return f"datasets/{ds}/{sp}/{lb}/{sha256_hash}_aligned.{ext_clean}"


def build_upload_input_key(
    sha256_hash: str,
    dt: Optional[datetime] = None,
    ext: str = "jpg",
) -> str:
    ts = dt or datetime.now(timezone.utc)
    ext_clean = ext.lstrip(".") or "jpg"
    return f"uploads/{ts:%Y}/{ts:%m}/{ts:%d}/{sha256_hash}_input.{ext_clean}"


def build_artifact_fft_key(sha256_hash: str, dt: Optional[datetime] = None) -> str:
    ts = dt or datetime.now(timezone.utc)
    return f"artifacts/{ts:%Y}/{ts:%m}/{ts:%d}/{sha256_hash}_fft.png"


def build_artifact_heatmap_key(sha256_hash: str, dt: Optional[datetime] = None) -> str:
    ts = dt or datetime.now(timezone.utc)
    return f"artifacts/{ts:%Y}/{ts:%m}/{ts:%d}/{sha256_hash}_heatmap.png"


class StorageClient:
    """
    Unified object storage abstraction for GUARD datasets, uploaded inputs,
    and diagnostic overlays. Supports S3/MinIO presigned URLs with automatic
    local filesystem fallback served under /static/.
    """

    def __init__(
        self,
        local_dir: Optional[Path] = None,
        endpoint_url: Optional[str] = None,
        access_key: Optional[str] = None,
        secret_key: Optional[str] = None,
        bucket_name: Optional[str] = None,
        region_name: Optional[str] = None,
        public_base_url: Optional[str] = None,
    ):
        self.local_dir = Path(local_dir) if local_dir else Path(
            os.getenv("LOCAL_STORAGE_DIR", str(DEFAULT_LOCAL_UPLOAD_DIR))
        )
        self.local_dir.mkdir(parents=True, exist_ok=True)

        self.endpoint_url = (endpoint_url or os.getenv("S3_ENDPOINT_URL", "")).strip() or None
        self.access_key = (
            access_key
            or os.getenv("S3_ACCESS_KEY")
            or os.getenv("AWS_ACCESS_KEY_ID")
            or ""
        ).strip() or None
        self.secret_key = (
            secret_key
            or os.getenv("S3_SECRET_KEY")
            or os.getenv("AWS_SECRET_ACCESS_KEY")
            or ""
        ).strip() or None
        self.bucket_name = (bucket_name or os.getenv("S3_BUCKET_NAME", "guard-artifacts")).strip()
        self.region_name = (region_name or os.getenv("S3_REGION", "us-east-1")).strip()
        self.public_base_url = (public_base_url or os.getenv("S3_PUBLIC_URL", "")).strip().rstrip("/") or None

        self._s3_client = None
        self._presign_client = None
        self.backend_name = "local"

        if self._should_try_s3():
            self._init_s3_client()

    def _should_try_s3(self) -> bool:
        """Determine whether S3/MinIO credentials or endpoint are configured."""
        return bool(self.endpoint_url or (self.access_key and self.secret_key))

    def _init_s3_client(self) -> None:
        """Initialize boto3 S3 client (and optional public presign client) and verify bucket."""
        try:
            boto_cfg = BotoConfig(
                signature_version="s3v4",
                connect_timeout=3,
                read_timeout=10,
                retries={"max_attempts": 2},
                s3={"addressing_style": "path"},
            )
            client = boto3.client(
                "s3",
                endpoint_url=self.endpoint_url,
                aws_access_key_id=self.access_key,
                aws_secret_access_key=self.secret_key,
                region_name=self.region_name,
                config=boto_cfg,
            )
            try:
                client.head_bucket(Bucket=self.bucket_name)
            except ClientError as exc:
                error_code = str(exc.response.get("Error", {}).get("Code", ""))
                if error_code in {"404", "NoSuchBucket", "NotFound"}:
                    client.create_bucket(Bucket=self.bucket_name)
                else:
                    raise

            self._s3_client = client
            if self.public_base_url and self.public_base_url != self.endpoint_url:
                self._presign_client = boto3.client(
                    "s3",
                    endpoint_url=self.public_base_url,
                    aws_access_key_id=self.access_key,
                    aws_secret_access_key=self.secret_key,
                    region_name=self.region_name,
                    config=boto_cfg,
                )
            else:
                self._presign_client = client

            self.backend_name = "s3"
            app_logger.info(
                f"StorageClient initialized with S3/MinIO backend (bucket={self.bucket_name}, endpoint={self.endpoint_url})."
            )
        except Exception as exc:
            app_logger.warning(
                f"S3/MinIO unavailable ({exc}); falling back to local storage at {self.local_dir}."
            )
            self._s3_client = None
            self._presign_client = None
            self.backend_name = "local"

    @staticmethod
    def _sanitize_key(object_key: str) -> str:
        """Normalize an object key and prevent path traversal."""
        cleaned = object_key.replace("\\", "/").lstrip("/")
        parts = [p for p in cleaned.split("/") if p and p not in {".", ".."}]
        if not parts:
            raise ValueError("Invalid empty storage key.")
        return "/".join(parts)

    def _local_path_for(self, safe_key: str) -> Path:
        target = (self.local_dir / safe_key).resolve()
        root = self.local_dir.resolve()
        if root not in target.parents and target != root:
            raise ValueError(f"Unsafe storage key outside root: {safe_key}")
        return target

    def generate_presigned_url(
        self,
        object_key: str,
        expires_in: int = DEFAULT_PRESIGN_EXPIRY,
    ) -> str:
        """
        Generate a presigned S3/MinIO GET URL when S3 is active, or return a
        /static/{key} URL in local filesystem fallback mode.
        """
        safe_key = self._sanitize_key(object_key)
        if self.backend_name == "s3" and self._presign_client is not None:
            try:
                return self._presign_client.generate_presigned_url(
                    "get_object",
                    Params={"Bucket": self.bucket_name, "Key": safe_key},
                    ExpiresIn=int(expires_in),
                )
            except Exception as exc:
                app_logger.warning(f"Failed to presign URL for '{safe_key}' ({exc}); using /static fallback.")

        return f"/static/{safe_key}"

    def build_url(self, object_key: str) -> str:
        """Return presigned S3 URL or local /static/ retrieval URL."""
        return self.generate_presigned_url(object_key)

    def exists(self, object_key: str) -> bool:
        """Check whether an object already exists in S3/MinIO or local fallback."""
        safe_key = self._sanitize_key(object_key)
        if self._s3_client is not None:
            try:
                self._s3_client.head_object(Bucket=self.bucket_name, Key=safe_key)
                return True
            except Exception:
                return False
        return self._local_path_for(safe_key).is_file()

    def save_bytes(
        self,
        object_key: str,
        data: bytes,
        content_type: str = "application/octet-stream",
    ) -> str:
        """
        Persist raw bytes to S3/MinIO (if active) or local filesystem fallback.
        Returns a presigned URL (S3) or /static/{key} URL (local).
        """
        safe_key = self._sanitize_key(object_key)

        if self._s3_client is not None:
            try:
                self._s3_client.put_object(
                    Bucket=self.bucket_name,
                    Key=safe_key,
                    Body=data,
                    ContentType=content_type,
                )
                return self.generate_presigned_url(safe_key)
            except (BotoCoreError, ClientError, Exception) as exc:
                app_logger.warning(
                    f"S3 upload failed for '{safe_key}' ({exc}); writing to local fallback."
                )

        dest_path = self._local_path_for(safe_key)
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        dest_path.write_bytes(data)
        return f"/static/{safe_key}"

    def load_bytes(self, object_key: str) -> Optional[bytes]:
        """Read artifact bytes from S3/MinIO or local filesystem fallback."""
        safe_key = self._sanitize_key(object_key)

        if self._s3_client is not None:
            try:
                response = self._s3_client.get_object(Bucket=self.bucket_name, Key=safe_key)
                return response["Body"].read()
            except (BotoCoreError, ClientError, Exception):
                pass

        local_path = self._local_path_for(safe_key)
        if local_path.is_file():
            return local_path.read_bytes()
        return None


_storage_singleton: Optional[StorageClient] = None


def get_storage_client() -> StorageClient:
    """Return a cached StorageClient singleton."""
    global _storage_singleton
    if _storage_singleton is None:
        _storage_singleton = StorageClient()
    return _storage_singleton
