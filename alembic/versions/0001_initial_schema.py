"""Initial normalized GUARD schema

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-08 23:40:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "0001_initial_schema"
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "dataset_images",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("sha256_hash", sa.String(length=64), nullable=False),
        sa.Column("phash", sa.String(length=32), nullable=True),
        sa.Column("raw_storage_key", sa.String(length=1024), nullable=False),
        sa.Column("aligned_storage_key", sa.String(length=1024), nullable=True),
        sa.Column("label", sa.String(length=32), nullable=False),
        sa.Column("generator_family", sa.String(length=64), nullable=False),
        sa.Column("source_dataset", sa.String(length=128), nullable=False),
        sa.Column("split", sa.String(length=64), nullable=False),
        sa.Column("filename", sa.String(length=512), nullable=True),
        sa.Column("width", sa.Integer(), nullable=True),
        sa.Column("height", sa.Integer(), nullable=True),
        sa.Column("face_detected", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_dataset_images_id", "dataset_images", ["id"], unique=False)
    op.create_index("ix_dataset_images_sha256_hash", "dataset_images", ["sha256_hash"], unique=True)
    op.create_index("ix_dataset_images_phash", "dataset_images", ["phash"], unique=False)
    op.create_index("ix_dataset_images_label", "dataset_images", ["label"], unique=False)
    op.create_index("ix_dataset_images_generator_family", "dataset_images", ["generator_family"], unique=False)
    op.create_index("ix_dataset_images_source_dataset", "dataset_images", ["source_dataset"], unique=False)
    op.create_index("ix_dataset_images_split", "dataset_images", ["split"], unique=False)
    op.create_index("ix_dataset_images_created_at", "dataset_images", ["created_at"], unique=False)
    op.create_index("ix_dataset_images_prov", "dataset_images", ["source_dataset", "split", "label"], unique=False)

    op.create_table(
        "evaluation_jobs",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("task_id", sa.String(length=64), nullable=False),
        sa.Column("job_type", sa.String(length=64), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("progress_percent", sa.Float(), nullable=False),
        sa.Column("input_params", sa.JSON(), nullable=True),
        sa.Column("result_summary", sa.JSON(), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_evaluation_jobs_id", "evaluation_jobs", ["id"], unique=False)
    op.create_index("ix_evaluation_jobs_task_id", "evaluation_jobs", ["task_id"], unique=True)
    op.create_index("ix_evaluation_jobs_job_type", "evaluation_jobs", ["job_type"], unique=False)
    op.create_index("ix_evaluation_jobs_status", "evaluation_jobs", ["status"], unique=False)
    op.create_index("ix_evaluation_jobs_created_at", "evaluation_jobs", ["created_at"], unique=False)

    op.create_table(
        "evaluation_metrics",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("job_id", sa.Integer(), nullable=False),
        sa.Column("dataset_name", sa.String(length=128), nullable=False),
        sa.Column("degradation_type", sa.String(length=64), nullable=False),
        sa.Column("degradation_level", sa.String(length=64), nullable=False),
        sa.Column("auc_roc", sa.Float(), nullable=False),
        sa.Column("eer", sa.Float(), nullable=False),
        sa.Column("f1_score", sa.Float(), nullable=False),
        sa.Column("accuracy", sa.Float(), nullable=False),
        sa.Column("sample_count", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["job_id"], ["evaluation_jobs.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_evaluation_metrics_id", "evaluation_metrics", ["id"], unique=False)
    op.create_index("ix_evaluation_metrics_job_id", "evaluation_metrics", ["job_id"], unique=False)
    op.create_index("ix_evaluation_metrics_dataset_name", "evaluation_metrics", ["dataset_name"], unique=False)
    op.create_index("ix_evaluation_metrics_degradation_type", "evaluation_metrics", ["degradation_type"], unique=False)
    op.create_index("ix_evaluation_metrics_created_at", "evaluation_metrics", ["created_at"], unique=False)

    op.create_table(
        "prediction_logs",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("image_hash", sa.String(length=64), nullable=False),
        sa.Column("phash", sa.String(length=32), nullable=True),
        sa.Column("image_url", sa.String(length=1024), nullable=False),
        sa.Column("predicted_label", sa.String(length=64), nullable=False),
        sa.Column("confidence_score", sa.Float(), nullable=False),
        sa.Column("spatial_confidence", sa.Float(), nullable=True),
        sa.Column("spectral_confidence", sa.Float(), nullable=True),
        sa.Column("alpha_gate_mean", sa.Float(), nullable=False),
        sa.Column("inference_time_ms", sa.Float(), nullable=False),
        sa.Column("model_version", sa.String(length=128), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("input_storage_key", sa.String(length=1024), nullable=True),
        sa.Column("aligned_storage_key", sa.String(length=1024), nullable=True),
        sa.Column("fft_plot_key", sa.String(length=1024), nullable=True),
        sa.Column("heatmap_key", sa.String(length=1024), nullable=True),
        sa.Column("fake_probability", sa.Float(), nullable=True),
        sa.Column("raw_logit", sa.Float(), nullable=True),
        sa.Column("decision_threshold", sa.Float(), nullable=True),
        sa.Column("spatial_logit", sa.Float(), nullable=True),
        sa.Column("spatial_prob", sa.Float(), nullable=True),
        sa.Column("frequency_logit", sa.Float(), nullable=True),
        sa.Column("frequency_prob", sa.Float(), nullable=True),
        sa.Column("face_detected", sa.Boolean(), nullable=True),
        sa.Column("face_bbox", sa.JSON(), nullable=True),
        sa.Column("aligned_image_url", sa.String(length=1024), nullable=True),
        sa.Column("fft_plot_url", sa.String(length=1024), nullable=True),
        sa.Column("heatmap_url", sa.String(length=1024), nullable=True),
        sa.Column("original_filename", sa.String(length=512), nullable=True),
        sa.Column("is_near_duplicate", sa.Boolean(), nullable=False),
        sa.Column("cache_hit", sa.Boolean(), nullable=False),
        sa.Column("batch_job_id", sa.Integer(), nullable=True),
        sa.ForeignKeyConstraint(["batch_job_id"], ["evaluation_jobs.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_prediction_logs_id", "prediction_logs", ["id"], unique=False)
    op.create_index("ix_prediction_logs_image_hash", "prediction_logs", ["image_hash"], unique=False)
    op.create_index("ix_prediction_logs_phash", "prediction_logs", ["phash"], unique=False)
    op.create_index("ix_prediction_logs_predicted_label", "prediction_logs", ["predicted_label"], unique=False)
    op.create_index("ix_prediction_logs_created_at", "prediction_logs", ["created_at"], unique=False)
    op.create_index("ix_prediction_logs_batch_job_id", "prediction_logs", ["batch_job_id"], unique=False)
    op.create_index(
        "ix_prediction_logs_hash_version",
        "prediction_logs",
        ["image_hash", "model_version"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_table("prediction_logs")
    op.drop_table("evaluation_metrics")
    op.drop_table("evaluation_jobs")
    op.drop_table("dataset_images")
