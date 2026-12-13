"""Add ModelRegistry table and fusion/batch telemetry columns to PredictionLog

Revision ID: 0002_model_registry_and_telemetry
Revises: 0001_initial_schema
Create Date: 2026-12-09 11:30:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "0002_model_registry_and_telemetry"
down_revision: Union[str, Sequence[str], None] = "0001_initial_schema"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "model_registry",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("model_version", sa.String(length=128), nullable=False),
        sa.Column("temperature", sa.Float(), nullable=False, server_default="1.0"),
        sa.Column("optimal_threshold", sa.Float(), nullable=False, server_default="0.5"),
        sa.Column("ece_before", sa.Float(), nullable=True),
        sa.Column("ece_after", sa.Float(), nullable=True),
        sa.Column("val_eer", sa.Float(), nullable=True),
        sa.Column("val_auc_roc", sa.Float(), nullable=True),
        sa.Column("sample_count", sa.Integer(), nullable=True),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_model_registry_id", "model_registry", ["id"], unique=False)
    op.create_index("ix_model_registry_model_version", "model_registry", ["model_version"], unique=True)
    op.create_index("ix_model_registry_is_active", "model_registry", ["is_active"], unique=False)

    op.add_column("prediction_logs", sa.Column("alpha_gate_std", sa.Float(), nullable=True))
    op.add_column("prediction_logs", sa.Column("spatial_dominant_ratio", sa.Float(), nullable=True))
    op.add_column("prediction_logs", sa.Column("batch_inference_ms", sa.Float(), nullable=True))
    op.add_column(
        "prediction_logs",
        sa.Column("batch_size_used", sa.Integer(), nullable=False, server_default="1"),
    )


def downgrade() -> None:
    op.drop_column("prediction_logs", "batch_size_used")
    op.drop_column("prediction_logs", "batch_inference_ms")
    op.drop_column("prediction_logs", "spatial_dominant_ratio")
    op.drop_column("prediction_logs", "alpha_gate_std")
    op.drop_table("model_registry")
