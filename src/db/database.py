# ==============================================================================
# File: src/db/database.py
# Description: SQLAlchemy engine and session management supporting PostgreSQL
#              via DATABASE_URL with automatic local SQLite fallback.
# ==============================================================================

import os
from contextlib import contextmanager
from pathlib import Path
from typing import Generator, Tuple

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from configs.config import BASE_DIR
from src.db.models import Base
from src.utils.logger import app_logger

DEFAULT_SQLITE_PATH = BASE_DIR / "outputs" / "guard.db"


def get_database_url() -> str:
    """
    Resolve DATABASE_URL from environment, defaulting to a local SQLite file
    under outputs/guard.db when PostgreSQL is not configured.
    """
    env_url = os.getenv("DATABASE_URL", "").strip()
    if env_url:
        # Normalize legacy postgres:// scheme for SQLAlchemy 2.x
        if env_url.startswith("postgres://"):
            env_url = env_url.replace("postgres://", "postgresql+psycopg2://", 1)
        return env_url

    DEFAULT_SQLITE_PATH.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{DEFAULT_SQLITE_PATH.as_posix()}"


def create_db_engine(database_url: str | None = None) -> Engine:
    """
    Create a configured SQLAlchemy Engine with appropriate pooling/connect args.
    If a configured PostgreSQL database is unreachable, optionally falls back to
    SQLite when GUARD_DB_FALLBACK_TO_SQLITE=true (default true in local dev).
    """
    url = database_url or get_database_url()
    is_sqlite = url.startswith("sqlite")

    connect_args = {"check_same_thread": False} if is_sqlite else {"connect_timeout": 5}
    engine = create_engine(
        url,
        connect_args=connect_args,
        pool_pre_ping=True,
        future=True,
    )

    # Verify connectivity on non-SQLite databases and allow graceful local fallback
    if not is_sqlite and os.getenv("GUARD_DB_FALLBACK_TO_SQLITE", "true").lower() == "true":
        try:
            with engine.connect() as conn:
                conn.execute(text("SELECT 1"))
        except Exception as exc:
            app_logger.warning(
                f"Configured database unreachable ({exc}); falling back to SQLite at {DEFAULT_SQLITE_PATH}."
            )
            DEFAULT_SQLITE_PATH.parent.mkdir(parents=True, exist_ok=True)
            sqlite_url = f"sqlite:///{DEFAULT_SQLITE_PATH.as_posix()}"
            engine = create_engine(
                sqlite_url,
                connect_args={"check_same_thread": False},
                pool_pre_ping=True,
                future=True,
            )

    return engine


engine: Engine = create_db_engine()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, future=True)


def init_db(target_engine: Engine | None = None) -> None:
    """
    Create all ORM tables and reconcile legacy local SQLite schemas if needed.
    """
    active_engine = target_engine or engine
    inspector = inspect(active_engine)

    # If a pre-refactoring local SQLite dataset_images table exists without sha256_hash,
    # recreate schema cleanly in dev SQLite mode so normalized columns match Alembic.
    if active_engine.dialect.name == "sqlite" and inspector.has_table("dataset_images"):
        ds_cols = {c["name"] for c in inspector.get_columns("dataset_images")}
        if "sha256_hash" not in ds_cols:
            app_logger.warning("Upgrading legacy SQLite schema to normalized GUARD tables.")
            Base.metadata.drop_all(bind=active_engine)

    Base.metadata.create_all(bind=active_engine)
    inspector = inspect(active_engine)

    with active_engine.begin() as conn:
        if inspector.has_table("prediction_logs"):
            pred_cols = {c["name"] for c in inspector.get_columns("prediction_logs")}
            additive_pred_cols = {
                "batch_job_id": "INTEGER",
                "phash": "VARCHAR(32)",
                "spatial_confidence": "FLOAT",
                "spectral_confidence": "FLOAT",
                "input_storage_key": "VARCHAR(1024)",
                "aligned_storage_key": "VARCHAR(1024)",
                "fft_plot_key": "VARCHAR(1024)",
                "heatmap_key": "VARCHAR(1024)",
                "is_near_duplicate": "BOOLEAN DEFAULT FALSE",
                "cache_hit": "BOOLEAN DEFAULT FALSE",
                "alpha_gate_std": "FLOAT",
                "spatial_dominant_ratio": "FLOAT",
                "batch_inference_ms": "FLOAT",
                "batch_size_used": "INTEGER DEFAULT 1",
            }
            for col_name, col_type in additive_pred_cols.items():
                if col_name not in pred_cols:
                    conn.execute(text(f"ALTER TABLE prediction_logs ADD COLUMN {col_name} {col_type}"))

    app_logger.info(f"Database initialized ({active_engine.dialect.name}).")


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a scoped SQLAlchemy Session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@contextmanager
def session_scope() -> Generator[Session, None, None]:
    """Transactional context manager for non-FastAPI callers."""
    db = SessionLocal()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def check_db_health() -> Tuple[bool, str]:
    """
    Execute a lightweight SELECT 1 probe and return (is_connected, backend_name).
    """
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True, engine.dialect.name
    except Exception as exc:
        app_logger.error(f"Database healthcheck failed: {exc}")
        return False, engine.dialect.name
