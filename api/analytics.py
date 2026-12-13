# ==============================================================================
# File: api/analytics.py
# Description: SQL-backed analytics for Dynamic Gated Fusion (alpha) drift,
#              spatial vs. frequency dominance, and micro-batching latency/efficiency.
# ==============================================================================

from typing import Any, Dict, List, Optional

import numpy as np
from sqlalchemy import func
from sqlalchemy.orm import Session

from configs.config import default_config
from src.db.models import PredictionLog


def _normalize_label_group(predicted_label: str) -> str:
    norm = (predicted_label or "").strip().lower()
    if norm in {"real", "authentic", "0"}:
        return "real"
    return "ai"


def _compute_distribution(values: List[float]) -> Dict[str, Any]:
    if not values:
        return {
            "count": 0,
            "mean": None,
            "std": None,
            "min": None,
            "p25": None,
            "p50": None,
            "p75": None,
            "p95": None,
            "max": None,
        }
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean": round(float(np.mean(arr)), 4),
        "std": round(float(np.std(arr)), 4),
        "min": round(float(np.min(arr)), 4),
        "p25": round(float(np.percentile(arr, 25)), 4),
        "p50": round(float(np.percentile(arr, 50)), 4),
        "p75": round(float(np.percentile(arr, 75)), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
        "max": round(float(np.max(arr)), 4),
    }


def _compute_alpha_histogram(values: List[float]) -> List[Dict[str, Any]]:
    bins = [
        ("0.00-0.25 (Freq Heavy)", 0.0, 0.25, False),
        ("0.25-0.50 (Freq Leaning)", 0.25, 0.50, False),
        ("0.50-0.75 (Spatial Leaning)", 0.50, 0.75, False),
        ("0.75-1.00 (Spatial Heavy)", 0.75, 1.00, True),
    ]
    total = len(values)
    result: List[Dict[str, Any]] = []
    for label, lo, hi, inclusive_hi in bins:
        if inclusive_hi:
            cnt = sum(1 for v in values if lo <= v <= hi)
        else:
            cnt = sum(1 for v in values if lo <= v < hi)
        result.append(
            {
                "bin": label,
                "range": [lo, hi],
                "count": cnt,
                "percentage": round((cnt / total) * 100.0, 2) if total > 0 else 0.0,
            }
        )
    return result


def compute_fusion_analytics(
    db: Session,
    window: str = "daily",
    model_version: Optional[str] = None,
    recent_drift_window: int = 50,
) -> Dict[str, Any]:
    """
    Aggregate PredictionLog rows via SQL + percentile analysis to report:
      - Alpha distribution grouped by predicted_label (real vs ai) & model_version
      - Time-windowed (hourly/daily) alpha trend
      - Alpha histogram bins & spatial vs. frequency dominance percentages
      - Modality drift alerts on recent AI predictions (alpha < 0.25 or > 0.75)
      - Micro-batching efficiency (avg batch size, batched %, p50/p95 latency)
    """
    dialect = db.bind.dialect.name if db.bind is not None else "sqlite"

    # 1. SQL Aggregation grouped by predicted_label and model_version
    summary_q = db.query(
        PredictionLog.predicted_label,
        PredictionLog.model_version,
        func.count(PredictionLog.id).label("cnt"),
        func.avg(PredictionLog.alpha_gate_mean).label("avg_alpha"),
        func.min(PredictionLog.alpha_gate_mean).label("min_alpha"),
        func.max(PredictionLog.alpha_gate_mean).label("max_alpha"),
        func.avg(PredictionLog.inference_time_ms).label("avg_latency_ms"),
        func.avg(PredictionLog.batch_size_used).label("avg_batch_size"),
    )
    if model_version:
        summary_q = summary_q.filter(PredictionLog.model_version == model_version)

    sql_groups = (
        summary_q.group_by(PredictionLog.predicted_label, PredictionLog.model_version)
        .order_by(PredictionLog.model_version, PredictionLog.predicted_label)
        .all()
    )

    grouped_summary = [
        {
            "label_group": _normalize_label_group(r.predicted_label),
            "predicted_label": r.predicted_label,
            "model_version": r.model_version,
            "count": int(r.cnt),
            "avg_alpha": round(float(r.avg_alpha), 4) if r.avg_alpha is not None else None,
            "min_alpha": round(float(r.min_alpha), 4) if r.min_alpha is not None else None,
            "max_alpha": round(float(r.max_alpha), 4) if r.max_alpha is not None else None,
            "avg_latency_ms": round(float(r.avg_latency_ms), 3) if r.avg_latency_ms is not None else None,
            "avg_batch_size": round(float(r.avg_batch_size), 2) if r.avg_batch_size is not None else 1.0,
        }
        for r in sql_groups
    ]

    # 2. SQL Time-window aggregation (hourly or daily)
    if dialect == "postgresql":
        trunc_unit = "hour" if window == "hourly" else "day"
        bucket_expr = func.to_char(
            func.date_trunc(trunc_unit, PredictionLog.created_at),
            "YYYY-MM-DD HH24:00" if window == "hourly" else "YYYY-MM-DD",
        )
    else:
        fmt = "%Y-%m-%d %H:00" if window == "hourly" else "%Y-%m-%d"
        bucket_expr = func.strftime(fmt, PredictionLog.created_at)

    time_q = db.query(
        bucket_expr.label("bucket"),
        PredictionLog.predicted_label,
        func.count(PredictionLog.id).label("cnt"),
        func.avg(PredictionLog.alpha_gate_mean).label("avg_alpha"),
        func.avg(PredictionLog.inference_time_ms).label("avg_latency_ms"),
    )
    if model_version:
        time_q = time_q.filter(PredictionLog.model_version == model_version)

    time_rows = (
        time_q.group_by(bucket_expr, PredictionLog.predicted_label)
        .order_by(bucket_expr.asc())
        .all()
    )
    time_series = [
        {
            "bucket": str(r.bucket),
            "label_group": _normalize_label_group(r.predicted_label),
            "count": int(r.cnt),
            "avg_alpha": round(float(r.avg_alpha), 4) if r.avg_alpha is not None else None,
            "avg_latency_ms": round(float(r.avg_latency_ms), 3) if r.avg_latency_ms is not None else None,
        }
        for r in time_rows
    ]

    # 3. Fetch raw telemetry columns for exact percentiles, histograms, dominance, & drift
    raw_q = db.query(
        PredictionLog.predicted_label,
        PredictionLog.model_version,
        PredictionLog.alpha_gate_mean,
        PredictionLog.spatial_dominant_ratio,
        PredictionLog.inference_time_ms,
        PredictionLog.batch_inference_ms,
        PredictionLog.batch_size_used,
        PredictionLog.cache_hit,
    ).order_by(PredictionLog.created_at.desc(), PredictionLog.id.desc())
    if model_version:
        raw_q = raw_q.filter(PredictionLog.model_version == model_version)

    rows = raw_q.all()

    all_alphas = [float(r.alpha_gate_mean) for r in rows]
    real_alphas = [float(r.alpha_gate_mean) for r in rows if _normalize_label_group(r.predicted_label) == "real"]
    ai_alphas = [float(r.alpha_gate_mean) for r in rows if _normalize_label_group(r.predicted_label) == "ai"]

    # Dominance percentages (alpha > 0.5 => spatial dominant; <= 0.5 => frequency dominant)
    total_n = len(all_alphas)
    spatial_dom_count = sum(1 for a in all_alphas if a > 0.5)
    freq_dom_count = total_n - spatial_dom_count
    spatial_dominant_pct = round((spatial_dom_count / total_n) * 100.0, 2) if total_n > 0 else 0.0
    frequency_dominant_pct = round((freq_dom_count / total_n) * 100.0, 2) if total_n > 0 else 0.0

    # Modality drift alerts on recent AI predictions
    recent_ai = ai_alphas[: max(1, recent_drift_window)]
    drift_alerts: List[Dict[str, Any]] = []
    if len(recent_ai) >= 5:
        recent_mean = float(np.mean(recent_ai))
        freq_heavy_frac = sum(1 for a in recent_ai if a < 0.25) / len(recent_ai)
        spatial_heavy_frac = sum(1 for a in recent_ai if a > 0.75) / len(recent_ai)

        if recent_mean < 0.25 or freq_heavy_frac >= 0.50:
            drift_alerts.append(
                {
                    "severity": "warning",
                    "code": "FREQUENCY_HEAVY_DRIFT",
                    "message": (
                        f"Recent AI predictions rely heavily on frequency artifacts "
                        f"(mean α={recent_mean:.3f}, {freq_heavy_frac * 100:.1f}% with α < 0.25)."
                    ),
                    "recent_ai_mean_alpha": round(recent_mean, 4),
                    "sample_size": len(recent_ai),
                }
            )
        if recent_mean > 0.75 or spatial_heavy_frac >= 0.50:
            drift_alerts.append(
                {
                    "severity": "warning",
                    "code": "SPATIAL_HEAVY_DRIFT",
                    "message": (
                        f"Recent AI predictions rely heavily on spatial pixel seams "
                        f"(mean α={recent_mean:.3f}, {spatial_heavy_frac * 100:.1f}% with α > 0.75)."
                    ),
                    "recent_ai_mean_alpha": round(recent_mean, 4),
                    "sample_size": len(recent_ai),
                }
            )

    # Batching efficiency & latency percentiles (excluding cached hits for inference latency when available)
    latencies = [float(r.inference_time_ms) for r in rows]
    non_cached_rows = [r for r in rows if not r.cache_hit]
    batch_sizes = [int(r.batch_size_used or 1) for r in non_cached_rows] or [1] if rows else []
    batch_exec_ms = [float(r.batch_inference_ms) for r in non_cached_rows if r.batch_inference_ms is not None]

    batching_efficiency = {
        "total_predictions": total_n,
        "uncached_inferences": len(non_cached_rows),
        "avg_batch_size": round(float(np.mean(batch_sizes)), 2) if batch_sizes else 0.0,
        "max_batch_size_used": int(max(batch_sizes)) if batch_sizes else 0,
        "batched_request_pct": round(
            (sum(1 for b in batch_sizes if b > 1) / len(batch_sizes)) * 100.0, 2
        )
        if batch_sizes
        else 0.0,
        "mean_latency_ms": round(float(np.mean(latencies)), 3) if latencies else 0.0,
        "p50_latency_ms": round(float(np.percentile(latencies, 50)), 3) if latencies else 0.0,
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 3) if latencies else 0.0,
        "mean_batch_inference_ms": round(float(np.mean(batch_exec_ms)), 3) if batch_exec_ms else 0.0,
    }

    return {
        "window": window,
        "model_version_filter": model_version,
        "grouped_summary": grouped_summary,
        "time_series": time_series,
        "alpha_distribution": {
            "overall": _compute_distribution(all_alphas),
            "real": _compute_distribution(real_alphas),
            "ai": _compute_distribution(ai_alphas),
        },
        "alpha_histogram": {
            "overall": _compute_alpha_histogram(all_alphas),
            "real": _compute_alpha_histogram(real_alphas),
            "ai": _compute_alpha_histogram(ai_alphas),
        },
        "dominance": {
            "spatial_dominant_pct": spatial_dominant_pct,
            "frequency_dominant_pct": frequency_dominant_pct,
            "spatial_dominant_count": spatial_dom_count,
            "frequency_dominant_count": freq_dom_count,
        },
        "drift_alerts": drift_alerts,
        "batching_efficiency": batching_efficiency,
    }
