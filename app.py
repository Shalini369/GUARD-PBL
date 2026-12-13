# ==============================================================================
# File: app.py
# Description: Uiverse.io-Inspired Corporate Minimalist Web Dashboard for GUARD.
#              Pure HTTP client communicating with the decoupled FastAPI + ONNX
#              Runtime inference service (zero direct PyTorch/model imports).
#
# Core Capabilities:
#   - Real-time forensic scan via POST /api/v1/predict
#   - Live API health, ONNX Execution Provider, DB, and Storage status monitor
#   - Individual Stream Breakdown (Spatial EfficientNet-B4 vs. Frequency 2D FFT/DCT)
#   - Verdict Summary Card with REAL / FAKE badge and confidence progress bar
#   - Tri-view visual forensics (Aligned Face & BBox, 2D FFT Spectrum, Spatial Heatmap)
#   - Client-side transmission degradation simulation (JPEG + Gaussian blur via OpenCV)
#   - Paginated forensic audit history via GET /api/v1/history
# ==============================================================================

import io
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import httpx
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import streamlit as st

# Configure page layout and title (must be the first Streamlit command)
st.set_page_config(
    page_title="GUARD // AI Image Forensics Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

from src.ui.styles import inject_custom_css

API_BASE_URL = os.getenv("GUARD_API_URL", "http://127.0.0.1:8000").rstrip("/")


def fetch_api_health(api_url: str) -> Tuple[bool, Dict[str, Any]]:
    """Query GET /api/v1/health to inspect ONNX Runtime, DB, and storage status."""
    try:
        with httpx.Client(timeout=3.0) as client:
            resp = client.get(f"{api_url}/api/v1/health")
            resp.raise_for_status()
            return True, resp.json()
    except Exception as exc:
        return False, {"status": "unreachable", "error": str(exc)}


def resolve_display_image(api_url: str, artifact_url: Optional[str]) -> Any:
    """
    Render presigned S3/MinIO URLs directly from object storage in the browser
    without proxying binary blobs through FastAPI, while resolving local /static/
    paths via the API static endpoint.
    """
    if not artifact_url:
        return None
    if artifact_url.startswith(("http://", "https://")):
        return artifact_url
    try:
        with httpx.Client(timeout=15.0) as client:
            resp = client.get(f"{api_url}{artifact_url}")
            resp.raise_for_status()
            return Image.open(io.BytesIO(resp.content)).convert("RGB")
    except Exception:
        return None


def apply_transmission_degradation(
    image_rgb: np.ndarray,
    jpeg_quality: int = 100,
    blur_kernel: int = 1,
) -> np.ndarray:
    """
    Pure OpenCV simulation of social-media JPEG recompression and Gaussian blur
    without importing PyTorch or Albumentations.
    """
    degraded = image_rgb.copy()

    if jpeg_quality < 100:
        bgr = cv2.cvtColor(degraded, cv2.COLOR_RGB2BGR)
        ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
        if ok:
            dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
            if dec is not None:
                degraded = cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)

    if blur_kernel > 1:
        k = int(blur_kernel)
        if k % 2 == 0:
            k += 1
        degraded = cv2.GaussianBlur(degraded, (k, k), 0)

    return degraded


def generate_synthetic_demo_image(sample_type: str = "synthetic", sample_index: int = 0) -> np.ndarray:
    """
    Retrieves benchmark demonstration portraits from data/train/ if present,
    or falls back to a deterministic procedural calibration portrait.
    """
    base_dir = Path("data/train")
    target_sub = "fake" if sample_type == "synthetic" else "real"
    target_folder = base_dir / target_sub
    if target_folder.exists():
        disk_files = sorted(list(target_folder.glob("*.png")) + list(target_folder.glob("*.jpg")))
        if len(disk_files) > sample_index:
            disk_path = disk_files[sample_index % len(disk_files)]
            bgr = cv2.imread(str(disk_path))
            if bgr is not None:
                return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    h, w = 380, 380
    y, x = np.ogrid[:h, :w]
    cx, cy = w // 2, h // 2
    radius = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    face_radius = 110
    face_mask = np.exp(-(radius ** 2) / (2 * (face_radius ** 2)))

    base = np.zeros((h, w, 3), dtype=np.float32)
    base[:, :, 0] = face_mask * 215.0 + 30.0
    base[:, :, 1] = face_mask * 175.0 + 20.0
    base[:, :, 2] = face_mask * 155.0 + 15.0

    if sample_type == "synthetic":
        freq_grid = np.sin(2 * np.pi * x / 8.0) * np.cos(2 * np.pi * y / 8.0)
        base += freq_grid[:, :, None] * 25.0
        harmonic_ring = np.sin(2 * np.pi * radius / 16.0) * 15.0
        base += harmonic_ring[:, :, None] * face_mask[:, :, None]
    else:
        rng = np.random.default_rng(42 + sample_index)
        lighting = (x / w) * 25.0
        base += lighting[:, :, None]
        noise = rng.normal(0, 3.0, (h, w, 3)).astype(np.float32)
        base += noise

    return np.clip(base, 0, 255).astype(np.uint8)


def render_sidebar(
    api_reachable: bool,
    health_info: Dict[str, Any],
) -> Tuple[str, float, bool, bool, bool, int, int]:
    """Render sidebar controls, API telemetry, and inference sensitivity sliders."""
    st.sidebar.markdown("### Inference Service")
    api_url = st.sidebar.text_input(
        "FastAPI Endpoint",
        value=API_BASE_URL,
        help="Base URL of the GUARD FastAPI ONNX Runtime inference service.",
    ).rstrip("/")

    if api_reachable and health_info.get("model_loaded"):
        st.sidebar.markdown(
            """
            <div class="status-pill-calibrated">
                <span>●</span> ONNX Engine Ready
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.sidebar.caption(f"Version: `{health_info.get('model_version', 'guard-onnx-v1')}`")
        st.sidebar.caption(f"Provider: `{health_info.get('active_provider', 'CPUExecutionProvider')}`")
        db_state = "connected" if health_info.get("db_connected") else "disconnected"
        redis_state = "connected" if health_info.get("redis_connected") else "offline"
        batch_cfg = (
            f"{health_info.get('max_batch_size', 16)} / {health_info.get('max_batch_wait_ms', 15):.0f}ms"
            if health_info.get("batcher_active")
            else "inactive"
        )
        st.sidebar.caption(
            f"DB: `{health_info.get('db_backend', 'unknown')}` ({db_state}) | "
            f"Storage: `{health_info.get('storage_backend', 'local')}` | "
            f"Redis: `{redis_state}`"
        )
        st.sidebar.caption(
            f"Calibration: `T={health_info.get('temperature', 1.0):.3f}` | "
            f"MicroBatch: `{batch_cfg}`"
        )
    elif api_reachable:
        st.sidebar.markdown(
            """
            <div class="status-pill-untrained">
                <span>▲</span> ONNX Model Not Loaded
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.sidebar.warning(
            "API is running but ONNX model is missing.\n\n"
            "Run: `python scripts/export_onnx.py`"
        )
    else:
        st.sidebar.markdown(
            """
            <div class="status-pill-untrained">
                <span>▲</span> Inference API Offline
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.sidebar.error(
            f"Cannot reach FastAPI service at `{api_url}`.\n\n"
            "Start it with: `uvicorn api.main:app --host 0.0.0.0 --port 8000`"
        )

    st.sidebar.markdown("---")

    st.sidebar.markdown("### Detection Sensitivity")
    default_thresh = float(health_info.get("optimal_threshold", 0.50)) if api_reachable else 0.50
    default_thresh = min(max(round(default_thresh / 0.05) * 0.05, 0.10), 0.90)
    decision_thresh = st.sidebar.slider(
        "Fake Decision Threshold",
        min_value=0.10,
        max_value=0.90,
        value=default_thresh,
        step=0.05,
        help="Images with a fake probability >= this threshold are flagged as AI-Generated.",
    )
    st.sidebar.caption(
        f"Active boundary: **{decision_thresh:.2f}** "
        "(Lower = more sensitive to fakes, Higher = reduces false fakes)"
    )

    st.sidebar.markdown("---")

    st.sidebar.markdown("### Preprocessing & Cache")
    enable_face_crop = st.sidebar.checkbox(
        "Automated Face Alignment",
        value=True,
        help="Detects facial landmarks, corrects tilt, and extracts a canonical 380x380 crop.",
    )
    force_refresh = st.sidebar.checkbox(
        "Force Re-Inference (Bypass Cache)",
        value=False,
        help="Ignore SHA-256 database cache and run fresh ONNX Runtime inference.",
    )

    enable_degradation = st.sidebar.checkbox(
        "Simulate Transmission Degradation",
        value=False,
        help="Applies JPEG compression or Gaussian blur before sending to the inference API.",
    )

    jpeg_quality = 100
    blur_kernel = 1
    if enable_degradation:
        jpeg_quality = st.sidebar.slider("JPEG Compression Quality", 20, 95, 60)
        blur_kernel = st.sidebar.select_slider("Gaussian Blur Kernel", options=[1, 3, 5, 7], value=1)

    return (
        api_url,
        decision_thresh,
        enable_face_crop,
        force_refresh,
        enable_degradation,
        jpeg_quality,
        blur_kernel,
    )


def _render_degradation_charts(result_summary: Dict[str, Any]) -> None:
    """Render comparative AUC-ROC / EER degradation charts and metrics tables."""
    jpeg_sweep = result_summary.get("jpeg_sweep") or {}
    if jpeg_sweep:
        jpeg_rows = []
        for label, m in jpeg_sweep.items():
            try:
                q_val = int(str(label).split("_")[-1])
            except ValueError:
                q_val = 0
            jpeg_rows.append(
                {
                    "JPEG Quality": q_val,
                    "Label": label,
                    "AUC-ROC": float(m.get("auc_roc", 0.0)),
                    "EER": float(m.get("eer", 0.0)),
                    "F1 Score": float(m.get("f1_score", 0.0)),
                    "Accuracy": float(m.get("accuracy", 0.0)),
                }
            )
        df_jpeg = pd.DataFrame(jpeg_rows).sort_values("JPEG Quality", ascending=True)
        st.markdown("#### JPEG Compression Robustness (AUC-ROC & EER vs. Quality)")
        chart_df = df_jpeg.set_index("JPEG Quality")[["AUC-ROC", "EER", "Accuracy", "F1 Score"]]
        st.line_chart(chart_df, width="stretch")
        st.dataframe(df_jpeg, width="stretch", hide_index=True)

    for sweep_key, title in [
        ("blur_sweep", "Optical Gaussian Blur Sweep"),
        ("downscale_sweep", "Resolution Downscaling Sweep"),
    ]:
        sweep_map = result_summary.get(sweep_key) or {}
        if sweep_map:
            rows = [
                {
                    "Condition": k,
                    "AUC-ROC": float(m.get("auc_roc", 0.0)),
                    "EER": float(m.get("eer", 0.0)),
                    "F1 Score": float(m.get("f1_score", 0.0)),
                    "Accuracy": float(m.get("accuracy", 0.0)),
                }
                for k, m in sweep_map.items()
            ]
            df_sub = pd.DataFrame(rows)
            st.markdown(f"#### {title}")
            st.bar_chart(df_sub.set_index("Condition")[["AUC-ROC", "EER", "Accuracy"]], width="stretch")
            st.dataframe(df_sub, width="stretch", hide_index=True)


def render_jobs_section(api_url: str, decision_thresh: float, enable_face_crop: bool) -> None:
    """Render Batch Scan & Benchmark Jobs launcher and live Celery job poller."""
    st.markdown("### Asynchronous Batch Scan & Benchmark Jobs")

    col_batch, col_bench = st.columns(2)

    with col_batch:
        with st.container(border=True):
            st.markdown('<div class="card-title">📦 Batch Image Scan (Celery)</div>', unsafe_allow_html=True)
            batch_files = st.file_uploader(
                "Select Multiple Images for Background Inference",
                type=["jpg", "jpeg", "png", "webp", "bmp"],
                accept_multiple_files=True,
                key="batch_uploader",
            )
            if st.button("Queue Batch Scan", type="primary", disabled=not batch_files):
                files_payload = [
                    ("files", (uf.name or f"img_{i}.png", uf.getvalue(), uf.type or "image/png"))
                    for i, uf in enumerate(batch_files)
                ]
                try:
                    with httpx.Client(timeout=30.0) as client:
                        resp = client.post(
                            f"{api_url}/api/v1/jobs/batch-predict",
                            files=files_payload,
                            params={"threshold": decision_thresh, "enable_face_crop": enable_face_crop},
                        )
                        resp.raise_for_status()
                        accepted = resp.json()
                    st.session_state["active_job_id"] = accepted["job_id"]
                    st.success(f"Queued Job #{accepted['job_id']} (Task `{accepted['task_id']}`)")
                except Exception as exc:
                    st.error(f"Failed to submit batch job: {exc}")

    with col_bench:
        with st.container(border=True):
            st.markdown('<div class="card-title">📊 Benchmark & Ingestion Jobs</div>', unsafe_allow_html=True)
            job_action = st.radio(
                "Job Mode",
                options=["Robustness Evaluation", "Dataset Ingestion"],
                horizontal=True,
                label_visibility="collapsed",
            )
            if job_action == "Robustness Evaluation":
                eval_mode = st.selectbox(
                    "Evaluation Protocol",
                    options=["degradation_sweep", "in_distribution", "cross_dataset"],
                    index=0,
                )
                dataset_split = st.text_input("Dataset Directory / Split", value="data/train")
                jpeg_str = st.text_input("JPEG Qualities", value="90,70,50,30")
                if st.button("Launch Evaluation Job", type="primary"):
                    try:
                        qualities = [int(q.strip()) for q in jpeg_str.split(",") if q.strip()]
                        with httpx.Client(timeout=15.0) as client:
                            resp = client.post(
                                f"{api_url}/api/v1/jobs/evaluate",
                                json={
                                    "mode": eval_mode,
                                    "dataset_split": dataset_split,
                                    "jpeg_qualities": qualities or [90, 70, 50, 30],
                                    "blur_limits": [3, 5, 7],
                                    "downscale_scales": [0.75, 0.5],
                                    "batch_size": 8,
                                },
                            )
                            resp.raise_for_status()
                            accepted = resp.json()
                        st.session_state["active_job_id"] = accepted["job_id"]
                        st.success(f"Queued Evaluation Job #{accepted['job_id']} ({accepted['status']})")
                    except Exception as exc:
                        st.error(f"Failed to launch evaluation job: {exc}")
            else:
                ingest_dir = st.text_input("Source Dataset Directory", value="data/train")
                ingest_split = st.text_input("Target Split", value="train")
                source_model = st.text_input("Source Generator (optional)", value="")
                if st.button("Launch Dataset Ingestion", type="primary"):
                    try:
                        with httpx.Client(timeout=15.0) as client:
                            resp = client.post(
                                f"{api_url}/api/v1/jobs/ingest",
                                json={
                                    "source_dir": ingest_dir,
                                    "split": ingest_split,
                                    "source_model": source_model or None,
                                },
                            )
                            resp.raise_for_status()
                            accepted = resp.json()
                        st.session_state["active_job_id"] = accepted["job_id"]
                        st.success(f"Queued Ingestion Job #{accepted['job_id']} ({accepted['status']})")
                    except Exception as exc:
                        st.error(f"Failed to launch ingestion job: {exc}")

    st.markdown("---")
    st.markdown("#### Live Job Progress Monitor")

    default_job_id = int(st.session_state.get("active_job_id") or 1)
    col_jid, col_poll = st.columns([2, 1])
    with col_jid:
        tracked_job_id = st.number_input("Tracked Job ID", min_value=1, value=default_job_id, step=1)
        st.session_state["active_job_id"] = int(tracked_job_id)
    with col_poll:
        auto_poll = st.checkbox("Auto-Poll While Running", value=True)

    try:
        with httpx.Client(timeout=10.0) as client:
            job_resp = client.get(f"{api_url}/api/v1/jobs/{int(tracked_job_id)}")
            if job_resp.status_code == 404:
                st.info(f"No job found with ID #{int(tracked_job_id)} yet. Queue a job above to monitor progress.")
                return
            job_resp.raise_for_status()
            job_data = job_resp.json()
    except Exception as exc:
        st.info(f"Job monitor unavailable ({exc}).")
        return

    status = job_data["status"]
    pct = float(job_data.get("progress_percent", 0.0))

    j1, j2, j3, j4 = st.columns(4)
    j1.metric("Job ID", f"#{job_data['job_id']}")
    j2.metric("Type", job_data["job_type"])
    j3.metric("Status", status)
    j4.metric("Progress", f"{pct:.1f}%")

    st.progress(min(max(pct / 100.0, 0.0), 1.0), text=f"Job #{job_data['job_id']} — {status} ({pct:.1f}%)")

    if status == "FAILED":
        st.error(f"Job failed: {job_data.get('error_message', 'Unknown error')}")
    elif status == "COMPLETED":
        summary = job_data.get("result_summary") or {}
        if job_data["job_type"] == "batch_predict":
            st.success(
                f"Batch completed: {summary.get('processed', 0)}/{summary.get('total_images', 0)} images processed "
                f"({summary.get('fake_count', 0)} Fake, {summary.get('real_count', 0)} Real, "
                f"mean latency {summary.get('mean_inference_ms', 0.0):.1f} ms)."
            )
            preds = job_data.get("predictions") or []
            if preds:
                pred_rows = [
                    {
                        "ID": p.get("id"),
                        "Hash": p["image_hash"][:12],
                        "Prediction": p["prediction"],
                        "Confidence": f"{p['confidence'] * 100:.1f}%",
                        "Fake Prob": f"{p['fake_probability'] * 100:.1f}%",
                        "Alpha (α)": f"{p['alpha_weight']:.3f}",
                        "Latency (ms)": f"{p['inference_ms']:.1f}",
                    }
                    for p in preds
                ]
                st.dataframe(pred_rows, width="stretch", hide_index=True)
        elif summary.get("jpeg_sweep") or summary.get("blur_sweep") or summary.get("downscale_sweep"):
            _render_degradation_charts(summary)
        else:
            st.json(summary)
    elif auto_poll and status in {"PENDING", "RUNNING"}:
        time.sleep(1.5)
        st.rerun()


def render_telemetry_section(api_url: str) -> None:
    """Render Dataset Distribution, Redis Cache Telemetry, and EvaluationMetric history."""
    st.markdown("### Dataset & System Telemetry")

    try:
        with httpx.Client(timeout=5.0) as client:
            resp = client.get(f"{api_url}/api/v1/stats")
            resp.raise_for_status()
            stats = resp.json()
    except Exception as exc:
        st.info(f"Telemetry unavailable until FastAPI service is reachable ({exc}).")
        return

    cache_stats = stats.get("cache_stats") or {}
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Dataset Images", f"{stats.get('total_dataset_images', 0)}")
    c2.metric("Total Predictions", f"{stats.get('total_predictions', 0)}")
    c3.metric("Cache Hit Rate", f"{cache_stats.get('cache_hit_rate', 0.0) * 100:.1f}%")
    c4.metric("pHash Near-Dups", f"{stats.get('near_duplicate_hits', 0)}")
    avg_real = stats.get("avg_alpha_real")
    avg_ai = stats.get("avg_alpha_ai")
    c5.metric("Avg α (Real)", f"{avg_real:.3f}" if avg_real is not None else "—")
    c6.metric("Avg α (AI)", f"{avg_ai:.3f}" if avg_ai is not None else "—")

    st.caption(
        f"Redis Connected: `{cache_stats.get('redis_connected', False)}` | "
        f"Cache Hits: `{cache_stats.get('cache_hits', 0)}` | "
        f"Cache Misses: `{cache_stats.get('cache_misses', 0)}`"
    )

    col_ds, col_eval = st.columns(2)

    with col_ds:
        with st.container(border=True):
            st.markdown('<div class="card-title">🗄️ Dataset Provenance Distribution</div>', unsafe_allow_html=True)
            dist = stats.get("dataset_distribution") or []
            if dist:
                df_dist = pd.DataFrame(dist)
                df_dist["bucket"] = df_dist["source_dataset"] + " / " + df_dist["split"]
                pivot = df_dist.pivot_table(
                    index="bucket", columns="label", values="count", aggfunc="sum", fill_value=0
                )
                st.bar_chart(pivot, width="stretch")
                st.dataframe(df_dist, width="stretch", hide_index=True)
            else:
                st.info("No dataset images registered yet. Run `python scripts/migrate_local_data.py` or trigger ingestion.")

    with col_eval:
        with st.container(border=True):
            st.markdown('<div class="card-title">📏 EvaluationMetric Benchmark History</div>', unsafe_allow_html=True)
            eval_metrics = stats.get("evaluation_metrics") or []
            if eval_metrics:
                df_eval = pd.DataFrame(eval_metrics)
                display_cols = [
                    "job_id",
                    "dataset_name",
                    "degradation_type",
                    "degradation_level",
                    "auc_roc",
                    "eer",
                    "f1_score",
                    "accuracy",
                    "sample_count",
                ]
                st.dataframe(df_eval[display_cols], width="stretch", hide_index=True)
            else:
                st.info("No EvaluationMetric rows recorded yet. Run a benchmark job to populate metrics.")


def render_fusion_analytics_section(api_url: str) -> None:
    """Render Dynamic Gated Fusion (alpha) drift, distributions, and batching latency analytics."""
    st.markdown("### Fusion Gating (α) & Micro-Batching Analytics")

    col_ctrl1, col_ctrl2 = st.columns([1, 2])
    with col_ctrl1:
        window = st.selectbox("Aggregation Window", options=["daily", "hourly"], index=0)
    with col_ctrl2:
        st.caption("Tracks EfficientNet-B4 (Spatial, α → 1) vs. 2D FFT (Frequency, α → 0) gate weights and batch throughput.")

    try:
        with httpx.Client(timeout=5.0) as client:
            resp = client.get(f"{api_url}/api/v1/analytics/fusion", params={"window": window})
            resp.raise_for_status()
            analytics = resp.json()
    except Exception as exc:
        st.info(f"Fusion analytics unavailable until FastAPI service is reachable ({exc}).")
        return

    # Modality Drift Alerts
    alerts = analytics.get("drift_alerts") or []
    if alerts:
        for alert in alerts:
            st.warning(f"⚠️ **{alert.get('code', 'MODALITY_DRIFT')}**: {alert.get('message')}")
    else:
        st.success("✅ Balanced Dual-Stream Fusion: No modality drift detected across recent AI predictions.")

    # Batching Efficiency & Latency KPIs
    eff = analytics.get("batching_efficiency") or {}
    dom = analytics.get("dominance") or {}
    b1, b2, b3, b4, b5 = st.columns(5)
    b1.metric("Avg Batch Size", f"{eff.get('avg_batch_size', 0.0):.2f}")
    b2.metric("Batched Requests", f"{eff.get('batched_request_pct', 0.0):.1f}%")
    b3.metric("p50 Latency", f"{eff.get('p50_latency_ms', 0.0):.1f} ms")
    b4.metric("p95 Latency", f"{eff.get('p95_latency_ms', 0.0):.1f} ms")
    b5.metric("Spatial Dominant", f"{dom.get('spatial_dominant_pct', 0.0):.1f}%")

    # Alpha Distribution Histogram (Real vs AI)
    hist_data = analytics.get("alpha_histogram") or {}
    real_bins = hist_data.get("real") or []
    ai_bins = hist_data.get("ai") or []
    if real_bins and ai_bins:
        st.markdown("#### α Gate Distribution Histogram (Real vs. AI Predictions)")
        hist_df = pd.DataFrame(
            {
                "Gate Bin": [b["bin"] for b in real_bins],
                "Real (%)": [b["percentage"] for b in real_bins],
                "AI (%)": [b["percentage"] for b in ai_bins],
            }
        ).set_index("Gate Bin")
        st.bar_chart(hist_df, width="stretch")

    col_left, col_right = st.columns(2)
    with col_left:
        with st.container(border=True):
            st.markdown('<div class="card-title">📊 α Percentiles by Class</div>', unsafe_allow_html=True)
            dist = analytics.get("alpha_distribution") or {}
            dist_rows = [
                {"Group": grp.upper(), **vals}
                for grp, vals in dist.items()
                if isinstance(vals, dict) and vals.get("count", 0) > 0
            ]
            if dist_rows:
                st.dataframe(pd.DataFrame(dist_rows), width="stretch", hide_index=True)
            else:
                st.info("Run predictions to populate α percentile statistics.")

    with col_right:
        with st.container(border=True):
            st.markdown('<div class="card-title">⏱️ α Trend Over Time</div>', unsafe_allow_html=True)
            ts = analytics.get("time_series") or []
            if ts:
                df_ts = pd.DataFrame(ts)
                pivot_ts = df_ts.pivot_table(
                    index="bucket", columns="label_group", values="avg_alpha", aggfunc="mean"
                )
                st.line_chart(pivot_ts, width="stretch")
            else:
                st.info("No time-series predictions logged yet.")


def render_history_section(api_url: str) -> None:
    """Render paginated recent prediction logs retrieved from GET /api/v1/history."""
    st.markdown("### Recent Forensic Audit History")

    if "history_page" not in st.session_state:
        st.session_state.history_page = 0

    page_size = 10
    offset = st.session_state.history_page * page_size

    try:
        with httpx.Client(timeout=5.0) as client:
            resp = client.get(
                f"{api_url}/api/v1/history",
                params={"limit": page_size, "offset": offset},
            )
            resp.raise_for_status()
            history_data = resp.json()
    except Exception as exc:
        st.info(f"History unavailable until FastAPI service is reachable ({exc}).")
        return

    items = history_data.get("items", [])
    total = history_data.get("total", 0)

    if not items:
        st.info("No forensic predictions logged yet. Run an analysis above to populate history.")
        return

    display_rows = [
        {
            "ID": item["id"],
            "File / Hash": item.get("original_filename") or f"{item['image_hash'][:12]}...",
            "Verdict": item["predicted_label"],
            "Confidence": f"{item['confidence_score'] * 100:.1f}%",
            "Alpha (α)": f"{item['alpha_gate_mean']:.3f}",
            "Latency (ms)": f"{item['inference_time_ms']:.1f}",
            "Model": item["model_version"],
            "Timestamp (UTC)": (item.get("created_at") or "")[:19].replace("T", " "),
        }
        for item in items
    ]
    st.dataframe(display_rows, width="stretch", hide_index=True)

    col_prev, col_info, col_next = st.columns([1, 2, 1])
    with col_prev:
        if st.button("← Previous", disabled=(st.session_state.history_page == 0)):
            st.session_state.history_page = max(0, st.session_state.history_page - 1)
            st.rerun()
    with col_info:
        total_pages = max(1, (total + page_size - 1) // page_size)
        st.caption(
            f"Showing {offset + 1}–{min(offset + len(items), total)} of {total} predictions "
            f"(Page {st.session_state.history_page + 1}/{total_pages})"
        )
    with col_next:
        if st.button("Next →", disabled=(offset + page_size >= total)):
            st.session_state.history_page += 1
            st.rerun()


def main() -> None:
    """Main Streamlit application entry point acting as a pure HTTP client."""
    inject_custom_css()

    api_reachable, health_info = fetch_api_health(API_BASE_URL)
    (
        api_url,
        decision_thresh,
        enable_face_crop,
        force_refresh,
        enable_degradation,
        jpeg_quality,
        blur_kernel,
    ) = render_sidebar(api_reachable, health_info)

    if api_url != API_BASE_URL:
        api_reachable, health_info = fetch_api_health(api_url)

    # Corporate Header Banner
    st.markdown(
        """
        <div class="corporate-header">
            <div class="corporate-title">
                🛡️ GUARD Forensic Intelligence
            </div>
            <div class="corporate-subtitle">
                Dual-Stream Spatial-Frequency Deepfake Forensics // Decoupled ONNX Runtime Service
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_inspect, tab_jobs, tab_analytics, tab_telemetry, tab_history = st.tabs(
        [
            "🔍 Forensic Inspection",
            "📦 Batch Scan & Benchmark Jobs",
            "⚖️ Fusion & Latency Analytics",
            "📈 Dataset & System Telemetry",
            "🗂️ Prediction History",
        ]
    )

    with tab_inspect:
        with st.container(border=True):
            st.markdown('<div class="card-title">📁 Image Acquisition</div>', unsafe_allow_html=True)

            input_mode = st.radio(
                "Select Input Source Mode:",
                options=["Upload Image File", "Benchmark Preset Samples"],
                horizontal=True,
                label_visibility="collapsed",
            )

            active_image: Optional[np.ndarray] = None
            upload_filename = "sample.png"

            if input_mode == "Upload Image File":
                uploaded_file = st.file_uploader(
                    "Upload Image for Forensic Inspection",
                    type=["jpg", "jpeg", "png", "webp", "bmp"],
                    help="Supports high-resolution images up to 25MB.",
                )
                if uploaded_file is not None:
                    try:
                        pil_image = ImageOps.exif_transpose(Image.open(uploaded_file)).convert("RGB")
                        active_image = np.array(pil_image)
                        upload_filename = uploaded_file.name or "upload.png"
                    except Exception as img_err:
                        st.error(f"Failed to read image: {img_err}")
                        return
            else:
                preset_choice = st.radio(
                    "Benchmark Demonstration Presets:",
                    options=["Authentic Camera Image", "AI-Generated Diffusion Image"],
                    index=0,
                    horizontal=True,
                )
                if preset_choice == "Authentic Camera Image":
                    active_image = generate_synthetic_demo_image("authentic")
                    upload_filename = "preset_authentic.png"
                    st.caption("ℹ️ Loaded authentic synthetic portrait with natural continuous gradients.")
                else:
                    active_image = generate_synthetic_demo_image("synthetic")
                    upload_filename = "preset_synthetic.png"
                    st.caption("ℹ️ Loaded generative synthetic portrait with high-frequency lattice noise.")

        if active_image is None:
            st.info("💡 Please upload an image or choose a demo preset above to begin forensic analysis.")
        else:
            if enable_degradation and (jpeg_quality < 100 or blur_kernel > 1):
                active_image = apply_transmission_degradation(
                    active_image,
                    jpeg_quality=jpeg_quality,
                    blur_kernel=blur_kernel,
                )
                st.caption(
                    f"⚠️ Applied transmission degradation: JPEG Quality={jpeg_quality}, Blur Kernel={blur_kernel}"
                )

            # Encode RGB array to PNG bytes and invoke FastAPI POST /api/v1/predict
            buf = io.BytesIO()
            Image.fromarray(active_image).save(buf, format="PNG")
            image_bytes = buf.getvalue()

            with st.spinner("Running ONNX Runtime dual-stream forensic inference..."):
                try:
                    with httpx.Client(timeout=60.0) as client:
                        resp = client.post(
                            f"{api_url}/api/v1/predict",
                            files={"file": (upload_filename, image_bytes, "image/png")},
                            params={
                                "threshold": decision_thresh,
                                "enable_face_crop": enable_face_crop,
                                "force_refresh": force_refresh,
                            },
                        )
                        resp.raise_for_status()
                        result = resp.json()
                except Exception as api_err:
                    st.error(f"Inference API request failed: {api_err}")
                    return

            is_fake = bool(result["is_fake"])
            fake_prob = float(result["fake_probability"])
            confidence = float(result["confidence"])
            spatial_ratio = float(result["spatial_gating_ratio"])
            freq_ratio = float(result["frequency_gating_ratio"])
            inference_ms = float(result["inference_ms"])
            cached_hit = bool(result.get("cache_hit", result.get("cached", False)))
            is_near_dup = bool(result.get("is_near_duplicate", False))

            stream_data = result.get("stream_breakdown", {})
            spatial_logit = float(stream_data.get("spatial_logit", 0.0))
            spatial_prob = float(stream_data.get("spatial_prob", fake_prob))
            spatial_conf = float(stream_data.get("spatial_confidence", confidence))

            frequency_logit = float(stream_data.get("frequency_logit", 0.0))
            frequency_prob = float(stream_data.get("frequency_prob", fake_prob))
            frequency_conf = float(stream_data.get("frequency_confidence", confidence))

            # Top Telemetry Strip
            cache_label = (
                "pHash Near-Duplicate Hit"
                if (cached_hit and is_near_dup)
                else ("Redis/DB Cache Hit" if cached_hit else "Fresh ONNX Run")
            )
            batch_used = int(result.get("batch_size_used", 1))
            alpha_std = float(result.get("alpha_gate_std", 0.0))
            sp_dom_ratio = float(result.get("spatial_dominant_ratio", spatial_ratio))
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("End-to-End Latency", f"{inference_ms:.1f} ms")
            m2.metric("Alpha Gate (α)", f"{result['alpha_weight']:.3f}")
            m3.metric("Micro-Batch Size", f"{batch_used}")
            m4.metric("Cache Status", cache_label)
            m5.metric("Model Version", result["model_version"])

            # Verdict Summary Card
            st.markdown("### Forensic Verdict")
            if is_fake:
                st.markdown(
                    f"""
                    <div class="verdict-card-fake">
                        <div style="display: flex; justify-content: space-between; align-items: center;">
                            <span class="verdict-badge-fake">⚠️ FAKE / AI-GENERATED</span>
                            <span style="font-size: 1.15rem; font-weight: 800; color: #b91c1c;">
                                Certainty: {confidence * 100:.1f}%
                            </span>
                        </div>
                        <div style="margin-top: 14px; font-size: 0.95rem; color: #4b5563; line-height: 1.5;">
                            The forensic system detected synthetic generative artifacts.
                            Calculated Fake Probability: <strong>{fake_prob * 100:.2f}%</strong>
                            (Active Decision Threshold: {decision_thresh:.2f}).
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div class="verdict-card-real">
                        <div style="display: flex; justify-content: space-between; align-items: center;">
                            <span class="verdict-badge-real">✅ VERIFIED AUTHENTIC</span>
                            <span style="font-size: 1.15rem; font-weight: 800; color: #15803d;">
                                Certainty: {confidence * 100:.1f}%
                            </span>
                        </div>
                        <div style="margin-top: 14px; font-size: 0.95rem; color: #4b5563; line-height: 1.5;">
                            The image exhibits natural sensor characteristics and continuous gradients without generative noise.
                            Calculated Authentic Probability: <strong>{(1.0 - fake_prob) * 100:.2f}%</strong>
                            (Active Decision Threshold: {decision_thresh:.2f}).
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.progress(
                min(max(confidence, 0.0), 1.0),
                text=f"Forensic Decision Confidence: {confidence * 100:.1f}%",
            )

            # Visual Spatial vs. Frequency Gate (alpha) Gauge
            sp_pct = min(max(spatial_ratio * 100.0, 0.0), 100.0)
            fr_pct = max(0.0, 100.0 - sp_pct)
            with st.container(border=True):
                st.markdown(
                    '<div class="card-title">⚖️ Spatial vs. Frequency Gate (α) Gauge</div>',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f"""
                    <div style="margin: 6px 0 10px 0;">
                        <div style="display:flex; justify-content:space-between; font-size:0.88rem; font-weight:600; color:#0f172a; margin-bottom:6px;">
                            <span>🔹 Spatial (EfficientNet-B4): {sp_pct:.1f}%</span>
                            <span>α mean={result['alpha_weight']:.3f} | std={alpha_std:.3f} | α&gt;0.5={sp_dom_ratio * 100:.1f}%</span>
                            <span>🔸 Frequency (2D FFT): {fr_pct:.1f}%</span>
                        </div>
                        <div style="width:100%; height:16px; border-radius:999px; overflow:hidden; display:flex; border:1px solid #cbd5e1; background:#e2e8f0;">
                            <div style="width:{sp_pct:.2f}%; background:linear-gradient(90deg, #0284c7, #2563eb); height:100%;"></div>
                            <div style="width:{fr_pct:.2f}%; background:linear-gradient(90deg, #f97316, #ea580c); height:100%;"></div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            # Stream Breakdown Section
            st.markdown("### Stream Breakdown")
            col_str1, col_str2 = st.columns(2)

            with col_str1:
                with st.container(border=True):
                    st.markdown(
                        '<div class="card-title">🔹 Spatial Stream (EfficientNet-B4)</div>',
                        unsafe_allow_html=True,
                    )
                    st.markdown(
                        f"""
                        <div class="stream-block">
                            <div class="stream-metric-row">
                                <span class="stream-metric-label">Raw Spatial Logit</span>
                                <span class="stream-metric-value">{spatial_logit:+.4f}</span>
                            </div>
                            <div class="stream-metric-row">
                                <span class="stream-metric-label">Stream Fake Probability</span>
                                <span class="stream-metric-value">{spatial_prob * 100:.1f}%</span>
                            </div>
                            <div class="stream-metric-row">
                                <span class="stream-metric-label">Stream Confidence Score</span>
                                <span class="stream-metric-value">{spatial_conf * 100:.1f}%</span>
                            </div>
                            <div class="stream-metric-row">
                                <span class="stream-metric-label">Gated Fusion Weight</span>
                                <span class="stream-metric-value">{spatial_ratio * 100:.1f}%</span>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    st.progress(
                        min(max(spatial_prob, 0.0), 1.0),
                        text=f"Spatial Fake Likelihood: {spatial_prob * 100:.1f}%",
                    )
                    st.caption("Focuses on pixel-level facial geometry, warping, and boundary blending artifacts.")

            with col_str2:
                with st.container(border=True):
                    st.markdown(
                        '<div class="card-title">🔸 Frequency Stream (FFT / DCT)</div>',
                        unsafe_allow_html=True,
                    )
                    st.markdown(
                        f"""
                        <div class="stream-block">
                            <div class="stream-metric-row">
                                <span class="stream-metric-label">Raw Frequency Logit</span>
                                <span class="stream-metric-value">{frequency_logit:+.4f}</span>
                            </div>
                            <div class="stream-metric-row">
                                <span class="stream-metric-label">Stream Fake Probability</span>
                                <span class="stream-metric-value">{frequency_prob * 100:.1f}%</span>
                            </div>
                            <div class="stream-metric-row">
                                <span class="stream-metric-label">Stream Confidence Score</span>
                                <span class="stream-metric-value">{frequency_conf * 100:.1f}%</span>
                            </div>
                            <div class="stream-metric-row">
                                <span class="stream-metric-label">Gated Fusion Weight</span>
                                <span class="stream-metric-value">{freq_ratio * 100:.1f}%</span>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    st.progress(
                        min(max(frequency_prob, 0.0), 1.0),
                        text=f"Frequency Fake Likelihood: {frequency_prob * 100:.1f}%",
                    )
                    st.caption("Focuses on spectral anomalies, periodic lattice patterns, and generative upsampling noise.")

            # Multi-Modal Forensic Tri-View Visual Inspection
            st.markdown("### Multi-Modal Forensic Tri-View")
            col_v1, col_v2, col_v3 = st.columns(3)

            face_detected = bool(result.get("face_detected", False))
            face_bbox = result.get("face_bbox")
            aligned_img = resolve_display_image(api_url, result.get("aligned_image_url"))
            fft_img = resolve_display_image(api_url, result.get("fft_plot_url"))
            heatmap_img = resolve_display_image(api_url, result.get("heatmap_url"))

            with col_v1:
                with st.container(border=True):
                    st.markdown('<div class="card-title">1. Input & Alignment</div>', unsafe_allow_html=True)

                    annotated_display = active_image.copy()
                    if face_detected and face_bbox is not None and len(face_bbox) == 4:
                        bx, by, bw, bh = face_bbox
                        cv2.rectangle(annotated_display, (bx, by), (bx + bw, by + bh), (34, 197, 94), 3)

                    tab_crop, tab_bbox = st.tabs(["Canonical Crop", "Face Bounding Box"])
                    with tab_crop:
                        if face_detected:
                            st.caption("🟢 Aligned Canonical 380×380 Model View")
                        else:
                            st.caption("ℹ️ Center-Cropped 380×380 (No Face Detected)")
                        st.image(aligned_img if aligned_img is not None else active_image, width="stretch")

                    with tab_bbox:
                        if face_detected and face_bbox is not None:
                            st.caption(
                                f"Detected BBox: (x={face_bbox[0]}, y={face_bbox[1]}, w={face_bbox[2]}, h={face_bbox[3]})"
                            )
                        else:
                            st.caption("ℹ️ Full-Scene Source Image")
                        st.image(annotated_display, width="stretch")

            with col_v2:
                with st.container(border=True):
                    st.markdown(
                        '<div class="card-title">2. 2D FFT/DCT Magnitude Spectrum</div>',
                        unsafe_allow_html=True,
                    )
                    st.caption("Spectral Energy Distribution (Centralized Log-Magnitude)")
                    if fft_img is not None:
                        st.image(fft_img, width="stretch")
                    else:
                        st.warning("FFT spectrum artifact unavailable.")

            with col_v3:
                with st.container(border=True):
                    st.markdown(
                        '<div class="card-title">3. Spatial Activation Heatmap</div>',
                        unsafe_allow_html=True,
                    )
                    st.caption("High-Activation Forensic Discrepancy Regions")
                    if heatmap_img is not None:
                        st.image(heatmap_img, width="stretch")
                    else:
                        st.warning("Spatial heatmap artifact unavailable.")

            with st.expander("🛠️ Debug Information & API Telemetry"):
                st.json({
                    "api_endpoint": api_url,
                    "health": health_info,
                    "prediction_response": result,
                })

    with tab_jobs:
        render_jobs_section(api_url, decision_thresh, enable_face_crop)

    with tab_analytics:
        render_fusion_analytics_section(api_url)

    with tab_telemetry:
        render_telemetry_section(api_url)

    with tab_history:
        render_history_section(api_url)


if __name__ == "__main__":
    main()
