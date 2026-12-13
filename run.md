# Step-by-Step Guide to Running GUARD

This guide walks through setting up, starting, and verifying the decoupled **GUARD** stack (FastAPI + ONNX Runtime + AsyncMicroBatcher + Celery/Redis + PostgreSQL/SQLite + S3/MinIO + Streamlit).

---

## Prerequisites

- **Conda / Miniforge** with the `guard-env` Python 3.11 environment (or Python 3.11+ virtualenv)
- **PyTorch checkpoint:** `checkpoints/guard_best.pth`
- *(Optional for Option B)* **Docker Desktop** with Docker Compose

---

## Step 1: Activate Environment & Install Dependencies

Open PowerShell in the project root (`c:\src\guard-pbl`):

```powershell
conda activate guard-env
pip install -r requirements.txt
```

---

## Step 2: Export the ONNX Model

Export `checkpoints/guard_best.pth` to `checkpoints/guard_model.onnx` (opset 17, dynamic batch size) and verify FP32/FP16 numerical parity:

```powershell
python scripts/export_onnx.py --checkpoint checkpoints/guard_best.pth --output checkpoints/guard_model.onnx
```

*(Note: If `checkpoints/guard_model.onnx` is already present, you can skip this step unless you retrained the PyTorch weights.)*

---

## Step 3: Initialize Database Schema, Seed Datasets & Calibrate

Run Alembic migrations, migrate local datasets into the database + storage layer, and calibrate temperature scaling (`T`) and the EER threshold into `model_registry`:

```powershell
# 1. Apply schema migrations (defaults to outputs/guard.db if DATABASE_URL is unset)
alembic upgrade head

# 2. Migrate local images into DatasetImage and storage (skips duplicates automatically)
python scripts/migrate_local_data.py --dirs data/processed data/benchmarks data/train

# 3. Fit temperature scaling and optimal EER threshold
python scripts/calibrate_model.py --split val --fallback-split train
```

---

## Step 4: Run the Application

Choose **Option A** to run directly on your machine (zero external services required via SQLite + local storage fallback) or **Option B** for the full containerized stack.

### Option A: Run Locally in PowerShell (SQLite + Local Storage)

1. **Terminal 1 — Start the FastAPI ONNX Inference Service:**

   *(If you do not have a local Redis server running and want background batch/evaluation jobs from the UI to execute inline, set `CELERY_TASK_ALWAYS_EAGER=true` first.)*

   ```powershell
   conda activate guard-env
   $env:CELERY_TASK_ALWAYS_EAGER = "true"
   uvicorn api.main:app --host 127.0.0.1 --port 8000
   ```

2. **Terminal 2 — Start the Streamlit Forensic Dashboard:**

   ```powershell
   conda activate guard-env
   streamlit run app.py
   ```

3. **Terminal 3 *(Optional — only if running a local Redis server instead of `CELERY_TASK_ALWAYS_EAGER=true`)*:**

   ```powershell
   conda activate guard-env
   celery -A src.worker.celery_app worker --loglevel=info --pool=solo
   ```

4. **Open in Your Browser:**
   - **Streamlit Dashboard:** http://localhost:8501
   - **FastAPI Docs (Swagger UI):** http://127.0.0.1:8000/docs
   - **Health Check:** http://127.0.0.1:8000/api/v1/health

---

### Option B: Run the Full Stack with Docker Compose

Runs **PostgreSQL**, **Redis**, **MinIO (S3)**, **FastAPI (`api`)**, **Celery Worker (`celery-worker`)**, and **Streamlit (`ui`)** together:

1. **Build and start all containers:**

   ```powershell
   docker compose up --build
   ```

2. **Apply Alembic migrations & seed datasets into PostgreSQL + MinIO** *(in a second terminal on first run)*:

   ```powershell
   docker compose exec api alembic upgrade head
   docker compose exec api python scripts/migrate_local_data.py --dirs data/processed data/benchmarks data/train
   docker compose exec api python scripts/calibrate_model.py --split val --fallback-split train
   docker compose exec api python -c "import httpx; print(httpx.post('http://127.0.0.1:8000/api/v1/calibration/reload').json())"
   ```

3. **Open Service URLs:**
   - **Streamlit Dashboard:** http://localhost:8501
   - **FastAPI Service & Docs:** http://localhost:8000/docs
   - **MinIO Object Storage Console:** http://localhost:9001 (`minioadmin` / `minioadmin`)
   - **PostgreSQL:** `localhost:5432` (user: `guard`, password: `guard_secret`, db: `guard_db`)

---

## Step 5: Verify Everything Works

1. Check API health in PowerShell:

   ```powershell
   Invoke-RestMethod http://127.0.0.1:8000/api/v1/health
   ```

   Confirm `"status": "healthy"`, `"model_loaded": true`, `"db_connected": true`, and `"batcher_active": true`.

2. In the Streamlit UI (http://localhost:8501):
   - **🔍 Forensic Inspection:** Choose **Benchmark Preset Samples** or upload an image to view the verdict, **Spatial vs. Frequency Gate (α) Gauge**, stream breakdown, 2D FFT spectrum, and spatial activation heatmap.
   - **📦 Batch Scan & Benchmark Jobs:** Upload multiple images for a batch scan or run a robustness degradation sweep (`JPEG 90 -> 30`, blur, downscaling).
   - **⚖️ Fusion & Latency Analytics:** Inspect α distributions, drift alerts, and micro-batching latency metrics.
   - **📈 Dataset & System Telemetry:** Inspect dataset provenance counts, cache hit rates, and `EvaluationMetric` benchmark history.
   - **🗂️ Prediction History:** Browse paginated historical scans.

---

## Step 6: Optional Training, Evaluation & Benchmarking Commands

- **Train from PostgreSQL/SQLite + S3/local storage (with local disk LRU epoch cache):**
  ```powershell
  python train.py --data-backend db_stream --epochs 10 --batch-size 16 --balanced-sampling
  ```
- **Pack dataset splits into WebDataset `.tar` shards and train with `webdataset`:**
  ```powershell
  python scripts/pack_shards.py --split train --samples-per-shard 1000
  python train.py --data-backend webdataset --epochs 10 --batch-size 16
  ```
- **Run DB-backed benchmark evaluation (persists directly to `EvaluationMetric`):**
  ```powershell
  python evaluate.py --mode in_distribution --data-backend db_stream --split test
  python evaluate.py --mode cross_dataset --data-backend db_stream --split benchmark
  python evaluate.py --mode degradation_sweep --data-backend db_stream --split test
  ```
- **Benchmark sequential vs. micro-batched API throughput** *(while `uvicorn` is running)*:
  ```powershell
  python scripts/benchmark_throughput.py --url http://127.0.0.1:8000 --requests 16 --concurrency 8
  ```

---

## Troubleshooting

- **Port `8000` or `8501` already in use:** Change ports with `--port 8001` on `uvicorn` and `--server.port 8502` on `streamlit`, and set `$env:GUARD_API_URL = "http://127.0.0.1:8001"` before launching Streamlit.
- **Background jobs fail with `503 Celery/Redis task queue unavailable` locally:** Either start Redis + the Celery worker, or set `$env:CELERY_TASK_ALWAYS_EAGER = "true"` in the terminal running `uvicorn`.
- **Reset local SQLite database & re-migrate:** Delete `outputs/guard.db` and re-run Step 3 (`alembic upgrade head` + `scripts/migrate_local_data.py` + `scripts/calibrate_model.py`).
