# GUARD: Generalizable Universal AI-generated & Real-image Detector

[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

GUARD is an end-to-end multi-modal deepfake and AI-generated image detection framework. By fusing spatial pixel-level forensics with frequency-domain spectral analysis through adaptive gated attention, GUARD delivers high generalization accuracy across GANs, Diffusion models, and varied social media degradations.

---

## 🏛️ Architecture Overview

```
                      +-----------------------------+
                      |         Input Image         |
                      +-----------------------------+
                                     |
                                     v
                      +-----------------------------+
                      | Face Alignment & Extraction |
                      | (Margin Padding & Tilt Fix) |
                      +-----------------------------+
                                     |
                 +-------------------+-------------------+
                 |                                       |
                 v                                       v
   +---------------------------+           +---------------------------+
   |      SPATIAL STREAM       |           |     FREQUENCY STREAM      |
   |     EfficientNet-B4       |           |   2D FFT + Residual CNN   |
   |    (RGB Pixel Seams)      |           | (Spectral Grid Anomalies) |
   +---------------------------+           +---------------------------+
                 | (1792-d)                              | (512-d)
                 +-------------------+-------------------+
                                     |
                                     v
                      +-----------------------------+
                      |    DYNAMIC GATED FUSION     |
                      |  α * Spatial + (1-α) * Freq |
                      +-----------------------------+
                                     | (1024-d)
                                     v
                      +-----------------------------+
                      |     CLASSIFICATION HEAD     |
                      |   (BCE Logit & Sigmoid P)   |
                      +-----------------------------+
                                     |
                                     v
                      +-----------------------------+
                      |  Real vs Fake + Confidence  |
                      +-----------------------------+
```

1. **Input & Face Alignment (`src/preprocessing/face_aligner.py`)**:
   - Automated facial landmark tracking, eye-based tilt alignment, and 25% boundary expansion.
   - Preserves hairline, ears, and jaw blending seams; includes aspect-preserving center-crop fallback for non-facial images.
2. **Spatial Stream (`src/models/spatial_stream.py`)**:
   - Backbone: **EfficientNet-B4** via `timm` with Squeeze-and-Excitation attention.
   - Extracts 1792-d global feature vectors and 2D spatial feature maps.
3. **Frequency Stream (`src/models/frequency_stream.py`)**:
   - Differentiable in-graph 2D Fast Fourier Transform (FFT) with logarithmic magnitude compression.
   - 4-stage Residual CNN (`32 -> 64 -> 128 -> 256`) outputting 512-d spectral representations.
4. **Adaptive Gated Fusion (`src/models/fusion.py`)**:
   - Computes dynamic element-wise gating coefficients $\alpha \in [0, 1]$ to weight spatial vs spectral evidence.
5. **Classification Head (`src/models/classification_head.py`)**:
   - Multi-stage MLP with `LayerNorm` and `Dropout` producing calibrated probabilities.
6. **Training-Time Augmentations (`src/data/augmentations.py`)**:
   - Albumentations pipeline simulating JPEG recompression, optical blur, sensor noise, downsampling, and affine rotation.
7. **Evaluation Protocol (`src/engine/evaluator.py`)**:
   - In-distribution validation (FF++), cross-dataset generalization (Celeb-DF, DFDC), and degradation sweeps.
8. **Decoupled FastAPI + ONNX Runtime Inference Service (`api/`) & Celery Worker (`src/worker/`)**:
   - Loads `FaceAligner` and `onnxruntime.InferenceSession` once per API/worker process via FastAPI `lifespan` and Celery `@worker_process_init.connect`.
   - SHA-256 content-hash deduplication & caching backed by PostgreSQL (SQLite fallback) and S3/MinIO object storage (`outputs/uploads/` local fallback).
   - Exposes `POST /api/v1/predict`, `GET /api/v1/health`, `GET /api/v1/history`, `GET /api/v1/artifacts/{path}`, plus non-blocking `202 Accepted` background job endpoints (`POST /api/v1/jobs/batch-predict`, `POST /api/v1/jobs/evaluate`, `POST /api/v1/jobs/ingest`, `GET /api/v1/jobs/{job_id}`).
9. **Futuristic Tech UI Dashboard (`app.py`)**:
   - Glassmorphism styling inspired by Uiverse.io, acting as a pure HTTP client over `httpx`.
   - Live forensic analysis, 2D FFT magnitude spectrum, spatial activation overlays, transmission degradation simulation, asynchronous batch scans & degradation charts, and paginated prediction history.

---

## 📁 Repository Structure

```
guard-pbl/
├── api/
│   ├── __init__.py
│   ├── main.py                   # FastAPI ONNX Runtime inference microservice
│   └── schemas.py                # Pydantic request/response contracts
├── configs/
│   ├── __init__.py               # Configuration exports
│   └── config.py                 # Central configuration dataclasses
├── scripts/
│   └── export_onnx.py            # PyTorch -> ONNX (opset 17+) export & FP32/FP16 parity check
├── src/
│   ├── db/
│   │   ├── __init__.py
│   │   ├── database.py           # SQLAlchemy engine & session (PostgreSQL / SQLite fallback)
│   │   ├── models.py             # PredictionLog & DatasetImage ORM models
│   │   └── storage.py            # S3 / MinIO client with local filesystem fallback
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   └── face_aligner.py       # Face detection, eye alignment, margin padding
│   ├── models/
│   │   ├── __init__.py
│   │   ├── spatial_stream.py     # EfficientNet-B4 spatial backbone
│   │   ├── frequency_stream.py   # ONNX-safe 2D FFT/DCT + Residual CNN frequency backbone
│   │   ├── fusion.py             # Dynamic Gated Attention Fusion block
│   │   ├── classification_head.py# MLP Real/Fake classification head
│   │   └── guard_model.py        # Master end-to-end GUARD detector
│   ├── data/
│   │   ├── __init__.py
│   │   ├── augmentations.py      # Albumentations training & sweep pipelines
│   │   └── dataset.py            # PyTorch Dataset & DataLoader abstractions
│   ├── engine/
│   │   ├── __init__.py
│   │   ├── trainer.py            # Optimization, AMP, CosineAnnealing, Checkpoints
│   │   └── evaluator.py          # Benchmark evaluation suite
│   ├── ui/
│   │   ├── __init__.py
│   │   ├── styles.py             # Uiverse.io futuristic glassmorphism CSS
│   │   └── visualizations.py     # 2D FFT & spatial activation overlays
│   └── utils/
│       ├── __init__.py
│       ├── seed.py               # Deterministic seed synchronization
│       ├── device.py             # Compute device detection & telemetry
│       ├── logger.py             # Formatted file & console logger
│       └── metrics.py            # AUC-ROC, EER, F1, Accuracy metrics
├── data/                         # Dataset directory (raw, processed, benchmarks)
├── checkpoints/                  # Trained PyTorch (.pth) and exported ONNX (.onnx) models
├── outputs/                      # Saved diagnostic plots, SQLite DB, and local upload cache
├── Dockerfile                    # Shared container image for API & UI services
├── docker-compose.yml            # Full stack: FastAPI, Streamlit, PostgreSQL, MinIO
├── train.py                      # Training CLI entry point
├── evaluate.py                   # Evaluation CLI entry point
├── app.py                        # Pure HTTP client Streamlit Tech Dashboard
└── requirements.txt              # Project dependencies
```

---

## 🚀 Quickstart Guide

### 1. Environment Setup
```bash
# Miniforge / Conda environment
conda activate guard-env
pip install -r requirements.txt
```

### 2. Export Trained Weights to ONNX
Export `checkpoints/guard_best.pth` to `checkpoints/guard_model.onnx` (opset 17+ with dynamic `batch_size`) and run numerical parity verification against PyTorch (`torch.no_grad()`):
```bash
python scripts/export_onnx.py --checkpoint checkpoints/guard_best.pth --output checkpoints/guard_model.onnx
```

### 2.5. Apply Database Migrations & Migrate Local Datasets
Apply the Alembic schema migrations and seed existing local images (`data/processed`, `data/benchmarks`, `data/train`) into structured S3/MinIO (or local `/static` fallback) storage with SHA-256 + perceptual hash deduplication and pre-aligned face crops:
```bash
# Apply version-controlled Alembic schema migrations
alembic upgrade head

# Migrate local datasets into object storage and dataset_images
python scripts/migrate_local_data.py --dirs data/processed data/benchmarks data/train

# Fit scalar temperature T and optimal EER threshold into ModelRegistry
python scripts/calibrate_model.py --split val --model-version guard-onnx-v1
```

### 3. Run the Decoupled Stack Locally (SQLite + Local Storage Fallback)
Start the FastAPI ONNX inference service in terminal 1:
```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
```
Start the Celery background worker in terminal 2 (requires Redis at `REDIS_URL`, or set `CELERY_TASK_ALWAYS_EAGER=true` for local testing without Redis):
```bash
celery -A src.worker.celery_app worker --loglevel=info --pool=solo
```
Start the Streamlit UI dashboard in terminal 3:
```bash
streamlit run app.py
```
- **FastAPI Docs:** `http://localhost:8000/docs`
- **Health Check:** `http://localhost:8000/api/v1/health`
- **Streamlit UI:** `http://localhost:8501`

### 4. Run Full Stack with Docker Compose (FastAPI + Celery + Redis + Streamlit + PostgreSQL + MinIO)
Ensure `checkpoints/guard_model.onnx` has been exported first (Step 2), then launch all services:
```bash
docker compose up --build
```
- **FastAPI Service:** `http://localhost:8000`
- **Streamlit Dashboard:** `http://localhost:8501`
- **MinIO Console:** `http://localhost:9001` (`minioadmin` / `minioadmin`)
- **PostgreSQL:** `localhost:5432` (`guard` / `guard_secret` / `guard_db`)

### 5. Database & WebDataset Training
```bash
# Stream pre-aligned face crops from PostgreSQL + S3/MinIO with local disk LRU caching
python train.py --data-backend db_stream --source-datasets FF++ Celeb-DF --epochs 50 --batch-size 16 --lr 1e-4

# Optional: Pack DB splits into sequential WebDataset .tar shards for high-throughput training
python scripts/pack_shards.py --split train --samples-per-shard 1000
python train.py --data-backend webdataset --epochs 50 --batch-size 16 --lr 1e-4
```

### 6. Database-Backed Benchmark Evaluation
```bash
# In-distribution testing (streams split='test' and writes to EvaluationMetric)
python evaluate.py --mode in_distribution --data-backend db_stream --split test

# Cross-dataset generalization testing (streams split='benchmark' across FF++, Celeb-DF, DFDC)
python evaluate.py --mode cross_dataset --data-backend db_stream --split benchmark

# Robustness degradation sweep (JPEG 90-30, blur, scaling)
python evaluate.py --mode degradation_sweep --data-backend db_stream --split test
```

### 7. Micro-Batching Tuning & Throughput Benchmarking
The FastAPI service uses `AsyncMicroBatcher` (`api/batcher.py`) to batch concurrent cache-miss requests into single `onnxruntime.InferenceSession.run()` calls:
- `MAX_BATCH_WAIT_MS` (default `15`): Maximum collection window (in ms) before flushing a partial batch. Keeps isolated single-request overhead under 15 ms.
- `MAX_BATCH_SIZE` (default `16`): Maximum number of images stacked per ONNX forward pass (`[B, 3, 380, 380]`).

Benchmark sequential (`batch_size=1`) vs. concurrent micro-batched throughput and inspect `GET /api/v1/analytics/fusion`:
```bash
python scripts/benchmark_throughput.py --url http://127.0.0.1:8000 --requests 16 --concurrency 8
```
## Model Weights
[Download guard_best.pth (116MB)](https://drive.google.com/file/d/1YhTbu3HncIBEllfH-vvzKN_kJEyu2hJV/view?usp=drive_link) and place it inside the `checkpoints/` folder.