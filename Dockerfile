FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# System dependencies for OpenCV & psycopg2
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libpq5 \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY configs/ ./configs/
COPY src/ ./src/
COPY api/ ./api/
COPY scripts/ ./scripts/
COPY app.py .

RUN mkdir -p /app/checkpoints /app/outputs/uploads

EXPOSE 8000 8501
