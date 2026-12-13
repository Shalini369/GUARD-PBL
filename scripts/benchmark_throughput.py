# ==============================================================================
# File: scripts/benchmark_throughput.py
# Description: Asynchronous HTTP concurrency benchmark comparing sequential
#              (batch_size=1) vs. micro-batched (concurrent) throughput and p95
#              latency against FastAPI POST /api/v1/predict.
#
# Usage:
#   python scripts/benchmark_throughput.py --url http://127.0.0.1:8000 --requests 32 --concurrency 16
# ==============================================================================

import argparse
import asyncio
import io
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import httpx
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _load_sample_payloads(sample_dir: Path, count: int) -> List[bytes]:
    files = sorted(list(sample_dir.rglob("*.png")) + list(sample_dir.rglob("*.jpg")))
    payloads: List[bytes] = []
    if files:
        for i in range(count):
            img_path = files[i % len(files)]
            # Slightly perturb pixel (0,0) per request so SHA-256 differs if needed
            with Image.open(img_path) as im:
                arr = np.array(im.convert("RGB"))
            arr[0, 0, 0] = (int(arr[0, 0, 0]) + i) % 256
            buf = io.BytesIO()
            Image.fromarray(arr).save(buf, format="PNG")
            payloads.append(buf.getvalue())
    else:
        rng = np.random.default_rng(42)
        for _ in range(count):
            arr = rng.integers(0, 255, size=(380, 380, 3), dtype=np.uint8)
            buf = io.BytesIO()
            Image.fromarray(arr).save(buf, format="PNG")
            payloads.append(buf.getvalue())
    return payloads


async def _send_predict(
    client: httpx.AsyncClient,
    url: str,
    idx: int,
    img_bytes: bytes,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    resp = await client.post(
        f"{url}/api/v1/predict",
        files={"file": (f"bench_{idx:03d}.png", img_bytes, "image/png")},
        params={"force_refresh": "true"},
    )
    resp.raise_for_status()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    data = resp.json()
    return {
        "client_ms": elapsed_ms,
        "batch_size_used": int(data.get("batch_size_used", 1)),
        "server_ms": float(data.get("inference_ms", elapsed_ms)),
    }


async def run_phase(
    url: str,
    payloads: List[bytes],
    concurrency: int,
) -> Dict[str, Any]:
    sem = asyncio.Semaphore(concurrency)
    limits = httpx.Limits(max_connections=max(concurrency * 2, 20), max_keepalive_connections=max(concurrency, 10))

    async def _bounded(idx: int, data: bytes) -> Dict[str, Any]:
        async with sem:
            return await _send_predict(client, url, idx, data)

    async with httpx.AsyncClient(timeout=120.0, limits=limits) as client:
        t_start = time.perf_counter()
        results = await asyncio.gather(*[_bounded(i, b) for i, b in enumerate(payloads)])
        total_sec = time.perf_counter() - t_start

    latencies = [r["client_ms"] for r in results]
    batch_sizes = [r["batch_size_used"] for r in results]

    return {
        "requests": len(results),
        "concurrency": concurrency,
        "total_seconds": round(total_sec, 3),
        "throughput_rps": round(len(results) / max(total_sec, 1e-6), 2),
        "mean_latency_ms": round(float(np.mean(latencies)), 2),
        "p50_latency_ms": round(float(np.percentile(latencies, 50)), 2),
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2),
        "avg_batch_size": round(float(np.mean(batch_sizes)), 2),
        "max_batch_size": int(max(batch_sizes)),
    }


async def run_benchmark(
    url: str,
    num_requests: int = 16,
    concurrency: int = 8,
    sample_dir: Path = Path("data/train"),
) -> Dict[str, Any]:
    url = url.rstrip("/")
    payloads = _load_sample_payloads(sample_dir, num_requests)

    # Warm-up request
    async with httpx.AsyncClient(timeout=60.0) as client:
        await _send_predict(client, url, 0, payloads[0])

    seq_stats = await run_phase(url, payloads, concurrency=1)
    batched_stats = await run_phase(url, payloads, concurrency=concurrency)
    speedup = round(
        batched_stats["throughput_rps"] / max(seq_stats["throughput_rps"], 1e-6), 2
    )

    report = {
        "target_url": url,
        "sequential": seq_stats,
        "micro_batched": batched_stats,
        "throughput_speedup_x": speedup,
    }
    print("\n" + "=" * 72)
    print(" GUARD ASYNC MICRO-BATCHING THROUGHPUT BENCHMARK")
    print("=" * 72)
    print(f" Sequential (c=1)      : {seq_stats['throughput_rps']:.2f} req/s | p95={seq_stats['p95_latency_ms']:.1f} ms | avg_batch={seq_stats['avg_batch_size']}")
    print(f" Micro-Batched (c={concurrency:<2})   : {batched_stats['throughput_rps']:.2f} req/s | p95={batched_stats['p95_latency_ms']:.1f} ms | avg_batch={batched_stats['avg_batch_size']} (max={batched_stats['max_batch_size']})")
    print(f" Throughput Speedup    : {speedup:.2f}x")
    print("=" * 72 + "\n")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark sequential vs. micro-batched FastAPI inference throughput."
    )
    parser.add_argument("--url", type=str, default="http://127.0.0.1:8000", help="FastAPI base URL.")
    parser.add_argument("--requests", type=int, default=16, help="Requests per phase.")
    parser.add_argument("--concurrency", type=int, default=8, help="Concurrent clients for batched phase.")
    parser.add_argument("--sample-dir", type=Path, default=Path("data/train"), help="Sample image folder.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    asyncio.run(
        run_benchmark(
            url=args.url,
            num_requests=args.requests,
            concurrency=args.concurrency,
            sample_dir=args.sample_dir,
        )
    )


if __name__ == "__main__":
    main()
