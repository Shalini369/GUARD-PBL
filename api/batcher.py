# ==============================================================================
# File: api/batcher.py
# Description: Asynchronous micro-batching inference engine for ONNX Runtime.
#              Collects concurrent single-image requests over a bounded time
#              window (MAX_BATCH_WAIT_MS) up to MAX_BATCH_SIZE, stacks tensors
#              into [B, 3, H, W], and executes one batched session.run() call.
# ==============================================================================

import asyncio
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from src.utils.logger import app_logger

DEFAULT_MAX_BATCH_WAIT_MS = float(os.getenv("MAX_BATCH_WAIT_MS", "15"))
DEFAULT_MAX_BATCH_SIZE = int(os.getenv("MAX_BATCH_SIZE", "16"))


@dataclass
class _BatchRequest:
    tensor_chw: np.ndarray
    future: asyncio.Future
    enqueued_at: float


class AsyncMicroBatcher:
    """
    Collects concurrent inference tensors via asyncio.Queue and executes
    batched ONNX Runtime inference while isolating per-item errors and enforcing
    a strict maximum wait deadline (MAX_BATCH_WAIT_MS).
    """

    def __init__(
        self,
        session: Any,
        input_name: str,
        output_names: Sequence[str],
        max_batch_wait_ms: float = DEFAULT_MAX_BATCH_WAIT_MS,
        max_batch_size: int = DEFAULT_MAX_BATCH_SIZE,
    ):
        self.session = session
        self.input_name = input_name
        self.output_names = list(output_names)
        self.max_batch_wait_ms = max(0.5, float(max_batch_wait_ms))
        self.max_batch_size = max(1, int(max_batch_size))

        self._queue: Optional[asyncio.Queue] = None
        self._worker_task: Optional[asyncio.Task] = None
        self._running = False

        # In-memory live telemetry
        self.total_batches = 0
        self.total_items = 0
        self.last_batch_size = 0

    @property
    def is_running(self) -> bool:
        return self._running and self._worker_task is not None and not self._worker_task.done()

    async def start(self) -> None:
        """Start the background batch-collector loop on the active event loop."""
        if self.is_running:
            return
        self._queue = asyncio.Queue()
        self._running = True
        self._worker_task = asyncio.create_task(self._worker_loop(), name="guard-onnx-microbatcher")
        app_logger.info(
            f"AsyncMicroBatcher started (max_wait_ms={self.max_batch_wait_ms}, max_batch_size={self.max_batch_size})."
        )

    async def stop(self) -> None:
        """Flush pending items and shut down the background worker gracefully."""
        if not self._running:
            return
        self._running = False
        if self._queue is not None:
            await self._queue.put(None)
        if self._worker_task is not None:
            try:
                await asyncio.wait_for(self._worker_task, timeout=5.0)
            except asyncio.TimeoutError:
                self._worker_task.cancel()
            except Exception:
                pass
        self._worker_task = None
        app_logger.info("AsyncMicroBatcher stopped cleanly.")

    @staticmethod
    def _normalize_tensor(tensor: np.ndarray) -> np.ndarray:
        arr = np.asarray(tensor, dtype=np.float32)
        if arr.ndim == 4 and arr.shape[0] == 1:
            arr = arr[0]
        if arr.ndim != 3 or arr.shape[0] != 3:
            raise ValueError(f"Expected image tensor shape (3, H, W) or (1, 3, H, W), got {arr.shape}.")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Input tensor contains NaN or Inf values.")
        return np.ascontiguousarray(arr, dtype=np.float32)

    async def predict(self, tensor: np.ndarray) -> Dict[str, Any]:
        """
        Enqueue one preprocessed tensor (3, H, W) or (1, 3, H, W) and await its
        sliced ONNX inference outputs + batch telemetry.
        """
        if not self.is_running or self._queue is None:
            raise RuntimeError("AsyncMicroBatcher is not running.")

        chw = self._normalize_tensor(tensor)
        loop = asyncio.get_running_loop()
        future: asyncio.Future = loop.create_future()
        await self._queue.put(_BatchRequest(tensor_chw=chw, future=future, enqueued_at=time.perf_counter()))
        return await future

    def _run_session(self, batch_np: np.ndarray) -> Dict[str, np.ndarray]:
        ort_outputs = self.session.run(self.output_names, {self.input_name: batch_np})
        return dict(zip(self.output_names, ort_outputs))

    async def _worker_loop(self) -> None:
        assert self._queue is not None
        shutdown_requested = False

        while not shutdown_requested:
            first_item = await self._queue.get()
            if first_item is None:
                break

            batch: List[_BatchRequest] = [first_item]
            deadline = first_item.enqueued_at + (self.max_batch_wait_ms / 1000.0)

            while len(batch) < self.max_batch_size:
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    break
                try:
                    next_item = await asyncio.wait_for(self._queue.get(), timeout=remaining)
                except asyncio.TimeoutError:
                    break

                if next_item is None:
                    shutdown_requested = True
                    break
                batch.append(next_item)

            await self._process_batch(batch)

    async def _process_batch(self, batch: List[_BatchRequest]) -> None:
        valid_reqs: List[_BatchRequest] = []
        expected_shape: Optional[tuple] = None

        for req in batch:
            if req.future.cancelled():
                continue
            try:
                chw = req.tensor_chw
                if expected_shape is None:
                    expected_shape = chw.shape
                elif chw.shape != expected_shape:
                    raise ValueError(
                        f"Incompatible tensor shape {chw.shape}; expected {expected_shape}."
                    )
                valid_reqs.append(req)
            except Exception as item_exc:
                if not req.future.done():
                    req.future.set_exception(item_exc)

        if not valid_reqs:
            return

        batch_size = len(valid_reqs)
        try:
            batch_np = np.ascontiguousarray(
                np.stack([r.tensor_chw for r in valid_reqs], axis=0),
                dtype=np.float32,
            )
            t0 = time.perf_counter()
            out_map = await asyncio.to_thread(self._run_session, batch_np)
            batch_ms = (time.perf_counter() - t0) * 1000.0

            self.total_batches += 1
            self.total_items += batch_size
            self.last_batch_size = batch_size

            for idx, req in enumerate(valid_reqs):
                if req.future.done():
                    continue
                try:
                    alpha_mean = float(np.mean(out_map["alpha_weight"][idx]))
                    if "alpha_gate_std" in out_map:
                        alpha_std = float(np.asarray(out_map["alpha_gate_std"][idx]).item())
                    else:
                        alpha_std = 0.0

                    if "spatial_dominant_ratio" in out_map:
                        sp_dom_ratio = float(np.asarray(out_map["spatial_dominant_ratio"][idx]).item())
                    else:
                        sp_dom_ratio = 1.0 if alpha_mean > 0.5 else 0.0

                    item_result = {
                        "logit": float(out_map["logits"][idx, 0]),
                        "probability": float(out_map["probabilities"][idx, 0]),
                        "alpha_weight": alpha_mean,
                        "alpha_gate_std": alpha_std,
                        "spatial_dominant_ratio": sp_dom_ratio,
                        "spatial_logit": float(out_map["spatial_logit"][idx, 0]),
                        "frequency_logit": float(out_map["frequency_logit"][idx, 0]),
                        "spectrum": out_map["spectrum"][idx : idx + 1],
                        "spatial_heatmap": out_map["spatial_heatmap"][idx : idx + 1],
                        "batch_size_used": batch_size,
                        "batch_inference_ms": round(batch_ms, 3),
                    }
                    req.future.set_result(item_result)
                except Exception as slice_exc:
                    req.future.set_exception(slice_exc)
        except Exception as batch_exc:
            app_logger.error(f"AsyncMicroBatcher batch execution failed (size={batch_size}): {batch_exc}")
            for req in valid_reqs:
                if not req.future.done():
                    req.future.set_exception(batch_exc)
