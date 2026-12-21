"""Windows-safe single-background-thread pinned prefetcher with optional async CUDA copy stream.

Avoids `multiprocessing.spawn` duplication of large in-memory feature stores (`~10+ GiB`)
while overlapping CPU collation and PCIe H2D copies with GPU compute.
"""

from __future__ import annotations

import queue
import threading
import time
from typing import Any, Iterable, Iterator

import torch

_SENTINEL = object()


def _pin_and_transfer(
    obj: Any,
    *,
    device: torch.device,
    is_cuda: bool,
    copy_stream: Any,
    compute_stream: Any,
    cast_cpu_fp16_to_fp32: bool,
) -> Any:
    if isinstance(obj, torch.Tensor):
        if not is_cuda:
            if cast_cpu_fp16_to_fp32 and obj.dtype == torch.float16:
                return obj.to(device, dtype=torch.float32)
            return obj.to(device)
        host_t = obj.pin_memory() if (obj.device.type == "cpu" and not obj.is_pinned()) else obj
        if copy_stream is not None:
            with torch.cuda.stream(copy_stream):
                dev_t = host_t.to(device, non_blocking=True)
            dev_t.record_stream(compute_stream)
            return dev_t
        return host_t.to(device, non_blocking=True)
    if isinstance(obj, dict):
        return {
            k: (
                v
                if k == "lengths_cpu"
                else _pin_and_transfer(
                    v,
                    device=device,
                    is_cuda=is_cuda,
                    copy_stream=copy_stream,
                    compute_stream=compute_stream,
                    cast_cpu_fp16_to_fp32=cast_cpu_fp16_to_fp32,
                )
            )
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [
            _pin_and_transfer(
                v,
                device=device,
                is_cuda=is_cuda,
                copy_stream=copy_stream,
                compute_stream=compute_stream,
                cast_cpu_fp16_to_fp32=cast_cpu_fp16_to_fp32,
            )
            for v in obj
        ]
    if isinstance(obj, tuple):
        return tuple(
            _pin_and_transfer(
                v,
                device=device,
                is_cuda=is_cuda,
                copy_stream=copy_stream,
                compute_stream=compute_stream,
                cast_cpu_fp16_to_fp32=cast_cpu_fp16_to_fp32,
            )
            for v in obj
        )
    return obj


class WindowsPinnedPrefetcher:
    """Single-background-thread deterministic prefetcher safe on Windows & CPU/CUDA."""

    def __init__(
        self,
        source: Iterable[Any],
        *,
        device: torch.device,
        prefetch_depth: int = 2,
        use_copy_stream: bool = True,
        cast_cpu_fp16_to_fp32: bool = True,
        get_timeout_sec: float | None = 120.0,
    ) -> None:
        self.source = source
        self.device = torch.device(device)
        self.is_cuda = self.device.type == "cuda" and torch.cuda.is_available()
        self.prefetch_depth = max(1, int(prefetch_depth))
        self.use_copy_stream = bool(use_copy_stream) and self.is_cuda
        self.cast_cpu_fp16_to_fp32 = bool(cast_cpu_fp16_to_fp32)
        self.get_timeout_sec = None if get_timeout_sec is None else max(0.05, float(get_timeout_sec))

        self._stop_ev = threading.Event()
        self._worker_done = threading.Event()
        self._worker_exc: BaseException | None = None
        self._thread: threading.Thread | None = None
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=self.prefetch_depth)
        self._copy_stream = torch.cuda.Stream(device=self.device) if self.use_copy_stream else None
        self._compute_stream = torch.cuda.current_stream(device=self.device) if self.is_cuda else None

    def _put_with_stop(self, item: Any) -> bool:
        while not self._stop_ev.is_set():
            try:
                self._queue.put(item, timeout=0.05)
                return True
            except queue.Full:
                continue
        return False

    def _worker(self) -> None:
        try:
            for batch in self.source:
                if self._stop_ev.is_set():
                    break
                moved = _pin_and_transfer(
                    batch,
                    device=self.device,
                    is_cuda=self.is_cuda,
                    copy_stream=self._copy_stream,
                    compute_stream=self._compute_stream,
                    cast_cpu_fp16_to_fp32=self.cast_cpu_fp16_to_fp32,
                )
                ready_ev = None
                if self._copy_stream is not None:
                    ready_ev = torch.cuda.Event()
                    ready_ev.record(self._copy_stream)
                if not self._put_with_stop((moved, ready_ev, None)):
                    break
        except BaseException as exc:
            self._worker_exc = exc
            self._put_with_stop((None, None, exc))
        finally:
            self._worker_done.set()
            # Best-effort completion marker; consumer also checks _worker_done so a full queue never deadlocks.
            try:
                self._queue.put(_SENTINEL, timeout=0.1)
            except queue.Full:
                pass

    def __iter__(self) -> Iterator[Any]:
        self._stop_ev.clear()
        self._worker_done.clear()
        self._worker_exc = None
        self._queue = queue.Queue(maxsize=self.prefetch_depth)
        self._thread = threading.Thread(target=self._worker, name="videntra-pinned-prefetcher", daemon=True)
        self._thread.start()
        try:
            while True:
                wait_start = time.monotonic()
                while True:
                    poll_s = 0.25 if self.get_timeout_sec is None else min(0.25, self.get_timeout_sec)
                    try:
                        item = self._queue.get(timeout=poll_s)
                        break
                    except queue.Empty:
                        worker_alive = self._thread is not None and self._thread.is_alive()
                        if self._worker_done.is_set() or not worker_alive:
                            if self._worker_exc is not None:
                                raise self._worker_exc
                            return
                        if self.get_timeout_sec is not None and (time.monotonic() - wait_start) >= self.get_timeout_sec:
                            raise TimeoutError(
                                f"WindowsPinnedPrefetcher timed out waiting for batch after "
                                f"{self.get_timeout_sec:.1f}s (worker_alive={worker_alive})"
                            )
                if item is _SENTINEL:
                    break
                batch, ready_ev, exc = item
                if exc is not None:
                    raise exc
                if ready_ev is not None and self._compute_stream is not None:
                    self._compute_stream.wait_event(ready_ev)
                yield batch
        finally:
            self.close()

    def close(self) -> None:
        self._stop_ev.set()
        # Drain one item if worker is blocked on put
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None

    def __enter__(self) -> "WindowsPinnedPrefetcher":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
