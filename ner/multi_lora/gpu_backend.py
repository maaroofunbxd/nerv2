"""GPU inference backend: worker pool, batching dispatcher, and queue management."""

from __future__ import annotations

import asyncio
import logging
import multiprocessing
import time
import uuid
from typing import Optional

from fastapi import HTTPException

from ner.multi_lora.config import MultiLoraConfig
from ner.multi_lora.gpu_pool import GPUWorker
from ner.multi_lora.schemas import Entity, NERRequest, NERResponse

logger = logging.getLogger("gliner.multi_lora.gpu")


class PendingRequest:
    __slots__ = ("req", "future", "t0")

    def __init__(self, req: NERRequest):
        self.req = req
        self.future: asyncio.Future = asyncio.get_running_loop().create_future()
        self.t0 = time.perf_counter()


class GPUBackend:
    def __init__(self, config: MultiLoraConfig):
        self.config = config
        self.loaded_adapters: set[str] = set()
        self.adapter_labels: dict[str, list[str]] = {"base": list(config.base_labels)}

        self.request_queue: asyncio.Queue = asyncio.Queue()
        self.batch_queue: asyncio.Queue = asyncio.Queue()
        self.pending_batches: dict[str, list[PendingRequest]] = {}
        self.batch_id_to_worker: dict[str, int] = {}
        self.worker_vram: dict[int, dict[str, float]] = {}
        self.inference_paths: dict[int, str] = {}

        self.workers: list[GPUWorker] = []
        self.in_queues: list[multiprocessing.Queue] = []
        self.out_queue: multiprocessing.Queue | None = None
        self.ready_queue: multiprocessing.Queue | None = None
        self.idle_workers: asyncio.Queue = asyncio.Queue()
        self.shutdown_event = asyncio.Event()
        self.gather_task: Optional[asyncio.Task] = None
        self.dispatch_task: Optional[asyncio.Task] = None
        self.receiver_task: Optional[asyncio.Task] = None

    def start(self) -> None:
        try:
            multiprocessing.set_start_method("spawn", force=True)
        except RuntimeError:
            pass

        self.pending_batches = {}
        self.batch_id_to_worker = {}
        self.worker_vram = {}
        self.loaded_adapters = set()
        self.adapter_labels = {"base": list(self.config.base_labels)}
        self.inference_paths = {}
        self.workers = []
        self.in_queues = []
        self.shutdown_event = asyncio.Event()
        self.idle_workers = asyncio.Queue()
        # Queues must be created after spawn is set — creating them in __init__
        # uses the default fork context and breaks worker.start() on Linux.
        self.out_queue = multiprocessing.Queue()
        self.ready_queue = multiprocessing.Queue()

        logger.info("Starting GPU backend with %s workers", self.config.num_workers)
        for i in range(self.config.num_workers):
            in_q = multiprocessing.Queue()
            self.in_queues.append(in_q)
            worker = GPUWorker(i, self.config, in_q, self.out_queue, self.ready_queue)
            self.workers.append(worker)
            worker.start()
            ready_msg = self.ready_queue.get()
            if isinstance(ready_msg, dict) and ready_msg.get("error"):
                raise RuntimeError(ready_msg["error"])
            if not isinstance(ready_msg, dict):
                raise RuntimeError(f"Unexpected worker readiness payload: {ready_msg!r}")

            ready_id = ready_msg["worker_id"]
            v_alloc = ready_msg["vram_alloc"]
            v_peak = ready_msg["vram_peak"]
            adapter_names = set(ready_msg.get("adapter_names", []))
            inference_path = ready_msg.get("inference_path", "unknown")

            if not self.loaded_adapters:
                self.loaded_adapters = adapter_names
                for adapter_name in sorted(adapter_names):
                    self.adapter_labels[adapter_name] = list(self.config.base_labels)
            elif adapter_names != self.loaded_adapters:
                raise RuntimeError(
                    f"Worker {ready_id} adapter set mismatch. "
                    f"Expected {sorted(self.loaded_adapters)}, got {sorted(adapter_names)}"
                )

            self.worker_vram[ready_id] = {"alloc": v_alloc, "peak": v_peak}
            self.inference_paths[ready_id] = inference_path
            self.idle_workers.put_nowait(ready_id)
            logger.info(
                "Worker %s ready (alloc %.1f MB, peak %.1f MB, path %s, adapters %s)",
                ready_id,
                v_alloc,
                v_peak,
                inference_path,
                len(adapter_names),
            )

        if not self.loaded_adapters:
            raise RuntimeError(f"No adapters discovered under {self.config.adapter_dir}")

        loop = asyncio.get_running_loop()
        self.gather_task = loop.create_task(self._gather_worker())
        self.dispatch_task = loop.create_task(self._dispatch_worker())
        self.receiver_task = loop.create_task(self._result_receiver_worker())

    def stop(self) -> None:
        logger.info("Shutting down GPU backend")
        self.shutdown_event.set()
        if self.gather_task:
            self.gather_task.cancel()
        if self.dispatch_task:
            self.dispatch_task.cancel()
        if self.receiver_task:
            self.receiver_task.cancel()

        for idx in range(len(self.in_queues)):
            try:
                self.in_queues[idx].put(("shutdown", []))
            except Exception:
                pass

        for worker in self.workers:
            worker.join(timeout=2.0)
            if worker.is_alive():
                worker.terminate()

    async def predict(self, text: str, adapter_id: str, threshold: float) -> NERResponse:
        if self.request_queue.qsize() > self.config.queue_depth_limit:
            raise HTTPException(
                status_code=503,
                detail={
                    "error": "queue_full",
                    "queue_depth": self.request_queue.qsize(),
                    "limit": self.config.queue_depth_limit,
                    "retry_after_ms": 200,
                },
            )

        req = NERRequest(text=text, adapter_id=adapter_id, threshold=threshold)
        pr = PendingRequest(req)
        await self.request_queue.put(pr)
        try:
            worker_id, raw_entities, inference_path = await asyncio.wait_for(
                pr.future, timeout=self.config.request_timeout
            )
        except asyncio.TimeoutError:
            pr.future.cancel()
            raise HTTPException(
                status_code=504,
                detail={
                    "error": "inference_timeout",
                    "adapter_id": adapter_id,
                    "timeout_s": self.config.request_timeout,
                    "queue_depth": self.request_queue.qsize(),
                },
            ) from None
        except Exception as err:
            raise HTTPException(status_code=500, detail=str(err)) from err

        latency_ms = (time.perf_counter() - pr.t0) * 1000.0
        labels = self.adapter_labels.get(adapter_id, self.config.base_labels)
        entities = [Entity(**ent) for ent in raw_entities]
        return NERResponse(
            entities=entities,
            adapter_id=adapter_id,
            labels=labels,
            latency_ms=round(latency_ms, 2),
            worker_id=worker_id,
            inference_path=inference_path,
        )

    def health_details(self) -> dict[str, object]:
        total_alloc = sum(info["alloc"] for info in self.worker_vram.values())
        max_peak = max((info["peak"] for info in self.worker_vram.values()), default=0.0)
        return {
            "device": self.config.device,
            "num_workers": self.config.num_workers,
            "inference_paths": self.inference_paths,
            "dispatcher_queue_depth": self.request_queue.qsize(),
            "queue_limit": self.config.queue_depth_limit,
            "vram_alloc_mb": round(total_alloc, 2),
            "vram_peak_mb": round(max_peak, 2),
            "workers": {
                worker_id: {
                    "vram_alloc_mb": round(info["alloc"], 2),
                    "vram_peak_mb": round(info["peak"], 2),
                }
                for worker_id, info in self.worker_vram.items()
            },
        }

    async def _gather_worker(self) -> None:
        while not self.shutdown_event.is_set():
            try:
                first = await self.request_queue.get()
                pool = [first]
                start_time = time.perf_counter()
                queue_depth = self.request_queue.qsize()
                if queue_depth > 50:
                    wait_ms = 2.0
                elif queue_depth > 20:
                    wait_ms = 8.0
                else:
                    wait_ms = self.config.batch_wait_ms

                while len(pool) < self.config.max_pool:
                    elapsed = (time.perf_counter() - start_time) * 1000.0
                    remaining = (wait_ms - elapsed) / 1000.0
                    if remaining <= 0:
                        break
                    try:
                        req = await asyncio.wait_for(self.request_queue.get(), timeout=remaining)
                        pool.append(req)
                    except asyncio.TimeoutError:
                        break

                now = time.perf_counter()
                fresh, stale = [], []
                for pr in pool:
                    age_ms = (now - pr.t0) * 1000
                    if age_ms > 200:
                        stale.append(pr)
                    else:
                        fresh.append(pr)

                for pr in stale:
                    if not pr.future.done():
                        pr.future.set_exception(TimeoutError("Purged from queue after 200ms"))
                if fresh:
                    await self.batch_queue.put(fresh)
            except asyncio.CancelledError:
                break
            except Exception as err:
                logger.error("[Dispatcher] Gather error: %s", err)

    async def _dispatch_worker(self) -> None:
        while not self.shutdown_event.is_set():
            try:
                pool = await self.batch_queue.get()
                worker_id = await self.idle_workers.get()
                batch_id = str(uuid.uuid4())
                self.pending_batches[batch_id] = pool
                self.batch_id_to_worker[batch_id] = worker_id
                serialized = [
                    {"text": pr.req.text, "adapter_id": pr.req.adapter_id, "threshold": pr.req.threshold}
                    for pr in pool
                ]
                self.in_queues[worker_id].put((batch_id, serialized))
            except asyncio.CancelledError:
                break
            except Exception as err:
                logger.error("[Dispatcher] Dispatch error: %s", err)

    async def _result_receiver_worker(self) -> None:
        while not self.shutdown_event.is_set():
            try:
                try:
                    res = self.out_queue.get_nowait()
                except Exception:
                    await asyncio.sleep(0.001)
                    continue

                batch_id, payload = res
                pool = self.pending_batches.pop(batch_id, None)
                worker_id = self.batch_id_to_worker.pop(batch_id, None)

                if not pool:
                    if worker_id is not None:
                        self.idle_workers.put_nowait(worker_id)
                    continue

                if isinstance(payload, dict) and "error" in payload:
                    for pr in pool:
                        if not pr.future.done():
                            pr.future.set_exception(RuntimeError(payload["error"]))
                else:
                    batch_results = payload.get("results", [])
                    vram_alloc = payload.get("vram_alloc", 0.0)
                    vram_peak = payload.get("vram_peak", 0.0)
                    inference_path = payload.get("inference_path", "unknown")
                    if worker_id is not None:
                        self.worker_vram[worker_id] = {"alloc": vram_alloc, "peak": vram_peak}
                        self.inference_paths[worker_id] = inference_path
                    for pr, raw_ents in zip(pool, batch_results):
                        if not pr.future.done():
                            if isinstance(raw_ents, dict) and "error" in raw_ents:
                                pr.future.set_exception(RuntimeError(raw_ents["error"]))
                            else:
                                pr.future.set_result((worker_id, raw_ents, inference_path))

                if worker_id is not None:
                    self.idle_workers.put_nowait(worker_id)
            except Exception as err:
                if self.shutdown_event.is_set():
                    break
                logger.error("[Dispatcher] Receiver error: %s", err)
                await asyncio.sleep(0.1)
