#!/usr/bin/env python3
"""
GLiNER2 Multi-LoRA FastAPI Server (ported from v4.21).

Runs a FastAPI front-end with an internal multiprocessing GPU worker pool that
loads the base GLiNER2 model once per worker and all available PEFT adapters
from ADAPTER_DIR (default: ./synthetic_adapters).
"""

from __future__ import annotations

import asyncio
import logging
import multiprocessing
import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel


SERVER_VERSION = "4.21-gliner"


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_labels(name: str, default: list[str]) -> list[str]:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return list(default)
    labels = [part.strip() for part in raw.split(",") if part.strip()]
    return labels if labels else list(default)


MODEL_ID = os.environ.get("GLINER_MULTI_LORA_MODEL_ID", "fastino/gliner2-multi-v1")
ADAPTER_DIR = os.environ.get("GLINER_MULTI_LORA_ADAPTER_DIR", "./synthetic_adapters")
NUM_WORKERS = _env_int("GLINER_MULTI_LORA_NUM_WORKERS", 6)
MAX_POOL = _env_int("GLINER_MULTI_LORA_MAX_POOL", 40)
REQUEST_TIMEOUT = _env_float("GLINER_MULTI_LORA_REQUEST_TIMEOUT_S", 0.39)
QUEUE_DEPTH_LIMIT = _env_int("GLINER_MULTI_LORA_QUEUE_DEPTH_LIMIT", 500)
BATCH_WAIT_MS = _env_float("GLINER_MULTI_LORA_BATCH_WAIT_MS", 15.0)
PORT = _env_int("PORT", 8000)
DEVICE = os.environ.get("GLINER_MULTI_LORA_DEVICE", "cuda")
LOG_DIR = os.environ.get("GLINER_MULTI_LORA_LOG_DIR", "logs")

BASE_LABELS: list[str] = _env_labels("GLINER_MULTI_LORA_BASE_LABELS", ["product", "modifier"])


os.makedirs(LOG_DIR, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s - %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.FileHandler(os.path.join(LOG_DIR, "gliner_multi_lora.log")),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger("gliner.multi_lora")


class NERRequest(BaseModel):
    text: str
    adapter_id: str
    threshold: float = 0.5


class Entity(BaseModel):
    text: str
    label: str
    score: float


class NERResponse(BaseModel):
    entities: list[Entity]
    adapter_id: str
    labels: list[str]
    latency_ms: float
    worker_id: int
    inference_path: str


class PendingRequest:
    __slots__ = ("req", "future", "t0")

    def __init__(self, req: NERRequest):
        self.req = req
        self.future: asyncio.Future = asyncio.get_running_loop().create_future()
        self.t0 = time.perf_counter()


class GPUWorker(multiprocessing.Process):
    def __init__(
        self,
        worker_id: int,
        in_queue: multiprocessing.Queue,
        out_queue: multiprocessing.Queue,
        ready_queue: multiprocessing.Queue,
    ):
        super().__init__()
        self.worker_id = worker_id
        self.in_queue = in_queue
        self.out_queue = out_queue
        self.ready_queue = ready_queue

    def run(self):
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = os.environ.get(
            "PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"
        )
        import warnings
        from dataclasses import dataclass, field

        import torch
        from gliner2 import GLiNER2
        from peft import PeftModel
        from transformers import logging as hf_logging

        warnings.filterwarnings("ignore", category=FutureWarning, module="torch.cuda")
        hf_logging.set_verbosity_error()

        logger.info("[Worker %s] Starting CUDA/model initialization", self.worker_id)

        sgmv_available = False
        _lora_shrink = None
        _lora_expand = None
        LoRAKernelMeta = None
        try:
            from vllm.lora.ops.triton_ops.lora_expand_op import _lora_expand as _le
            from vllm.lora.ops.triton_ops.lora_kernel_metadata import LoRAKernelMeta as _LKM
            from vllm.lora.ops.triton_ops.lora_shrink_op import _lora_shrink as _ls

            LoRAKernelMeta = _LKM
            _lora_shrink = _ls
            _lora_expand = _le
            sgmv_available = True
            logger.info("[Worker %s] Triton SGMV ops loaded", self.worker_id)
        except ImportError as err:
            logger.warning("[Worker %s] Triton SGMV import failed: %s", self.worker_id, err)
        @dataclass
        class LayerLoRAStore:
            a_weights: list[torch.Tensor]
            b_weights: list[torch.Tensor]
            scaling: float
            rank: int
            adapter_order: list[str]
            a_stacked: Optional[torch.Tensor] = None
            b_stacked: Optional[torch.Tensor] = None

        @dataclass
        class SGMVRuntime:
            layer_stores: dict[str, LayerLoRAStore]
            adapter_to_idx: dict[str, int]
            _batch_adapter_ids: list[str] = field(default_factory=list)
            _batch_size: int = 0
            _current_attention_mask: Optional[torch.Tensor] = None
            _cached_meta_args: dict = field(default_factory=dict)

            def set_batch(self, adapter_ids: list[str]) -> None:
                self._batch_adapter_ids = list(adapter_ids)
                self._batch_size = len(adapter_ids)

            def clear_batch(self) -> None:
                self._batch_adapter_ids = []
                self._batch_size = 0
                self._current_attention_mask = None
                self._cached_meta_args.clear()

            def build_mapping_from_total_tokens(
                self, total_tokens: int, device: torch.device
            ) -> Optional[torch.Tensor]:
                if self._batch_size == 0 or total_tokens % self._batch_size != 0:
                    return None

                mask = self._current_attention_mask
                if mask is not None and mask.size(0) == self._batch_size and mask.numel() == total_tokens:
                    seq_len = total_tokens // self._batch_size
                    adapter_indices = [self.adapter_to_idx.get(aid, -1) for aid in self._batch_adapter_ids]
                    adapter_tensor = torch.tensor(adapter_indices, dtype=torch.int32, device=device).view(-1, 1)
                    full_mapping = adapter_tensor.expand(-1, seq_len).contiguous().view(-1)
                    mask_max = float(mask.max())
                    if mask_max > 0:
                        flat_mask = (mask > 0).to(device=device, dtype=torch.int32).view(-1)
                    else:
                        flat_mask = (mask > -1).to(device=device, dtype=torch.int32).view(-1)
                    padding_idx = adapter_indices[0] if adapter_indices else 0
                    return torch.where(
                        flat_mask == 1,
                        full_mapping,
                        torch.tensor(padding_idx, dtype=torch.int32, device=device),
                    )

                seq_len = total_tokens // self._batch_size
                mapping: list[int] = []
                for aid in self._batch_adapter_ids:
                    mapping.extend([self.adapter_to_idx.get(aid, -1)] * seq_len)
                return torch.tensor(mapping, dtype=torch.int32, device=device)

            def apply_lora(
                self, qualified_path: str, x_2d: torch.Tensor, token_lora_mapping: torch.Tensor
            ) -> torch.Tensor:
                store = self.layer_stores[qualified_path]
                m_tokens = x_2d.size(0)
                rank = store.rank
                device = x_2d.device
                dtype = x_2d.dtype

                meta_args = self._cached_meta_args.get(m_tokens)
                if meta_args is None:
                    n_adapters = len(store.a_weights)
                    meta = LoRAKernelMeta.make(max_loras=n_adapters, max_num_tokens=m_tokens, device=device)
                    meta.prepare_tensors(token_lora_mapping)
                    try:
                        meta_args = meta.meta_args(m_tokens, specialize_active_lora=False)
                    except TypeError:
                        meta_args = meta.meta_args(m_tokens)
                    self._cached_meta_args[m_tokens] = meta_args

                kernel_dtype = torch.float16
                x_2d_h = x_2d.to(kernel_dtype)
                tmp = torch.zeros((1, m_tokens, rank), device=device, dtype=kernel_dtype)
                _lora_shrink(x_2d_h.contiguous(), [store.a_stacked], tmp.contiguous(), *meta_args, store.scaling)
                out_h = torch.zeros((m_tokens, store.b_stacked.size(1)), device=device, dtype=kernel_dtype)
                _lora_expand(tmp.contiguous(), [store.b_stacked], out_h.contiguous(), *meta_args)
                return out_h.to(dtype)

        class SGMVLinearWrapper(torch.nn.Module):
            def __init__(self, base_linear: torch.nn.Linear, layer_name: str, runtime: SGMVRuntime):
                super().__init__()
                self.base_linear = base_linear
                self.layer_name = layer_name
                self.runtime = runtime

            @property
            def weight(self) -> torch.Tensor:
                return self.base_linear.weight

            @property
            def bias(self) -> Optional[torch.Tensor]:
                return self.base_linear.bias

            @property
            def in_features(self) -> int:
                return self.base_linear.in_features

            @property
            def out_features(self) -> int:
                return self.base_linear.out_features

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                import torch.nn.functional as F

                orig_shape = x.shape
                x2d = x.view(-1, x.shape[-1]).contiguous()
                base_out = F.linear(x2d, self.base_linear.weight, self.base_linear.bias)
                if self.layer_name in self.runtime.layer_stores and self.runtime._batch_size > 0 and sgmv_available:
                    mapping = self.runtime.build_mapping_from_total_tokens(x2d.size(0), x2d.device)
                    if mapping is not None:
                        sgmv_out = self.runtime.apply_lora(self.layer_name, x2d, mapping)
                        base_out = base_out + sgmv_out
                return base_out.view(*orig_shape[:-1], base_out.shape[-1])

        adapter_paths: dict[str, str] = {}
        if not os.path.isdir(ADAPTER_DIR):
            self.ready_queue.put({"error": f"Adapter dir missing: {ADAPTER_DIR}"})
            return
        for name in sorted(os.listdir(ADAPTER_DIR)):
            final = os.path.join(ADAPTER_DIR, name, "final")
            if os.path.isdir(final):
                adapter_paths[name] = final
        all_names = sorted(adapter_paths.keys())
        if not all_names:
            self.ready_queue.put({"error": f"No adapters found under {ADAPTER_DIR}"})
            return

        t0 = time.perf_counter()
        model = GLiNER2.from_pretrained(MODEL_ID)
        for attr in ("encoder", "model", "span_extractor", "count_head"):
            if hasattr(model, attr):
                getattr(model, attr).to(device=DEVICE, dtype=torch.float16)
        for p in model.parameters():
            p.data = p.data.to(device=DEVICE, dtype=torch.float16)
        logger.info("[Worker %s] Base model loaded in %.0fms", self.worker_id, (time.perf_counter() - t0) * 1000)

        first = all_names[0]
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Found missing adapter keys")
            peft_bb = PeftModel.from_pretrained(model, adapter_paths[first], adapter_name=first)
        peft_bb.to(device=DEVICE, dtype=torch.float16)
        for pname, param in peft_bb.named_parameters():
            if f".{first}." in pname:
                param.data = param.data.to(device=DEVICE, dtype=torch.float16)
        for name in all_names[1:]:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="Found missing adapter keys")
                peft_bb.load_adapter(adapter_paths[name], adapter_name=name)
            for pname, param in peft_bb.named_parameters():
                if f".{name}." in pname:
                    param.data = param.data.to(device=DEVICE, dtype=torch.float16)
        peft_bb.set_adapter(first)
        torch.cuda.synchronize()

        def _detect_lora_module_types(adapter_path: str) -> list[str]:
            import json

            config_path = os.path.join(adapter_path, "adapter_config.json")
            if os.path.exists(config_path):
                try:
                    with open(config_path, "r", encoding="utf-8") as handle:
                        cfg = json.load(handle)
                    if "target_modules" in cfg and cfg["target_modules"]:
                        targets = cfg["target_modules"]
                        return targets if isinstance(targets, list) else [targets]
                except Exception:
                    return []
            return []

        target_layers = _detect_lora_module_types(adapter_paths[first])

        def _build_sgmv_runtime(backbone, adapter_names, target_layer_names) -> SGMVRuntime:
            adapter_to_idx = {name: idx for idx, name in enumerate(adapter_names)}
            raw: dict = {}
            rank_by_path: dict = {}
            for param_name, param in backbone.named_parameters():
                is_lora_a = "lora_A" in param_name
                is_lora_b = "lora_B" in param_name
                if not (is_lora_a or is_lora_b):
                    continue
                if not any(layer.lower() in param_name.lower() for layer in target_layer_names):
                    continue
                qpath = param_name.split(".lora_A." if is_lora_a else ".lora_B.")[0]
                qpath = qpath.replace("base_model.model.", "", 1)
                ab_key = "lora_A" if is_lora_a else "lora_B"
                for adapter_name in adapter_names:
                    if f".{adapter_name}." in param_name:
                        if qpath not in raw:
                            raw[qpath] = {n: {} for n in adapter_names}
                        raw[qpath][adapter_name][ab_key] = param.data.clone()
                        if is_lora_a:
                            rank_by_path[qpath] = param.data.shape[0]
                        break

            layer_stores: dict = {}
            for qpath, adapter_dict in raw.items():
                if qpath not in rank_by_path:
                    continue
                rank = rank_by_path[qpath]
                a_list: list = []
                b_list: list = []
                for adapter_name in adapter_names:
                    entry = adapter_dict[adapter_name]
                    if "lora_A" not in entry or "lora_B" not in entry:
                        in_f = a_list[0].shape[1] if a_list else 1
                        out_f = b_list[0].shape[0] if b_list else 1
                        entry["lora_A"] = torch.zeros(rank, in_f, device=DEVICE)
                        entry["lora_B"] = torch.zeros(out_f, rank, device=DEVICE)
                    a_list.append(entry["lora_A"].to(DEVICE))
                    b_list.append(entry["lora_B"].to(DEVICE))
                kernel_dtype = torch.float16
                a_stacked = torch.stack([w.to(kernel_dtype) for w in a_list], dim=0).contiguous().to(DEVICE)
                b_stacked = torch.stack([w.to(kernel_dtype) for w in b_list], dim=0).contiguous().to(DEVICE)
                layer_stores[qpath] = LayerLoRAStore(
                    a_weights=a_list,
                    b_weights=b_list,
                    scaling=2.0,
                    rank=rank,
                    adapter_order=list(adapter_names),
                    a_stacked=a_stacked,
                    b_stacked=b_stacked,
                )
            return SGMVRuntime(layer_stores=layer_stores, adapter_to_idx=adapter_to_idx)

        runtime = _build_sgmv_runtime(peft_bb, all_names, target_layers)
        use_sgmv = bool(sgmv_available and target_layers and runtime.layer_stores)

        if use_sgmv:
            gliner_model = peft_bb.base_model.model if hasattr(peft_bb, "base_model") else peft_bb
            transformer = getattr(gliner_model, "model", None) or getattr(gliner_model, "encoder", None)
            if transformer is not None:
                orig_forward = transformer.forward

                def patched_forward(*args, **kwargs):
                    attention_mask = kwargs.get("attention_mask", None)
                    if attention_mask is None and len(args) > 1:
                        attention_mask = args[1]
                    runtime._current_attention_mask = attention_mask
                    runtime._cached_meta_args.clear()
                    return orig_forward(*args, **kwargs)

                transformer.forward = patched_forward

            peft_skip = {
                "lora_a",
                "lora_b",
                "lora_embedding_a",
                "lora_embedding_b",
                "lora_dropout",
                "modules_to_save",
            }
            for name, module in list(peft_bb.named_modules()):
                is_plain = isinstance(module, torch.nn.Linear)
                is_peft = isinstance(module, torch.nn.Module) and hasattr(module, "base_layer")
                if not (is_plain or is_peft):
                    continue
                if {part.lower() for part in name.split(".")} & peft_skip:
                    continue
                if not any(layer.lower() in name.lower() for layer in target_layers):
                    continue
                qname = name.replace("base_model.model.", "", 1)
                if qname not in runtime.layer_stores:
                    continue
                base_linear = module.base_layer if is_peft else module
                wrapper = SGMVLinearWrapper(base_linear, qname, runtime)
                parts = name.split(".")
                parent = peft_bb
                for part in parts[:-1]:
                    parent = getattr(parent, part)
                setattr(parent, parts[-1], wrapper)

            peft_bb.disable_adapter_layers()
            torch.cuda.synchronize()

            runtime.set_batch([all_names[0]])
            try:
                with torch.inference_mode():
                    peft_bb.batch_extract_entities(["word " * 10], BASE_LABELS)
            except Exception as err:
                logger.warning("[Worker %s] SGMV warmup warning: %s", self.worker_id, err)
            finally:
                runtime.clear_batch()
            inference_path = "sgmv"
        else:
            logger.warning(
                "[Worker %s] Falling back to swap path (sgmv_available=%s, target_layers=%s, patched_layers=%s)",
                self.worker_id,
                sgmv_available,
                bool(target_layers),
                len(runtime.layer_stores),
            )
            inference_path = "swap"

        self.model = peft_bb
        self.runtime = runtime
        self.inference_path = inference_path
        self.adapter_labels = {"base": list(BASE_LABELS)}
        for name in all_names:
            self.adapter_labels[name] = list(BASE_LABELS)

        vram_alloc = torch.cuda.memory_allocated() / 1024**2 if torch.cuda.is_available() else 0.0
        vram_peak = torch.cuda.max_memory_allocated() / 1024**2 if torch.cuda.is_available() else 0.0
        self.ready_queue.put(
            {
                "worker_id": self.worker_id,
                "vram_alloc": vram_alloc,
                "vram_peak": vram_peak,
                "adapter_names": all_names,
                "inference_path": self.inference_path,
            }
        )

        while True:
            try:
                batch_id, batch_data = self.in_queue.get()
                if batch_id == "shutdown":
                    break
                texts = [item["text"] for item in batch_data]
                adapter_ids = [item["adapter_id"] for item in batch_data]
                threshold = batch_data[0]["threshold"]

                if self.inference_path == "sgmv":
                    batch_labels = list({label for aid in adapter_ids for label in self.adapter_labels[aid]})
                    self.runtime.set_batch(adapter_ids)
                    try:
                        with torch.inference_mode():
                            all_raw = self.model.batch_extract_entities(
                                texts,
                                batch_labels,
                                include_confidence=True,
                                include_spans=True,
                                threshold=threshold,
                                batch_size=max(len(texts), 1),
                            )
                        results = self._parse_raw(all_raw)
                    except Exception as exc:
                        import traceback

                        results = [{"error": str(exc), "traceback": traceback.format_exc()}] * len(batch_data)
                    finally:
                        self.runtime.clear_batch()
                else:
                    results = []
                    try:
                        with torch.inference_mode():
                            for item in batch_data:
                                adapter_id = item["adapter_id"]
                                labels = self.adapter_labels.get(adapter_id, BASE_LABELS)
                                if adapter_id == "base":
                                    self.model.disable_adapter_layers()
                                else:
                                    self.model.enable_adapter_layers()
                                    self.model.set_adapter(adapter_id)
                                raw = self.model.batch_extract_entities(
                                    [item["text"]],
                                    labels,
                                    include_confidence=True,
                                    include_spans=True,
                                    threshold=item["threshold"],
                                    batch_size=1,
                                )
                                parsed = self._parse_raw(raw)
                                results.append(parsed[0] if parsed else [])
                    except Exception as exc:
                        import traceback

                        results = [{"error": str(exc), "traceback": traceback.format_exc()}] * len(batch_data)

                vram_alloc = torch.cuda.memory_allocated() / 1024**2 if torch.cuda.is_available() else 0.0
                vram_peak = torch.cuda.max_memory_allocated() / 1024**2 if torch.cuda.is_available() else 0.0
                self.out_queue.put(
                    (
                        batch_id,
                        {
                            "results": results,
                            "vram_alloc": vram_alloc,
                            "vram_peak": vram_peak,
                            "inference_path": self.inference_path,
                        },
                    )
                )
            except Exception as err:
                logger.error("[Worker %s] Loop error: %s", self.worker_id, err)

    @staticmethod
    def _parse_raw(all_raw) -> list:
        results = []
        for raw in all_raw:
            entities = raw.get("entities", []) if isinstance(raw, dict) else raw
            flat_entities = []
            if isinstance(entities, dict):
                for label, group in entities.items():
                    if isinstance(group, list):
                        for item in group:
                            if isinstance(item, dict):
                                item_copy = item.copy()
                                item_copy["label"] = label
                                flat_entities.append(item_copy)
            elif isinstance(entities, list):
                flat_entities = entities

            out = []
            for ent in flat_entities:
                if isinstance(ent, dict):
                    out.append(
                        {
                            "text": ent.get("text", ""),
                            "label": ent.get("label", ""),
                            "score": ent.get("score", ent.get("confidence", 1.0)),
                        }
                    )
                elif isinstance(ent, (list, tuple)) and len(ent) >= 2:
                    out.append(
                        {
                            "text": str(ent[0]),
                            "label": str(ent[1]),
                            "score": float(ent[2]) if len(ent) > 2 else 1.0,
                        }
                    )
            results.append(out)
        return results


class DispatcherState:
    def __init__(self):
        self.request_queue = asyncio.Queue()
        self.batch_queue = asyncio.Queue()
        self.pending_batches: Dict[str, List[PendingRequest]] = {}
        self.batch_id_to_worker: Dict[str, int] = {}
        self.worker_vram: Dict[int, Dict[str, float]] = {}
        self.loaded_adapters: set[str] = set()
        self.adapter_labels: Dict[str, List[str]] = {"base": list(BASE_LABELS)}
        self.inference_paths: Dict[int, str] = {}

        self.workers: List[GPUWorker] = []
        self.in_queues: List[multiprocessing.Queue] = []
        self.out_queue = multiprocessing.Queue()
        self.ready_queue = multiprocessing.Queue()
        self.idle_workers = asyncio.Queue()
        self.shutdown_event = asyncio.Event()
        self.gather_task: Optional[asyncio.Task] = None
        self.dispatch_task: Optional[asyncio.Task] = None
        self.receiver_task: Optional[asyncio.Task] = None


dispatcher = DispatcherState()


async def _gather_worker():
    while not dispatcher.shutdown_event.is_set():
        try:
            first = await dispatcher.request_queue.get()
            pool = [first]
            start_time = time.perf_counter()
            queue_depth = dispatcher.request_queue.qsize()
            if queue_depth > 50:
                wait_ms = 2.0
            elif queue_depth > 20:
                wait_ms = 8.0
            else:
                wait_ms = BATCH_WAIT_MS

            while len(pool) < MAX_POOL:
                elapsed = (time.perf_counter() - start_time) * 1000.0
                remaining = (wait_ms - elapsed) / 1000.0
                if remaining <= 0:
                    break
                try:
                    req = await asyncio.wait_for(dispatcher.request_queue.get(), timeout=remaining)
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
                await dispatcher.batch_queue.put(fresh)
        except asyncio.CancelledError:
            break
        except Exception as err:
            logger.error("[Dispatcher] Gather error: %s", err)


async def _dispatch_worker():
    while not dispatcher.shutdown_event.is_set():
        try:
            pool = await dispatcher.batch_queue.get()
            worker_id = await dispatcher.idle_workers.get()
            batch_id = str(uuid.uuid4())
            dispatcher.pending_batches[batch_id] = pool
            dispatcher.batch_id_to_worker[batch_id] = worker_id
            serialized = [{"text": pr.req.text, "adapter_id": pr.req.adapter_id, "threshold": pr.req.threshold} for pr in pool]
            dispatcher.in_queues[worker_id].put((batch_id, serialized))
        except asyncio.CancelledError:
            break
        except Exception as err:
            logger.error("[Dispatcher] Dispatch error: %s", err)


async def _result_receiver_worker():
    while not dispatcher.shutdown_event.is_set():
        try:
            try:
                res = dispatcher.out_queue.get_nowait()
            except Exception:
                await asyncio.sleep(0.001)
                continue

            batch_id, payload = res
            pool = dispatcher.pending_batches.pop(batch_id, None)
            worker_id = dispatcher.batch_id_to_worker.pop(batch_id, None)

            if not pool:
                if worker_id is not None:
                    dispatcher.idle_workers.put_nowait(worker_id)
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
                    dispatcher.worker_vram[worker_id] = {"alloc": vram_alloc, "peak": vram_peak}
                    dispatcher.inference_paths[worker_id] = inference_path
                for pr, raw_ents in zip(pool, batch_results):
                    if not pr.future.done():
                        if isinstance(raw_ents, dict) and "error" in raw_ents:
                            pr.future.set_exception(RuntimeError(raw_ents["error"]))
                        else:
                            pr.future.set_result((worker_id, raw_ents, inference_path))

            if worker_id is not None:
                dispatcher.idle_workers.put_nowait(worker_id)
        except Exception as err:
            if dispatcher.shutdown_event.is_set():
                break
            logger.error("[Dispatcher] Receiver error: %s", err)
            await asyncio.sleep(0.1)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        multiprocessing.set_start_method("spawn", force=True)
    except RuntimeError:
        pass

    dispatcher.pending_batches = {}
    dispatcher.batch_id_to_worker = {}
    dispatcher.worker_vram = {}
    dispatcher.loaded_adapters = set()
    dispatcher.adapter_labels = {"base": list(BASE_LABELS)}
    dispatcher.inference_paths = {}
    dispatcher.workers = []
    dispatcher.in_queues = []
    dispatcher.shutdown_event = asyncio.Event()
    dispatcher.idle_workers = asyncio.Queue()

    logger.info("Startup %s with %s workers", SERVER_VERSION, NUM_WORKERS)
    for i in range(NUM_WORKERS):
        in_q = multiprocessing.Queue()
        dispatcher.in_queues.append(in_q)
        worker = GPUWorker(i, in_q, dispatcher.out_queue, dispatcher.ready_queue)
        dispatcher.workers.append(worker)
        worker.start()
        ready_msg = dispatcher.ready_queue.get()
        if isinstance(ready_msg, dict) and ready_msg.get("error"):
            raise RuntimeError(ready_msg["error"])
        if not isinstance(ready_msg, dict):
            raise RuntimeError(f"Unexpected worker readiness payload: {ready_msg!r}")

        ready_id = ready_msg["worker_id"]
        v_alloc = ready_msg["vram_alloc"]
        v_peak = ready_msg["vram_peak"]
        adapter_names = set(ready_msg.get("adapter_names", []))
        inference_path = ready_msg.get("inference_path", "unknown")

        if not dispatcher.loaded_adapters:
            dispatcher.loaded_adapters = adapter_names
            for adapter_name in sorted(adapter_names):
                dispatcher.adapter_labels[adapter_name] = list(BASE_LABELS)
        elif adapter_names != dispatcher.loaded_adapters:
            raise RuntimeError(
                f"Worker {ready_id} adapter set mismatch. Expected {sorted(dispatcher.loaded_adapters)}, got {sorted(adapter_names)}"
            )

        dispatcher.worker_vram[ready_id] = {"alloc": v_alloc, "peak": v_peak}
        dispatcher.inference_paths[ready_id] = inference_path
        dispatcher.idle_workers.put_nowait(ready_id)
        logger.info(
            "Worker %s ready (alloc %.1f MB, peak %.1f MB, path %s, adapters %s)",
            ready_id,
            v_alloc,
            v_peak,
            inference_path,
            len(adapter_names),
        )

    if not dispatcher.loaded_adapters:
        raise RuntimeError(f"No adapters discovered under {ADAPTER_DIR}")

    dispatcher.gather_task = asyncio.create_task(_gather_worker())
    dispatcher.dispatch_task = asyncio.create_task(_dispatch_worker())
    dispatcher.receiver_task = asyncio.create_task(_result_receiver_worker())

    yield

    logger.info("Shutting down %s", SERVER_VERSION)
    dispatcher.shutdown_event.set()
    if dispatcher.gather_task:
        dispatcher.gather_task.cancel()
    if dispatcher.dispatch_task:
        dispatcher.dispatch_task.cancel()
    if dispatcher.receiver_task:
        dispatcher.receiver_task.cancel()

    for idx in range(len(dispatcher.in_queues)):
        try:
            dispatcher.in_queues[idx].put(("shutdown", []))
        except Exception:
            pass

    for worker in dispatcher.workers:
        worker.join(timeout=2.0)
        if worker.is_alive():
            worker.terminate()


app = FastAPI(title="GLiNER2 Multi-LoRA Server", lifespan=lifespan)


@app.post("/ner", response_model=NERResponse)
async def ner_endpoint(req: NERRequest):
    if req.adapter_id != "base" and req.adapter_id not in dispatcher.loaded_adapters:
        raise HTTPException(
            status_code=400,
            detail={
                "error": "unknown_adapter_id",
                "adapter_id": req.adapter_id,
                "available_adapters": sorted(dispatcher.loaded_adapters),
            },
        )

    if dispatcher.request_queue.qsize() > QUEUE_DEPTH_LIMIT:
        raise HTTPException(
            status_code=503,
            detail={
                "error": "queue_full",
                "queue_depth": dispatcher.request_queue.qsize(),
                "limit": QUEUE_DEPTH_LIMIT,
                "retry_after_ms": 200,
            },
        )

    pr = PendingRequest(req)
    await dispatcher.request_queue.put(pr)
    try:
        worker_id, entities, inference_path = await asyncio.wait_for(pr.future, timeout=REQUEST_TIMEOUT)
    except asyncio.TimeoutError:
        pr.future.cancel()
        raise HTTPException(
            status_code=504,
            detail={
                "error": "inference_timeout",
                "adapter_id": req.adapter_id,
                "timeout_s": REQUEST_TIMEOUT,
                "queue_depth": dispatcher.request_queue.qsize(),
            },
        ) from None
    except Exception as err:
        raise HTTPException(status_code=500, detail=str(err)) from err

    latency_ms = (time.perf_counter() - pr.t0) * 1000.0
    labels = dispatcher.adapter_labels.get(req.adapter_id, BASE_LABELS)
    return NERResponse(
        entities=entities,
        adapter_id=req.adapter_id,
        labels=labels,
        latency_ms=round(latency_ms, 2),
        worker_id=worker_id,
        inference_path=inference_path,
    )


@app.get("/health")
async def health():
    total_alloc = sum(info["alloc"] for info in dispatcher.worker_vram.values())
    max_peak = max((info["peak"] for info in dispatcher.worker_vram.values()), default=0.0)
    return {
        "status": "ok",
        "version": SERVER_VERSION,
        "device": DEVICE,
        "model_id": MODEL_ID,
        "adapter_dir": ADAPTER_DIR,
        "num_workers": NUM_WORKERS,
        "loaded_adapters": sorted(dispatcher.loaded_adapters),
        "inference_paths": dispatcher.inference_paths,
        "dispatcher_queue_depth": dispatcher.request_queue.qsize(),
        "queue_limit": QUEUE_DEPTH_LIMIT,
        "vram_alloc_mb": round(total_alloc, 2),
        "vram_peak_mb": round(max_peak, 2),
        "workers": {
            worker_id: {
                "vram_alloc_mb": round(info["alloc"], 2),
                "vram_peak_mb": round(info["peak"], 2),
            }
            for worker_id, info in dispatcher.worker_vram.items()
        },
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "gliner_multi_lora_server:app",
        host="0.0.0.0",
        port=PORT,
        workers=1,
        loop="asyncio",
        log_level="info",
    )
