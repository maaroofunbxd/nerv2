#!/usr/bin/env python3
"""
GLiNER2 Multi-LoRA FastAPI Server v4.25
=======================================
Architecture: Single-Process Continuous-Batching Pipeline + CUDA Graphs

Changes vs v4.24, driven by measured v4.24 timings
(gpu(4)=40ms, gpu(28)=93ms  =>  T(B) ~= 31ms fixed + 2.2ms/item):

1. CUDA GRAPH REPLAY OF THE ENCODER (the ~31ms fixed cost killer):
   - The encoder forward (incl. SGMV-wrapped linears) is launch-bound on a
     T4: hundreds of tiny kernels + ~100 Python-wrapped linear layers per
     pass. Shapes are already quantized to (batch_bucket, seq_bucket), so
     each bucket is captured once at startup as a CUDA graph and replayed
     per batch.
   - vLLM's LoRAKernelMeta is designed for exactly this: its buffers are
     persistent; per batch we rebuild the token->adapter mapping eagerly
     (outside the graph), call meta.prepare_tensors() to refresh the
     buffers in place, copy input_ids/attention_mask into static buffers,
     and replay. Mixed-adapter batches work unchanged because the kernels
     read adapter indices from the refreshed meta buffers.
   - Anything dynamic (schema embedding extraction, span scoring, dense
     score stacking, the single .cpu() transfer) stays eager after replay.
   - Graph grid: GRAPH_BATCH_SIZES x GRAPH_SEQ_LENGTHS (~45 graphs on a
     shared memory pool). Shapes outside the grid fall back to the eager
     path automatically. Disable entirely with USE_CUDA_GRAPHS=0.

2. LATE BATCH FORMATION (fixes v4.24's eager-drain latency bug):
   - v4.24's batcher pulled requests out of the queue, prepped them, then
     blocked behind the GPU -- committing requests to small batches that
     then waited 2-3 GPU cycles in the pipeline (hence 147ms avg at
     100rps despite 40ms gpu time).
   - v4.25 gates draining on a pipeline credit. The credit is released by
     the GPU stage with an adaptive delay (~when the running batch is
     ema_prep away from finishing), so a batch is formed as late as
     possible while still overlapping its CPU prep with the previous
     batch's GPU pass. Requests stay in the request queue longer ->
     bigger batches, fewer cycles of waiting.

3. Misc: model.eval() + requires_grad_(False) everywhere; explicit final
   synchronize in the GPU stage; queue depth in the per-batch log line.

Compat: supports legacy GLINER_MULTI_LORA_* env names and PORT.
NUM_WORKERS/BATCH_WAIT env vars are accepted for compatibility and ignored.
"""

import os

# Must be set before torch is imported.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import asyncio
import time
import logging
import uuid
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any

import numpy as np
import torch
import torch.nn.functional as F
from pydantic import BaseModel
from fastapi import FastAPI, HTTPException
from contextlib import asynccontextmanager

# ══════════════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════════════

SERVER_VERSION = "4.25-v2"


def _env_first(*names: str, default: str) -> str:
    for name in names:
        raw = os.getenv(name)
        if raw is not None and raw != "":
            return raw
    return default


def _env_int(*names: str, default: int) -> int:
    raw = _env_first(*names, default=str(default))
    try:
        return int(raw)
    except (TypeError, ValueError):
        return default


def _env_float(*names: str, default: float) -> float:
    raw = _env_first(*names, default=str(default))
    try:
        return float(raw)
    except (TypeError, ValueError):
        return default


def _env_labels(*names: str, default: list[str]) -> list[str]:
    raw = _env_first(*names, default="")
    if not raw.strip():
        return list(default)
    labels = [part.strip() for part in raw.split(",") if part.strip()]
    return labels if labels else list(default)


MODEL_ID = _env_first("GLINER_MULTI_LORA_MODEL_ID", "MODEL_ID", default="fastino/gliner2-multi-v1")
ADAPTER_DIR = _env_first("GLINER_MULTI_LORA_ADAPTER_DIR", "ADAPTER_DIR", default="./synthetic_adapters")
NUM_WORKERS = _env_int("GLINER_MULTI_LORA_NUM_WORKERS", "NUM_WORKERS", default=1)  # accepted, not used
MAX_POOL = _env_int("GLINER_MULTI_LORA_MAX_POOL", "MAX_POOL", default=40)
REQUEST_TIMEOUT = _env_float("GLINER_MULTI_LORA_REQUEST_TIMEOUT_S", "REQUEST_TIMEOUT", default=0.39)
QUEUE_DEPTH_LIMIT = _env_int("GLINER_MULTI_LORA_QUEUE_DEPTH_LIMIT", "QUEUE_DEPTH_LIMIT", default=500)
BATCH_WAIT_MS = _env_float("GLINER_MULTI_LORA_BATCH_WAIT_MS", "BATCH_WAIT_MS", default=15.0)  # accepted, not used
DEVICE = _env_first("GLINER_MULTI_LORA_DEVICE", "DEVICE", default="cuda")
LOG_DIR = _env_first("GLINER_MULTI_LORA_LOG_DIR", "LOG_DIR", default="logs")
PORT = _env_int("PORT", default=8000)
PREP_THREADS      = int(os.getenv("PREP_THREADS", "2"))
POST_THREADS      = int(os.getenv("POST_THREADS", "2"))
USE_CUDA_GRAPHS   = os.getenv("USE_CUDA_GRAPHS", "1") == "1"
STALE_PURGE_MS    = max(50.0, REQUEST_TIMEOUT * 1000.0 - 40.0)

BASE_LABELS: list[str] = _env_labels(
    "GLINER_MULTI_LORA_BASE_LABELS",
    "BASE_LABELS",
    default=["product_type", "modifier"],
)

_HAS_COMPAT_NUM_WORKERS = (
    os.getenv("GLINER_MULTI_LORA_NUM_WORKERS") is not None or os.getenv("NUM_WORKERS") is not None
)
_HAS_COMPAT_BATCH_WAIT = (
    os.getenv("GLINER_MULTI_LORA_BATCH_WAIT_MS") is not None or os.getenv("BATCH_WAIT_MS") is not None
)

# Setup logging (after LOG_DIR is known)
os.makedirs(LOG_DIR, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s - %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.FileHandler(os.path.join(LOG_DIR, "gliner_multi_lora_v2.log")),
        logging.StreamHandler()
    ],
)
logger = logging.getLogger("gliner.multi_lora.v2")
logger.setLevel(logging.INFO)

# ── Shape buckets ─────────────────────────────────────────────────────
# Graph grid: every (B, L) combo here is captured as a CUDA graph.
# ~45 graphs on a shared pool. Keep the grid tight to your real traffic.
GRAPH_BATCH_SIZES  = [bs for bs in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16, 24, 32, 40] if bs <= MAX_POOL]
if MAX_POOL not in GRAPH_BATCH_SIZES:
    GRAPH_BATCH_SIZES.append(MAX_POOL)
GRAPH_SEQ_LENGTHS  = [32, 40, 48, 56, 64]

if USE_CUDA_GRAPHS:
    # Pad exactly onto the graph grid; longer sequences fall back to eager.
    PAD_BATCH_BUCKETS = list(GRAPH_BATCH_SIZES)
    PAD_SEQ_BUCKETS   = GRAPH_SEQ_LENGTHS + [80, 96, 128]   # >64 -> eager path
else:
    # v4.24-style fine-grained buckets for the eager path.
    PAD_BATCH_BUCKETS = sorted(set(list(range(1, 9)) + list(range(12, MAX_POOL + 1, 4)) + [MAX_POOL]))
    PAD_BATCH_BUCKETS = [bs for bs in PAD_BATCH_BUCKETS if bs <= MAX_POOL]
    PAD_SEQ_BUCKETS   = [2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16, 32, 40, 48, 56, 64, 128]

ADAPTER_LABELS: dict[str, list[str]] = {}
try:
    if os.path.isdir(ADAPTER_DIR):
        for _name in sorted(os.listdir(ADAPTER_DIR)):
            if os.path.isdir(os.path.join(ADAPTER_DIR, _name, "model", "lora_adapter")):
                ADAPTER_LABELS[_name] = BASE_LABELS
except Exception:
    pass

# ══════════════════════════════════════════════════════════════════════
# DATA SCHEMAS
# ══════════════════════════════════════════════════════════════════════

class NERRequest(BaseModel):
    text:       str
    adapter_id: str
    threshold:  float = 0.5

class Entity(BaseModel):
    text:  str
    label: str
    score: float

class NERResponse(BaseModel):
    entities:       list[Entity]
    adapter_id:     str
    labels:         list[str]
    latency_ms:     float
    worker_id:      int
    inference_path: str   # "sgmv-graph" | "sgmv" | "swap"

class PendingRequest:
    __slots__ = ("req", "future", "t0", "is_dummy")
    def __init__(self, req: NERRequest, is_dummy: bool = False):
        self.req    = req
        self.future: asyncio.Future = asyncio.get_running_loop().create_future()
        self.t0     = time.perf_counter()
        self.is_dummy = is_dummy

# ══════════════════════════════════════════════════════════════════════
# CACHING TOKENIZER WRAPPER (unchanged)
# ══════════════════════════════════════════════════════════════════════

class CachingTokenizer:
    def __init__(self, tokenizer):
        self._tokenizer = tokenizer
        self._tokenize_cache = {}
        self._encode_cache = {}

    def tokenize(self, text, **kwargs):
        if not kwargs and isinstance(text, str):
            if text not in self._tokenize_cache:
                self._tokenize_cache[text] = self._tokenizer.tokenize(text)
            return self._tokenize_cache[text]
        return self._tokenizer.tokenize(text, **kwargs)

    def convert_tokens_to_ids(self, tokens, **kwargs):
        if not kwargs:
            t_tuple = tuple(tokens) if isinstance(tokens, (list, tuple)) else tokens
            if t_tuple not in self._encode_cache:
                self._encode_cache[t_tuple] = self._tokenizer.convert_tokens_to_ids(tokens)
            return self._encode_cache[t_tuple]
        return self._tokenizer.convert_tokens_to_ids(tokens, **kwargs)

    def __getattr__(self, name):
        return getattr(self._tokenizer, name)

    def __call__(self, *args, **kwargs):
        return self._tokenizer(*args, **kwargs)

# ══════════════════════════════════════════════════════════════════════
# SGMV RUNTIME (persistent meta + scratch buffers; graph-compatible)
# ══════════════════════════════════════════════════════════════════════

@dataclass
class LayerLoRAStore:
    a_weights:     list
    b_weights:     list
    scaling:       float
    rank:          int
    adapter_order: list
    a_stacked:     Optional[torch.Tensor] = None
    b_stacked:     Optional[torch.Tensor] = None

@dataclass
class SGMVRuntime:
    layer_stores:    dict
    adapter_to_idx:  dict
    lora_kernel_meta_cls: Any = None
    lora_shrink: Any = None
    lora_expand: Any = None

    _batch_adapter_ids: list = field(default_factory=list)
    _batch_size:        int  = 0
    _current_attention_mask: Optional[torch.Tensor] = None
    _cached_meta_args:       dict = field(default_factory=dict)   # per-batch
    _cached_mapping:         dict = field(default_factory=dict)   # per-batch
    _cached_mask_max:        Optional[float] = None
    # Persistent across batches (required for CUDA graph replay):
    _meta_objects:           dict = field(default_factory=dict)   # (n_adapters, M) -> LoRAKernelMeta
    _buf_cache:              dict = field(default_factory=dict)   # (tag, *shape) -> tensor

    def set_batch(self, adapter_ids: list) -> None:
        self._batch_adapter_ids = list(adapter_ids)
        self._batch_size        = len(adapter_ids)

    def clear_batch(self) -> None:
        self._batch_adapter_ids      = []
        self._batch_size             = 0
        self._current_attention_mask = None
        self._cached_meta_args.clear()
        self._cached_mapping.clear()
        self._cached_mask_max        = None
        # _meta_objects and _buf_cache persist — captured graphs reference them.

    def _get_buf(self, tag: str, shape: tuple, device, dtype) -> torch.Tensor:
        key = (tag,) + shape
        buf = self._buf_cache.get(key)
        if buf is None:
            buf = torch.zeros(shape, device=device, dtype=dtype)
            self._buf_cache[key] = buf
        else:
            buf.zero_()
        return buf

    def build_mapping_from_total_tokens(self, total_tokens: int, device: torch.device) -> Optional[torch.Tensor]:
        if self._batch_size == 0 or total_tokens % self._batch_size != 0:
            return None

        dummy_idx = len(self.adapter_to_idx)
        mask = self._current_attention_mask
        mask_numel = mask.numel() if mask is not None else -1

        mapping_key = (total_tokens, total_tokens == mask_numel)
        if mapping_key in self._cached_mapping:
            return self._cached_mapping[mapping_key]

        if mask is not None and mask.size(0) == self._batch_size and mask_numel == total_tokens:
            seq_len = total_tokens // self._batch_size
            adapter_indices = [self.adapter_to_idx.get(aid, dummy_idx) for aid in self._batch_adapter_ids]
            adapter_tensor = torch.tensor(adapter_indices, dtype=torch.int32, device=device).view(-1, 1)
            full_adapter_mapping = adapter_tensor.expand(-1, seq_len).contiguous().view(-1)

            if self._cached_mask_max is None:
                self._cached_mask_max = float(mask.max())
            mask_max = self._cached_mask_max

            if mask_max > 0:
                flat_mask = (mask > 0).to(device=device, dtype=torch.int32).view(-1)
            else:
                flat_mask = (mask > -1).to(device=device, dtype=torch.int32).view(-1)
            res = torch.where(flat_mask == 1, full_adapter_mapping,
                              torch.tensor(dummy_idx, dtype=torch.int32, device=device))
            self._cached_mapping[mapping_key] = res
            return res

        seq_len = total_tokens // self._batch_size
        mapping: list = []
        for aid in self._batch_adapter_ids:
            k = self.adapter_to_idx.get(aid, dummy_idx)
            mapping.extend([k] * seq_len)
        res = torch.tensor(mapping, dtype=torch.int32, device=device)
        self._cached_mapping[mapping_key] = res
        return res

    def precompute_for_batch(self, B: int, L: int, attention_mask: torch.Tensor, device) -> None:
        """Builds the token->adapter mapping and refreshes the persistent
        LoRAKernelMeta buffers for this batch. MUST run OUTSIDE any CUDA
        graph; captured kernels read the refreshed buffers at replay."""
        if not self.layer_stores or self.lora_kernel_meta_cls is None:
            return
        M = B * L
        self._current_attention_mask = attention_mask
        mapping = self.build_mapping_from_total_tokens(M, device)
        if mapping is None:
            return
        any_store = next(iter(self.layer_stores.values()))
        n_adapters = len(any_store.a_weights)
        key = (M, M == attention_mask.numel())
        meta = self._meta_objects.get((n_adapters, M))
        if meta is None:
            meta = self.lora_kernel_meta_cls.make(max_loras=n_adapters, max_num_tokens=M, device=device)
            self._meta_objects[(n_adapters, M)] = meta
        meta.prepare_tensors(mapping)
        try:
            meta_args = meta.meta_args(M, specialize_active_lora=False)
        except TypeError:
            meta_args = meta.meta_args(M)
        self._cached_meta_args[key] = meta_args

    def apply_lora(self, qualified_path: str, x_2d: torch.Tensor, token_lora_mapping: torch.Tensor) -> torch.Tensor:
        store  = self.layer_stores[qualified_path]
        M      = x_2d.size(0)
        r      = store.rank
        device = x_2d.device
        dtype  = x_2d.dtype

        n_adapters = len(store.a_weights)
        mask_numel = self._current_attention_mask.numel() if self._current_attention_mask is not None else -1
        mapping_key = (M, M == mask_numel)
        meta_args = self._cached_meta_args.get(mapping_key)
        if meta_args is None:
            # Lazy fallback (eager path only; the graph path always
            # precomputes so capture never hits this branch).
            meta = self._meta_objects.get((n_adapters, M))
            if meta is None:
                meta = self.lora_kernel_meta_cls.make(max_loras=n_adapters, max_num_tokens=M, device=device)
                self._meta_objects[(n_adapters, M)] = meta
            meta.prepare_tensors(token_lora_mapping)
            try:
                meta_args = meta.meta_args(M, specialize_active_lora=False)
            except TypeError:
                meta_args = meta.meta_args(M)
            self._cached_meta_args[mapping_key] = meta_args

        kernel_dtype = torch.float16
        x_2d_h = x_2d if x_2d.dtype == kernel_dtype else x_2d.to(kernel_dtype)

        tmp   = self._get_buf("tmp", (1, M, r), device, kernel_dtype)
        out_h = self._get_buf("out", (M, store.b_stacked.size(1)), device, kernel_dtype)

        self.lora_shrink(x_2d_h.contiguous(), [store.a_stacked], tmp, *meta_args, store.scaling)
        self.lora_expand(tmp, [store.b_stacked], out_h, *meta_args)
        return out_h if dtype == kernel_dtype else out_h.to(dtype)


class SGMVLinearWrapper(torch.nn.Module):
    def __init__(self, base_linear: torch.nn.Linear, layer_name: str, runtime: SGMVRuntime):
        super().__init__()
        self.base_linear = base_linear
        self.layer_name  = layer_name
        self.runtime     = runtime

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
        orig_shape = x.shape
        x2d      = x.view(-1, x.shape[-1]).contiguous()
        base_out = F.linear(x2d, self.base_linear.weight, self.base_linear.bias)
        if self.layer_name in self.runtime.layer_stores and self.runtime._batch_size > 0:
            mapping = self.runtime.build_mapping_from_total_tokens(x2d.size(0), x2d.device)
            if mapping is not None:
                sgmv_out = self.runtime.apply_lora(self.layer_name, x2d, mapping)
                base_out = base_out + sgmv_out
        return base_out.view(*orig_shape[:-1], base_out.shape[-1])

# ══════════════════════════════════════════════════════════════════════
# MODEL RUNTIME + CUDA GRAPH REGISTRY
# ══════════════════════════════════════════════════════════════════════

class GraphEntry:
    __slots__ = ("graph", "input_ids", "mask", "out")

class ModelRuntime:
    def __init__(self):
        self.model = None
        self.sgmv: Optional[SGMVRuntime] = None
        self.device = None
        self.dtype = torch.float16
        self.adapter_labels: Dict[str, list] = {}
        self.sgmv_available = False
        self.graphs: Dict[tuple, GraphEntry] = {}   # (B, L) -> GraphEntry
        self.graphs_active = False

RT = ModelRuntime()
_schema_cache: dict = {}
_schema_lock = threading.Lock()


def initialize_runtime():
    """Load base model + adapters, build SGMV stores, patch layers,
    warm up, capture CUDA graphs."""
    import warnings
    import gc
    from peft import PeftModel
    from gliner2 import GLiNER2
    from transformers import logging as hf_logging

    # Tune GC to prevent massive "stop-the-world" latency spikes at 300 RPS
    gc.set_threshold(100000, 100, 100)

    warnings.filterwarnings("ignore", category=FutureWarning, module="torch.cuda")
    hf_logging.set_verbosity_error()

    torch.backends.cudnn.benchmark = False

    logger.info("[Init] Starting model and CUDA initialization...")

    try:
        import transformers.models.deberta_v2.modeling_deberta_v2 as m
        orig_build = m.build_relative_position
        _rel_pos_cache = {}
        def patched_build(*args, **kwargs):
            try:
                q_size = args[0].size(-2) if hasattr(args[0], 'size') else args[0]
                k_size = args[1].size(-2) if hasattr(args[1], 'size') else args[1]
            except Exception:
                q_size, k_size = args[0], args[1]
            
            bsz = kwargs.get('bucket_size', -1)
            mp = kwargs.get('max_position', -1)
            if len(args) > 2: bsz = args[2]
            if len(args) > 3: mp = args[3]
            
            key = (q_size, k_size, bsz, mp)
            if key not in _rel_pos_cache:
                res = orig_build(*args, **kwargs)
                _rel_pos_cache[key] = res.to('cuda')
            return _rel_pos_cache[key]
        m.build_relative_position = patched_build
        logger.info("[Init] Patched DeBERTa build_relative_position for CUDA graphs.")
    except Exception as e:
        logger.warning(f"[Init] Could not patch DeBERTa build_relative_position: {e}")

    sgmv_available = False
    _lora_shrink = _lora_expand = LoRAKernelMeta = None
    try:
        from vllm.lora.ops.triton_ops.lora_kernel_metadata import LoRAKernelMeta as _LKM
        from vllm.lora.ops.triton_ops.lora_shrink_op import _lora_shrink as _ls
        from vllm.lora.ops.triton_ops.lora_expand_op import _lora_expand as _le
        LoRAKernelMeta = _LKM
        _lora_shrink   = _ls
        _lora_expand   = _le
        sgmv_available = True
        logger.info("[Init] ✓ Triton SGMV operations loaded successfully.")
    except ImportError as e:
        logger.warning(f"[Init] Triton SGMV ops not found ({e}). Falling back to swap path.")

    adapter_paths: dict = {}
    if not os.path.isdir(ADAPTER_DIR):
        raise RuntimeError(f"ADAPTER_DIR '{ADAPTER_DIR}' does not exist")
    for name in sorted(os.listdir(ADAPTER_DIR)):
        final = os.path.join(ADAPTER_DIR, name, "model", "lora_adapter")
        if os.path.isdir(final):
            adapter_paths[name] = final
    if not adapter_paths:
        raise RuntimeError(f"No valid adapters found in '{ADAPTER_DIR}'")
    all_names = sorted(adapter_paths.keys())

    t0 = time.perf_counter()
    model = GLiNER2.from_pretrained(MODEL_ID)
    for attr in ("encoder", "model", "span_extractor", "count_head"):
        if hasattr(model, attr):
            getattr(model, attr).to(device="cuda", dtype=torch.float16)
    for p in model.parameters():
        p.data = p.data.to(device="cuda", dtype=torch.float16)
    logger.info(f"[Init] Base model loaded in {((time.perf_counter()-t0)*1000):.0f}ms.")

    import warnings as _w
    first = all_names[0]
    with _w.catch_warnings():
        _w.filterwarnings("ignore", message="Found missing adapter keys")
        peft_bb = PeftModel.from_pretrained(model, adapter_paths[first], adapter_name=first)
    peft_bb.to(device="cuda", dtype=torch.float16)
    for pname, param in peft_bb.named_parameters():
        if f".{first}." in pname:
            param.data = param.data.to(device="cuda", dtype=torch.float16)

    for name in all_names[1:]:
        with _w.catch_warnings():
            _w.filterwarnings("ignore", message="Found missing adapter keys")
            peft_bb.load_adapter(adapter_paths[name], adapter_name=name)
        for pname, param in peft_bb.named_parameters():
            if f".{name}." in pname:
                param.data = param.data.to(device="cuda", dtype=torch.float16)

    peft_bb.set_adapter(first)
    peft_bb.eval()
    for p in peft_bb.parameters():
        p.requires_grad_(False)
    torch.cuda.synchronize()

    def patch_tokenizer_with_cache(model_obj):
        tokenizer_candidates = []
        if hasattr(model_obj, "data_processor") and hasattr(model_obj.data_processor, "tokenizer"):
            tokenizer_candidates.append((model_obj.data_processor, "tokenizer"))
        if hasattr(model_obj, "tokenizer"):
            tokenizer_candidates.append((model_obj, "tokenizer"))
        if hasattr(model_obj, "base_model"):
            bm = model_obj.base_model
            if hasattr(bm, "model"):
                inner_m = bm.model
                if hasattr(inner_m, "data_processor") and hasattr(inner_m.data_processor, "tokenizer"):
                    tokenizer_candidates.append((inner_m.data_processor, "tokenizer"))
                if hasattr(inner_m, "tokenizer"):
                    tokenizer_candidates.append((inner_m, "tokenizer"))
        patched = 0
        for parent, attr in tokenizer_candidates:
            orig_tok = getattr(parent, attr)
            if not isinstance(orig_tok, CachingTokenizer):
                setattr(parent, attr, CachingTokenizer(orig_tok))
                patched += 1
        logger.info(f"[Init] Patched {patched} tokenizer references with CachingTokenizer.")

    patch_tokenizer_with_cache(peft_bb)

    def _detect_lora_module_types(adapter_path: str) -> list:
        import json
        config_path = os.path.join(adapter_path, "adapter_config.json")
        if os.path.exists(config_path):
            try:
                with open(config_path, "r") as f:
                    cfg = json.load(f)
                if "target_modules" in cfg and cfg["target_modules"]:
                    targets = cfg["target_modules"]
                    return targets if isinstance(targets, list) else [targets]
            except Exception:
                pass
        return []

    target_layers = _detect_lora_module_types(adapter_paths[first])

    def _build_sgmv_runtime(backbone, adapter_names, target_layers) -> SGMVRuntime:
        adapter_to_idx = {name: i for i, name in enumerate(adapter_names)}
        raw: dict = {}
        rank_by_path: dict = {}

        for param_name, param in backbone.named_parameters():
            is_lora_a = "lora_A" in param_name
            is_lora_b = "lora_B" in param_name
            if not (is_lora_a or is_lora_b):
                continue
            if not any(lk.lower() in param_name.lower() for lk in target_layers):
                continue

            qpath = param_name.split(".lora_A." if is_lora_a else ".lora_B.")[0]
            qpath = qpath.replace("base_model.model.", "", 1)
            ab_key = "lora_A" if is_lora_a else "lora_B"

            for name in adapter_names:
                if f".{name}." in param_name:
                    if qpath not in raw:
                        raw[qpath] = {n: {} for n in adapter_names}
                    raw[qpath][name][ab_key] = param.data.clone()
                    if is_lora_a:
                        rank_by_path[qpath] = param.data.shape[0]
                    break

        layer_stores: dict = {}
        for qpath, adapter_dict in raw.items():
            if qpath not in rank_by_path:
                continue
            rank   = rank_by_path[qpath]
            a_list: list = []
            b_list: list = []
            for name in adapter_names:
                d = adapter_dict[name]
                if "lora_A" not in d or "lora_B" not in d:
                    in_f  = a_list[0].shape[1] if a_list else 1
                    out_f = b_list[0].shape[0] if b_list else 1
                    d["lora_A"] = torch.zeros(rank, in_f,  device="cuda")
                    d["lora_B"] = torch.zeros(out_f, rank, device="cuda")
                a_list.append(d["lora_A"].to("cuda"))
                b_list.append(d["lora_B"].to("cuda"))

            a_list.append(torch.zeros_like(a_list[0]))
            b_list.append(torch.zeros_like(b_list[0]))

            kernel_dtype = torch.float16
            a_stacked = torch.stack([w.to(kernel_dtype) for w in a_list], dim=0).contiguous().to("cuda")
            b_stacked = torch.stack([w.to(kernel_dtype) for w in b_list], dim=0).contiguous().to("cuda")

            layer_stores[qpath] = LayerLoRAStore(
                a_weights=a_list, b_weights=b_list,
                scaling=2.0, rank=rank,
                adapter_order=list(adapter_names),
                a_stacked=a_stacked,
                b_stacked=b_stacked,
            )
        rt = SGMVRuntime(layer_stores=layer_stores, adapter_to_idx=adapter_to_idx)
        rt.lora_kernel_meta_cls = LoRAKernelMeta
        rt.lora_shrink = _lora_shrink
        rt.lora_expand = _lora_expand
        return rt

    runtime = _build_sgmv_runtime(peft_bb, all_names, target_layers)

    gliner_model = peft_bb.base_model.model if hasattr(peft_bb, "base_model") else peft_bb
    transformer = getattr(gliner_model, "model", None) or getattr(gliner_model, "encoder", None)
    if transformer is not None:
        orig_forward = transformer.forward
        def patched_forward(*args, **kwargs):
            attention_mask = kwargs.get("attention_mask", None)
            if attention_mask is None and len(args) > 1:
                attention_mask = args[1]
            runtime._current_attention_mask = attention_mask
            return orig_forward(*args, **kwargs)
        transformer.forward = patched_forward

    _PEFT_SKIP = {"lora_a", "lora_b", "lora_embedding_a", "lora_embedding_b", "lora_dropout", "modules_to_save"}
    for name, module in list(peft_bb.named_modules()):
        is_plain = isinstance(module, torch.nn.Linear)
        is_peft  = isinstance(module, torch.nn.Module) and hasattr(module, "base_layer")
        if not (is_plain or is_peft):
            continue
        if {p.lower() for p in name.split(".")} & _PEFT_SKIP:
            continue
        if not any(lk.lower() in name.lower() for lk in target_layers):
            continue
        qname = name.replace("base_model.model.", "", 1)
        if qname not in runtime.layer_stores:
            continue

        base_linear = module.base_layer if is_peft else module
        wrapper     = SGMVLinearWrapper(base_linear, qname, runtime)
        parts  = name.split(".")
        parent = peft_bb
        for part in parts[:-1]:
            parent = getattr(parent, part)
        setattr(parent, parts[-1], wrapper)

    peft_bb.disable_adapter_layers()
    torch.cuda.synchronize()

    RT.model = peft_bb
    RT.sgmv = runtime
    RT.device = torch.device("cuda")
    RT.sgmv_available = sgmv_available
    RT.adapter_labels = {"base": BASE_LABELS}
    for name in all_names:
        RT.adapter_labels[name] = ADAPTER_LABELS.get(name, BASE_LABELS)

    # ── Warmup / CUDA graph capture ──────────────────────────────────
    if USE_CUDA_GRAPHS:
        captured = _capture_cuda_graphs(peft_bb, runtime, all_names[0])
        RT.graphs_active = captured > 0
        if not RT.graphs_active:
            logger.warning("[Init] No CUDA graphs captured — running fully eager.")
        else:
            logger.info("[Init] Warming up post-encoder eager layers...")
    
    # Always run full-pipeline eager warmup. If graphs are active, this
    # cleanly warms up the graph-replay path + post-encoder cuBLAS/allocations.
    _eager_warmup(peft_bb, runtime, all_names[0])

    torch.cuda.synchronize()
    vram_alloc = torch.cuda.memory_allocated() / 1024**2
    vram_peak  = torch.cuda.max_memory_allocated() / 1024**2
    logger.info(f"[Init] Initialization finished. Graphs: {len(RT.graphs)}. "
                f"VRAM: Alloc={vram_alloc:.1f}MB, Peak={vram_peak:.1f}MB")


def _seed_token_row(model, L: int) -> torch.Tensor:
    """A realistic input_ids row of length L for warm/capture inputs."""
    seed_batch, _, _ = prepare_batch_for_inference(
        model, ["sample product query text for warmup purposes only"], list(BASE_LABELS))
    row = seed_batch.input_ids[0]
    pad_id = getattr(model.processor.tokenizer, "pad_token_id", 0)
    if pad_id is None:
        pad_id = 0
    if row.size(0) < L:
        row = F.pad(row, (0, L - row.size(0)), value=pad_id)
    else:
        row = row[:L]
    return row


def _eager_warmup(model, runtime, first_adapter):
    logger.info(f"[Init] Eager warmup over {len(PAD_BATCH_BUCKETS)}x{len(PAD_SEQ_BUCKETS)} shape grid...")
    t0 = time.perf_counter()
    done = 0
    for B in PAD_BATCH_BUCKETS:
        try:
            for L in PAD_SEQ_BUCKETS:
                texts = ["word " * max(1, L // 2)] * B
                batch, _, _ = prepare_batch_for_inference(model, texts, list(BASE_LABELS))
                gpu_run_batch(batch, [first_adapter] * B)
                done += 1
        except Exception as e:
            logger.warning(f"[Init] Eager warmup failed at B={B}: {e}")
    logger.info(f"[Init] Eager warmup done: {done} combos in {time.perf_counter()-t0:.2f}s")


def _capture_cuda_graphs(model, runtime, first_adapter) -> int:
    """Capture the encoder forward per (B, L) bucket. SGMV mapping/meta is
    precomputed outside the capture; the captured kernels read the
    persistent meta buffers, which prepare_tensors refreshes per batch."""
    device = RT.device
    pool = torch.cuda.graph_pool_handle()
    captured = 0
    t_start = time.perf_counter()
    logger.info(f"[Init] Capturing CUDA graphs for {len(GRAPH_BATCH_SIZES)} batch sizes "
                f"x {len(GRAPH_SEQ_LENGTHS)} sequence lengths...")

    for L in GRAPH_SEQ_LENGTHS:
        row = _seed_token_row(model, L)
        for B in GRAPH_BATCH_SIZES:
            try:
                static_ids  = row.unsqueeze(0).repeat(B, 1).to(device).contiguous()
                static_mask = torch.ones(B, L, dtype=torch.long, device=device)

                runtime.set_batch([first_adapter] * B)
                runtime.precompute_for_batch(B, L, static_mask, device)

                with torch.no_grad():
                    # Eager warm runs (cuDNN autotune, Triton compile) on
                    # this exact shape before capture.
                    for _ in range(2):
                        model.encoder(input_ids=static_ids, attention_mask=static_mask)
                    torch.cuda.synchronize()

                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, pool=pool):
                        static_out = model.encoder(
                            input_ids=static_ids,
                            attention_mask=static_mask
                        ).last_hidden_state

                entry = GraphEntry()
                entry.graph     = g
                entry.input_ids = static_ids
                entry.mask      = static_mask
                entry.out       = static_out
                RT.graphs[(B, L)] = entry
                captured += 1
            except Exception as e:
                logger.warning(f"[Init] Graph capture failed for (B={B}, L={L}): {e}")
                logger.warning("[Init] Aborting further graph captures to prevent pool corruption.")
                runtime.clear_batch()
                return captured
            finally:
                runtime.clear_batch()

    torch.cuda.synchronize()
    logger.info(f"[Init] Captured {captured} CUDA graphs in {time.perf_counter()-t_start:.2f}s. "
                f"VRAM now {torch.cuda.memory_allocated()/1024**2:.1f}MB")
    return captured

# ══════════════════════════════════════════════════════════════════════
# STAGE 1 — CPU PREP
# ══════════════════════════════════════════════════════════════════════

def prepare_batch_for_inference(model, texts, entity_types):
    """CPU-only phase: tokenize, collate, pad to seq bucket."""
    if not texts:
        return None, 0, 0

    cache_key = tuple(sorted(entity_types))
    schema_dict = _schema_cache.get(cache_key)
    if schema_dict is None:
        with _schema_lock:
            schema_dict = _schema_cache.get(cache_key)
            if schema_dict is None:
                schema_dict = model.create_schema().entities(list(entity_types)).build()
                _schema_cache[cache_key] = schema_dict
    dataset = list(zip(texts, [schema_dict] * len(texts)))

    collator = getattr(model, "_inference_collator", None)
    if collator is None:
        from gliner2.inference.engine import ExtractorCollator
        collator = ExtractorCollator(model.processor, is_training=False)
        model._inference_collator = collator

    batch = collator(dataset)

    L = batch.input_ids.size(1)
    L_quantized = L
    for val in PAD_SEQ_BUCKETS:
        if val >= L:
            L_quantized = val
            break
    else:
        L_quantized = ((L + 15) // 16) * 16

    if L_quantized > L:
        pad_len = L_quantized - L
        pad_token_id = getattr(model.processor.tokenizer, "pad_token_id", 0)
        if pad_token_id is None:
            pad_token_id = 0

        for attr_name in dir(batch):
            if attr_name.startswith("_"):
                continue
            try:
                val = getattr(batch, attr_name)
                if torch.is_tensor(val) and val.dim() >= 2 and val.size(1) == L:
                    pad_val = pad_token_id if "input_ids" in attr_name else 0
                    if val.dim() == 2:
                        padded_val = F.pad(val, (0, pad_len), value=pad_val)
                    elif val.dim() == 3:
                        padded_val = F.pad(val, (0, 0, 0, pad_len), value=pad_val)
                    else:
                        padded_val = val
                    setattr(batch, attr_name, padded_val)
            except Exception:
                pass

        if isinstance(batch, dict):
            for key, val in batch.items():
                if torch.is_tensor(val) and val.dim() >= 2 and val.size(1) == L:
                    pad_val = pad_token_id if "input_ids" in key else 0
                    if val.dim() == 2:
                        padded_val = F.pad(val, (0, pad_len), value=pad_val)
                    elif val.dim() == 3:
                        padded_val = F.pad(val, (0, 0, 0, pad_len), value=pad_val)
                    else:
                        padded_val = val
                    batch[key] = padded_val

    return batch, L, L_quantized

# ══════════════════════════════════════════════════════════════════════
# STAGE 2 — GPU (graph replay when bucket matches; eager fallback)
# ══════════════════════════════════════════════════════════════════════

def gpu_run_batch(batch, adapter_ids):
    """GPU phase. One bulk device->host transfer; encoder via CUDA graph
    replay when the (B, L) bucket was captured."""
    model = RT.model
    runtime = RT.sgmv
    if batch is None:
        return {"batch_size": 0}

    runtime.set_batch(adapter_ids)
    used_graph = False
    try:
        with torch.inference_mode():
            device = next(model.parameters()).device
            dtype  = next(model.parameters()).dtype
            batch = batch.to(device, dtype if dtype != torch.float32 else None)

            B = len(batch)
            L = batch.input_ids.size(1)
            entry = RT.graphs.get((B, L)) if RT.graphs_active else None

            if entry is not None:
                # Refresh static inputs (D2D) + SGMV meta buffers, replay.
                entry.input_ids.copy_(batch.input_ids)
                entry.mask.copy_(batch.attention_mask)
                runtime.precompute_for_batch(B, L, entry.mask, device)
                entry.graph.replay()
                last_hidden = entry.out
                ids_for_extract = entry.input_ids
                used_graph = True
            else:
                runtime.precompute_for_batch(B, L, batch.attention_mask, device)
                last_hidden = model.encoder(
                    input_ids=batch.input_ids,
                    attention_mask=batch.attention_mask
                ).last_hidden_state
                ids_for_extract = batch.input_ids

            all_token_embs, all_schema_embs = model.processor.extract_embeddings_from_batch(
                last_hidden, ids_for_extract, batch
            )

            span_samples = [i for i in range(B) if all_token_embs[i].numel() > 0]
            span_embs = [all_token_embs[i] for i in span_samples]
            all_span_info = [None] * B
            if span_samples:
                span_results = model.compute_span_rep_batched(span_embs)
                for idx, si in zip(span_samples, span_results):
                    all_span_info[idx] = si

            if all_schema_embs and all_schema_embs[0]:
                embs = torch.stack(all_schema_embs[0][0])
                count_logits = model.count_pred(embs[0].unsqueeze(0))
                pred_count = int(count_logits.argmax(dim=1).item())
                struct_proj = model.count_embed(embs[1:], pred_count) if pred_count > 0 else None
            else:
                struct_proj = None

            text_lens = [0] * B
            per_sample_scores = [None] * B
            Tmax, C, K = 0, 0, 0

            if struct_proj is not None:
                for i in range(B):
                    if all_span_info[i] is None:
                        continue
                    span_rep = all_span_info[i]["span_rep"]
                    tl = len(batch.start_mappings[i])
                    if tl <= 0:
                        continue
                    ss = torch.sigmoid(
                        torch.einsum("lkd,bpd->bplk", span_rep, struct_proj)
                    )[0, :, -tl:]
                    per_sample_scores[i] = ss
                    text_lens[i] = tl
                    Tmax = max(Tmax, tl)
                    C = ss.size(0)
                    K = ss.size(2)

            dense_cpu = None
            if Tmax > 0:
                dense = torch.zeros((B, C, Tmax, K), device=device, dtype=torch.float32)
                for i, ss in enumerate(per_sample_scores):
                    if ss is not None:
                        dense[i, :, :ss.size(1), :] = ss.float()
                dense_cpu = dense.cpu().numpy()   # the single bulk transfer

            schema_tokens, start_maps, end_maps, orig_texts = [], [], [], []
            for i in range(B):
                try:
                    schema_tokens.append(batch.schema_tokens_list[i][0])
                except Exception:
                    schema_tokens.append([])
                try:
                    start_maps.append(batch.start_mappings[i])
                    end_maps.append(batch.end_mappings[i])
                except Exception:
                    start_maps.append({})
                    end_maps.append({})
                try:
                    orig_texts.append(batch.original_texts[i])
                except Exception:
                    orig_texts.append("")

            torch.cuda.synchronize()  # static graph buffers must be free before next replay

            return {
                "batch_size": B,
                "dense": dense_cpu,
                "text_lens": text_lens,
                "schema_tokens": schema_tokens,
                "start_mappings": start_maps,
                "end_mappings": end_maps,
                "original_texts": orig_texts,
                "used_graph": used_graph,
            }
    finally:
        runtime.clear_batch()

# ══════════════════════════════════════════════════════════════════════
# STAGE 3 — CPU POSTPROCESS
# ══════════════════════════════════════════════════════════════════════

def postprocess_batch(out, thresholds):
    B = out.get("batch_size", 0)
    results = []
    dense = out.get("dense")
    for i in range(B):
        tl = out["text_lens"][i]
        if tl <= 0 or dense is None:
            results.append([])
            continue
        thr = thresholds[i] if i < len(thresholds) else 0.5
        scores = dense[i, :, :tl, :]
        cand = np.argwhere(scores >= thr)
        if cand.size == 0:
            results.append([])
            continue
        vals = scores[cand[:, 0], cand[:, 1], cand[:, 2]]
        ends = cand[:, 1] + cand[:, 2] + 1
        ok = ends <= tl
        cand, vals, ends = cand[ok], vals[ok], ends[ok]
        if vals.size == 0:
            results.append([])
            continue

        order = np.argsort(-vals)
        occupied = np.zeros(tl, dtype=bool)

        schema_toks = out["schema_tokens"][i]
        field_names = []
        for j in range(len(schema_toks) - 1):
            if schema_toks[j] in ("[E]", "[C]", "[R]"):
                field_names.append(schema_toks[j + 1])

        start_map = out["start_mappings"][i]
        end_map   = out["end_mappings"][i]
        otext     = out["original_texts"][i]

        ents = []
        for j in order:
            c = int(cand[j, 0]); s = int(cand[j, 1]); e = int(ends[j])
            if occupied[s:e].any():
                continue
            occupied[s:e] = True
            try:
                cs = start_map[s]
                ce = end_map[e - 1]
                tspan = otext[cs:ce].strip()
                if tspan:
                    ents.append({
                        "text":  tspan,
                        "label": field_names[c] if c < len(field_names) else str(c),
                        "score": float(vals[j]),
                    })
            except (IndexError, KeyError):
                pass
        results.append(ents)
    return results

# ══════════════════════════════════════════════════════════════════════
# PIPELINE — continuous batching with LATE drain (credit-gated)
# ══════════════════════════════════════════════════════════════════════

@dataclass
class PipelineItem:
    batch_id: str
    pool: list
    adapter_ids: list
    thresholds: list
    batch: Any = None
    L: int = 0
    L_quantized: int = 0
    real_size: int = 0
    prep_ms: float = 0.0
    gpu_ms: float = 0.0
    used_graph: bool = False

class PipelineState:
    def __init__(self):
        self.request_queue: asyncio.Queue = asyncio.Queue()
        self.prepared_queue: asyncio.Queue = asyncio.Queue(maxsize=1)
        self.post_queue: asyncio.Queue = asyncio.Queue(maxsize=4)
        # Late-drain gate: the batcher may only drain the request queue
        # when it holds this credit. The GPU stage hands the credit back
        # with an adaptive delay so draining happens roughly ema_prep
        # before the GPU frees up — requests stay queued as long as
        # possible and join the largest possible batch.
        self.drain_credit: Optional[asyncio.Semaphore] = None
        self.shutdown_event = asyncio.Event()
        self.prep_pool: Optional[ThreadPoolExecutor] = None
        self.gpu_pool:  Optional[ThreadPoolExecutor] = None
        self.post_pool: Optional[ThreadPoolExecutor] = None
        self.tasks: List[asyncio.Task] = []
        self.batches_done = 0
        self.ema_gpu_ms: float = 0.0
        self.ema_prep_ms: float = 0.0

PIPE = PipelineState()
_EMA_ALPHA = 0.2
DUMMY_REQ = NERRequest(text="dummy", adapter_id="base", threshold=0.5)


def _fail_pool(pool, exc):
    for pr in pool:
        if not pr.is_dummy and not pr.future.done():
            pr.future.set_exception(exc)


async def _batcher_task():
    loop = asyncio.get_running_loop()
    while not PIPE.shutdown_event.is_set():
        try:
            await PIPE.drain_credit.acquire()

            first = await PIPE.request_queue.get()
            pool = [first]
            while len(pool) < MAX_POOL:
                try:
                    pool.append(PIPE.request_queue.get_nowait())
                except asyncio.QueueEmpty:
                    break

            now = time.perf_counter()
            live = []
            for pr in pool:
                if pr.future.done():
                    continue
                if (now - pr.t0) * 1000.0 > STALE_PURGE_MS:
                    pr.future.set_exception(
                        TimeoutError(f"Purged after {(now - pr.t0)*1000:.0f}ms in queue"))
                    continue
                live.append(pr)
            if not live:
                PIPE.drain_credit.release()
                continue

            B = len(live)
            B_quantized = B
            for bs in PAD_BATCH_BUCKETS:
                if bs >= B:
                    B_quantized = bs
                    break
            else:
                B_quantized = MAX_POOL
            for _ in range(B_quantized - B):
                live.append(PendingRequest(DUMMY_REQ, is_dummy=True))

            adapter_ids = [pr.req.adapter_id for pr in live]
            thresholds  = [pr.req.threshold for pr in live]
            texts       = [pr.req.text for pr in live]
            batch_labels = list({lbl for aid in adapter_ids
                                 for lbl in RT.adapter_labels.get(aid, BASE_LABELS)})

            item = PipelineItem(
                batch_id=str(uuid.uuid4()),
                pool=live, adapter_ids=adapter_ids, thresholds=thresholds,
                real_size=B,
            )

            t0 = time.perf_counter()
            try:
                item.batch, item.L, item.L_quantized = await loop.run_in_executor(
                    PIPE.prep_pool, prepare_batch_for_inference, RT.model, texts, batch_labels)
            except Exception as exc:
                logger.error(f"[Batcher] Prep failed for batch {item.batch_id}: {exc}", exc_info=True)
                _fail_pool(live, RuntimeError(f"prep failed: {exc}"))
                PIPE.drain_credit.release()
                continue
            item.prep_ms = (time.perf_counter() - t0) * 1000.0
            PIPE.ema_prep_ms = (1 - _EMA_ALPHA) * PIPE.ema_prep_ms + _EMA_ALPHA * item.prep_ms

            await PIPE.prepared_queue.put(item)
        except asyncio.CancelledError:
            break
        except Exception as e:
            logger.error(f"[Batcher] error: {e}", exc_info=True)


async def _gpu_task():
    loop = asyncio.get_running_loop()
    while not PIPE.shutdown_event.is_set():
        try:
            item = await PIPE.prepared_queue.get()

            # Hand the drain credit back with an adaptive delay so the
            # NEXT batch is formed ~ema_prep before this one finishes:
            # late enough that requests keep accumulating, early enough
            # that its prep fully overlaps this GPU pass.
            delay_ms = max(0.0, 0.5 * (PIPE.ema_gpu_ms - PIPE.ema_prep_ms - 5.0))
            loop.call_later(delay_ms / 1000.0, PIPE.drain_credit.release)

            t0 = time.perf_counter()
            try:
                out = await loop.run_in_executor(
                    PIPE.gpu_pool, gpu_run_batch, item.batch, item.adapter_ids)
            except Exception as exc:
                logger.error(f"[GPU] Inference failed for batch {item.batch_id}: {exc}", exc_info=True)
                _fail_pool(item.pool, RuntimeError(f"inference failed: {exc}"))
                continue
            item.gpu_ms = (time.perf_counter() - t0) * 1000.0
            item.used_graph = bool(out.get("used_graph", False))
            PIPE.ema_gpu_ms = (1 - _EMA_ALPHA) * PIPE.ema_gpu_ms + _EMA_ALPHA * item.gpu_ms
            item.batch = None
            await PIPE.post_queue.put((item, out))
        except asyncio.CancelledError:
            break
        except Exception as e:
            logger.error(f"[GPU] task error: {e}", exc_info=True)


async def _post_task():
    loop = asyncio.get_running_loop()
    while not PIPE.shutdown_event.is_set():
        try:
            item, out = await PIPE.post_queue.get()
            t0 = time.perf_counter()
            try:
                results = await loop.run_in_executor(
                    PIPE.post_pool, postprocess_batch, out, item.thresholds)
            except Exception as exc:
                logger.error(f"[Post] Decode failed for batch {item.batch_id}: {exc}", exc_info=True)
                _fail_pool(item.pool, RuntimeError(f"postprocess failed: {exc}"))
                continue
            post_ms = (time.perf_counter() - t0) * 1000.0

            for pr, ents in zip(item.pool, results):
                if not pr.is_dummy and not pr.future.done():
                    pr.future.set_result((0, ents))

            PIPE.batches_done += 1
            logger.info(
                f"[Pipeline] Batch {item.batch_id} (size {len(item.pool)}, real {item.real_size}), "
                f"len without WARMUP_SEQ_LENGTHS: {item.L}, len with WARMUP_SEQ_LENGTHS: {item.L_quantized}, "
                f"prep {item.prep_ms:.1f}ms | gpu {item.gpu_ms:.1f}ms{' (graph)' if item.used_graph else ''} | "
                f"post {post_ms:.1f}ms | qdepth {PIPE.request_queue.qsize()}"
            )
        except asyncio.CancelledError:
            break
        except Exception as e:
            logger.error(f"[Post] task error: {e}", exc_info=True)

# ══════════════════════════════════════════════════════════════════════
# LIFESPAN
# ══════════════════════════════════════════════════════════════════════

@asynccontextmanager
async def lifespan(app: FastAPI):
    sep = "═" * 68
    print(sep)
    print("  STARTUP — v4.25 (Continuous Batching + CUDA Graphs)")
    print(f"  MAX_POOL={MAX_POOL}  cuda_graphs={USE_CUDA_GRAPHS}  "
          f"prep_threads={PREP_THREADS}  post_threads={POST_THREADS}")
    if _HAS_COMPAT_NUM_WORKERS:
        logger.info(
            "[Compat] NUM_WORKERS accepted as %s but ignored by v2 single-process pipeline.",
            NUM_WORKERS,
        )
    if _HAS_COMPAT_BATCH_WAIT:
        logger.info(
            "[Compat] BATCH_WAIT_MS accepted as %s but ignored by v2 continuous batching.",
            BATCH_WAIT_MS,
        )
    print(sep)

    await asyncio.to_thread(initialize_runtime)

    PIPE.drain_credit = asyncio.Semaphore(1)
    PIPE.prep_pool = ThreadPoolExecutor(max_workers=PREP_THREADS, thread_name_prefix="prep")
    PIPE.gpu_pool  = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gpu")
    PIPE.post_pool = ThreadPoolExecutor(max_workers=POST_THREADS, thread_name_prefix="post")

    PIPE.tasks = [
        asyncio.create_task(_batcher_task()),
        asyncio.create_task(_gpu_task()),
        asyncio.create_task(_post_task()),
    ]
    logger.info("[Lifespan] Pipeline tasks started. Server ready.")

    yield

    logger.info("[Lifespan] Shutting down...")
    PIPE.shutdown_event.set()
    for t in PIPE.tasks:
        t.cancel()
    for pool in (PIPE.prep_pool, PIPE.gpu_pool, PIPE.post_pool):
        if pool:
            pool.shutdown(wait=False, cancel_futures=True)
    logger.info("[Lifespan] Cleanup completed.")

# ══════════════════════════════════════════════════════════════════════
# FASTAPI APP
# ══════════════════════════════════════════════════════════════════════

app = FastAPI(title="GLiNER2 Multi-LoRA Server v4.25", lifespan=lifespan)

async def _run_ner_request(req: NERRequest) -> dict:
    if req.adapter_id not in ADAPTER_LABELS and req.adapter_id != "base":
        raise HTTPException(
            status_code=400,
            detail={
                "error": "unknown_adapter_id",
                "adapter_id": req.adapter_id,
                "available_adapters": sorted(ADAPTER_LABELS.keys()),
            },
        )

    if PIPE.request_queue.qsize() > QUEUE_DEPTH_LIMIT:
        raise HTTPException(status_code=503, detail={
            "error": "queue_full",
            "queue_depth": PIPE.request_queue.qsize(),
            "limit": QUEUE_DEPTH_LIMIT,
            "retry_after_ms": 200,
        })

    pr = PendingRequest(req)
    await PIPE.request_queue.put(pr)

    try:
        worker_id, entities = await asyncio.wait_for(pr.future, timeout=REQUEST_TIMEOUT)
    except (asyncio.TimeoutError, TimeoutError):
        pr.future.cancel()
        logger.warning(f"[Endpoint] Request timeout for adapter {req.adapter_id} after "
                       f"{REQUEST_TIMEOUT}s (queue_depth={PIPE.request_queue.qsize()})")
        raise HTTPException(status_code=504, detail={
            "error": "inference_timeout",
            "adapter_id": req.adapter_id,
            "timeout_s": REQUEST_TIMEOUT,
            "queue_depth": PIPE.request_queue.qsize(),
        })
    except Exception as exc:
        logger.error(f"[Endpoint] Exception in /ner endpoint: {exc}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))

    latency_ms = (time.perf_counter() - pr.t0) * 1000
    labels = ADAPTER_LABELS.get(req.adapter_id, BASE_LABELS)

    path = "sgmv-graph" if RT.graphs_active else ("sgmv" if RT.sgmv_available else "swap")
    return {
        "entities": entities,
        "adapter_id": req.adapter_id,
        "labels": labels,
        "latency_ms": round(latency_ms, 2),
        "worker_id": worker_id,
        "inference_path": path,
    }


async def _predict_text(text: str, adapter_id: str, threshold: float) -> dict:
    return await _run_ner_request(NERRequest(text=text, adapter_id=adapter_id, threshold=threshold))


@app.post("/ner", response_model=NERResponse)
async def ner_endpoint(req: NERRequest):
    return await _run_ner_request(req)

@app.get("/health")
async def health():
    alloc = torch.cuda.memory_allocated() / 1024**2 if torch.cuda.is_available() else 0.0
    peak  = torch.cuda.max_memory_allocated() / 1024**2 if torch.cuda.is_available() else 0.0
    path = "sgmv-graph" if RT.graphs_active else ("sgmv" if RT.sgmv_available else "swap")
    loaded_adapters = sorted([name for name in RT.adapter_labels.keys() if name != "base"])
    return {
        "status": "ok",
        "version": SERVER_VERSION,
        "device": DEVICE,
        "model_id": MODEL_ID,
        "adapter_dir": ADAPTER_DIR,
        "num_workers": NUM_WORKERS,
        "loaded_adapters": loaded_adapters,
        "inference_paths": {0: path},
        "architecture": "continuous-batching pipeline + cuda graphs",
        "cuda_graphs": len(RT.graphs),
        "dispatcher_queue_depth": PIPE.request_queue.qsize(),
        "queue_limit": QUEUE_DEPTH_LIMIT,
        "batches_done": PIPE.batches_done,
        "ema_gpu_ms": round(PIPE.ema_gpu_ms, 1),
        "ema_prep_ms": round(PIPE.ema_prep_ms, 1),
        "vram_alloc_mb": round(alloc, 2),
        "vram_peak_mb": round(peak, 2),
        "workers": {
            0: {
                "vram_alloc_mb": round(alloc, 2),
                "vram_peak_mb": round(peak, 2),
            }
        },
    }

# ══════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════════════



from ner.multi_lora.v2_tag_routes import register_v2_tag_routes

register_v2_tag_routes(
    app,
    predict=_predict_text,
    available_adapters=lambda: set(ADAPTER_LABELS.keys()),
)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "gliner_multi_lora_server_v2:app",
        host="0.0.0.0",
        port=PORT,
        workers=1,
        loop="auto",
        log_level="info",
    )
