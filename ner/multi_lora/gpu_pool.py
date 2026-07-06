"""Multiprocessing GPU workers for multi-LoRA inference."""

from __future__ import annotations

import logging
import multiprocessing
import os
import time
from typing import Optional

from ner.multi_lora.config import MultiLoraConfig

logger = logging.getLogger("gliner.multi_lora.gpu")


class GPUWorker(multiprocessing.Process):
    def __init__(
        self,
        worker_id: int,
        config: MultiLoraConfig,
        in_queue: multiprocessing.Queue,
        out_queue: multiprocessing.Queue,
        ready_queue: multiprocessing.Queue,
    ):
        super().__init__()
        self.worker_id = worker_id
        self.config = config
        self.in_queue = in_queue
        self.out_queue = out_queue
        self.ready_queue = ready_queue

    def run(self):
        adapter_dir = self.config.adapter_dir
        model_id = self.config.model_id
        device = self.config.device
        base_labels = self.config.base_labels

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
        if not os.path.isdir(adapter_dir):
            self.ready_queue.put({"error": f"Adapter dir missing: {adapter_dir}"})
            return
        for name in sorted(os.listdir(adapter_dir)):
            final = os.path.join(adapter_dir, name, "model", "lora_adapter")
            if os.path.isdir(final):
                adapter_paths[name] = final
        all_names = sorted(adapter_paths.keys())
        if not all_names:
            self.ready_queue.put({"error": f"No adapters found under {adapter_dir}"})
            return

        t0 = time.perf_counter()
        model = GLiNER2.from_pretrained(model_id)
        for attr in ("encoder", "model", "span_extractor", "count_head"):
            if hasattr(model, attr):
                getattr(model, attr).to(device=device, dtype=torch.float16)
        for p in model.parameters():
            p.data = p.data.to(device=device, dtype=torch.float16)
        logger.info("[Worker %s] Base model loaded in %.0fms", self.worker_id, (time.perf_counter() - t0) * 1000)

        first = all_names[0]
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Found missing adapter keys")
            peft_bb = PeftModel.from_pretrained(model, adapter_paths[first], adapter_name=first)
        peft_bb.to(device=device, dtype=torch.float16)
        for pname, param in peft_bb.named_parameters():
            if f".{first}." in pname:
                param.data = param.data.to(device=device, dtype=torch.float16)
        for name in all_names[1:]:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="Found missing adapter keys")
                peft_bb.load_adapter(adapter_paths[name], adapter_name=name)
            for pname, param in peft_bb.named_parameters():
                if f".{name}." in pname:
                    param.data = param.data.to(device=device, dtype=torch.float16)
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
                        entry["lora_A"] = torch.zeros(rank, in_f, device=device)
                        entry["lora_B"] = torch.zeros(out_f, rank, device=device)
                    a_list.append(entry["lora_A"].to(device))
                    b_list.append(entry["lora_B"].to(device))
                kernel_dtype = torch.float16
                a_stacked = torch.stack([w.to(kernel_dtype) for w in a_list], dim=0).contiguous().to(device)
                b_stacked = torch.stack([w.to(kernel_dtype) for w in b_list], dim=0).contiguous().to(device)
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
                    peft_bb.batch_extract_entities(["word " * 10], base_labels)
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
        self.adapter_labels = {"base": list(base_labels)}
        for name in all_names:
            self.adapter_labels[name] = list(base_labels)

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
                                labels = self.adapter_labels.get(adapter_id, base_labels)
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
