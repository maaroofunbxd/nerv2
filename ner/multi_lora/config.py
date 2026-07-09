from __future__ import annotations

import os
from dataclasses import dataclass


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


@dataclass(frozen=True)
class MultiLoraConfig:
    server_version: str
    model_id: str
    adapter_dir: str
    base_labels: list[str]
    num_workers: int
    max_pool: int
    request_timeout: float
    queue_depth_limit: int
    batch_wait_ms: float
    device: str
    port: int
    log_dir: str

    @classmethod
    def from_env(cls) -> MultiLoraConfig:
        return cls(
            server_version="4.21-gliner",
            model_id=os.environ.get("GLINER_MULTI_LORA_MODEL_ID", "fastino/gliner2-multi-v1"),
            adapter_dir=os.environ.get("GLINER_MULTI_LORA_ADAPTER_DIR", "./synthetic_adapters"),
            base_labels=_env_labels("GLINER_MULTI_LORA_BASE_LABELS", ["product_type", "modifier"]),
            num_workers=_env_int("GLINER_MULTI_LORA_NUM_WORKERS", 6),
            max_pool=_env_int("GLINER_MULTI_LORA_MAX_POOL", 40),
            request_timeout=_env_float("GLINER_MULTI_LORA_REQUEST_TIMEOUT_S", 0.39),
            queue_depth_limit=_env_int("GLINER_MULTI_LORA_QUEUE_DEPTH_LIMIT", 500),
            batch_wait_ms=_env_float("GLINER_MULTI_LORA_BATCH_WAIT_MS", 15.0),
            device=os.environ.get("GLINER_MULTI_LORA_DEVICE", "cuda"),
            port=_env_int("PORT", 8000),
            log_dir=os.environ.get("GLINER_MULTI_LORA_LOG_DIR", "logs"),
        )
