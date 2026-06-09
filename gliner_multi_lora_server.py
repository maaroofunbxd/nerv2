#!/usr/bin/env python3
"""GPU production entrypoint for GLiNER2 multi-LoRA inference."""

from __future__ import annotations

from ner.multi_lora.app import create_multi_lora_app, setup_logging
from ner.multi_lora.config import MultiLoraConfig
from ner.multi_lora.gpu_backend import GPUBackend

config = MultiLoraConfig.from_env()
setup_logging(config)
backend = GPUBackend(config)
app = create_multi_lora_app(
    config,
    backend,
    backend_name="gpu",
    title="GLiNER2 Multi-LoRA Server",
)

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "gliner_multi_lora_server:app",
        host="0.0.0.0",
        port=config.port,
        workers=1,
        loop="asyncio",
        log_level="info",
    )
