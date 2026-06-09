#!/usr/bin/env python3
"""CPU stub entrypoint for multi-LoRA dev/CI (no GPU or PyTorch)."""

from __future__ import annotations

from ner.multi_lora.app import create_multi_lora_app, setup_logging
from ner.multi_lora.config import MultiLoraConfig
from ner.multi_lora.stub_backend import StubBackend

config = MultiLoraConfig.from_env()
setup_logging(config)
backend = StubBackend(config.adapter_dir, config.base_labels)
app = create_multi_lora_app(
    config,
    backend,
    backend_name="stub",
    title="GLiNER2 Multi-LoRA Server (stub)",
)

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "stub_multi_lora_server:app",
        host="0.0.0.0",
        port=config.port,
        workers=1,
        loop="asyncio",
        log_level="info",
    )
