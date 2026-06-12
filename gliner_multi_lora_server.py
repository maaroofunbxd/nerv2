#!/usr/bin/env python3
"""GPU production entrypoint for GLiNER2 multi-LoRA inference.

Defaults to the v4.25 continuous-batching runtime (PR #20 / gliner_multi_lora_server_v2.py).
Set GLINER_MULTI_LORA_RUNTIME=v1 to use the legacy multiprocessing worker-pool backend.
"""

from __future__ import annotations

import os

_RUNTIME = os.environ.get("GLINER_MULTI_LORA_RUNTIME", "v2").lower()

if _RUNTIME in ("v1", "legacy", "workers"):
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
else:
    from gliner_multi_lora_server_v2 import app  # noqa: F401

if __name__ == "__main__":
    import uvicorn

    if _RUNTIME in ("v1", "legacy", "workers"):
        from ner.multi_lora.config import MultiLoraConfig

        config = MultiLoraConfig.from_env()
        uvicorn.run(
            "gliner_multi_lora_server:app",
            host="0.0.0.0",
            port=config.port,
            workers=1,
            loop="asyncio",
            log_level="info",
        )
    else:
        from gliner_multi_lora_server_v2 import PORT

        uvicorn.run(
            "gliner_multi_lora_server:app",
            host="0.0.0.0",
            port=PORT,
            workers=1,
            loop="auto",
            log_level="info",
        )
