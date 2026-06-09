"""FastAPI app factory shared by stub and GPU multi-LoRA entrypoints."""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI

from ner import tag_pipeline
from ner.multi_lora.config import MultiLoraConfig
from ner.multi_lora.inference import InferenceBackend
from ner.multi_lora.routes import register_routes

logger = logging.getLogger("gliner.multi_lora")


def setup_logging(config: MultiLoraConfig) -> None:
    os.makedirs(config.log_dir, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-8s %(name)s - %(message)s",
        datefmt="%H:%M:%S",
        handlers=[
            logging.FileHandler(os.path.join(config.log_dir, "gliner_multi_lora.log")),
            logging.StreamHandler(),
        ],
        force=True,
    )


def create_multi_lora_app(
    config: MultiLoraConfig,
    backend: InferenceBackend,
    *,
    backend_name: str,
    title: str,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        tag_pipeline.ensure_nltk()
        logger.info("Starting %s (%s backend)", config.server_version, backend_name)
        backend.start()
        app.state.config = config
        app.state.backend = backend
        app.state.backend_name = backend_name
        yield
        backend.stop()

    app = FastAPI(title=title, lifespan=lifespan)
    register_routes(app, config)
    return app
