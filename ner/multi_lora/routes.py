"""Shared HTTP routes for multi-LoRA stub and GPU entrypoints."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException, Query, Request

from ner import tag_pipeline
from ner.multi_lora.config import MultiLoraConfig
from ner.multi_lora.inference import InferenceBackend
from ner.multi_lora.schemas import NERRequest, NERResponse
from ner.utils.understandings import get_understandings


def register_routes(app: FastAPI, config: MultiLoraConfig) -> None:
    def _backend(request: Request) -> InferenceBackend:
        return request.app.state.backend

    def _validate_adapter_id(backend: InferenceBackend, adapter_id: str) -> None:
        if adapter_id != "base" and adapter_id not in backend.loaded_adapters:
            raise HTTPException(
                status_code=400,
                detail={
                    "error": "unknown_adapter_id",
                    "adapter_id": adapter_id,
                    "available_adapters": sorted(backend.loaded_adapters),
                },
            )

    async def _run_ner(
        backend: InferenceBackend, text: str, adapter_id: str, threshold: float
    ) -> NERResponse:
        _validate_adapter_id(backend, adapter_id)
        return await backend.predict(text, adapter_id, threshold)

    async def _tag_response(
        backend: InferenceBackend, adapter_id: str, q: str, threshold: float
    ) -> dict[str, object]:
        _validate_adapter_id(backend, adapter_id)
        stemmed_query = tag_pipeline.stem_query(q)

        enriched_bio = tag_pipeline.enriched_bio_tuples(stemmed_query)
        if enriched_bio is not None:
            return {
                "data": {
                    "query": q,
                    "stemmedQuery": stemmed_query,
                    "tags": get_understandings(enriched_bio),
                },
                "diagnostics": {
                    "executionTime": 0,
                    "adapter_id": adapter_id,
                    "inference_path": "enriched_lookup",
                },
            }

        ner_result = await _run_ner(backend, stemmed_query, adapter_id, threshold)
        return tag_pipeline.build_tag_payload(
            q,
            stemmed_query,
            ner_result.entities,
            {
                "executionTime": int(ner_result.latency_ms),
                "adapter_id": adapter_id,
                "worker_id": ner_result.worker_id,
                "inference_path": ner_result.inference_path,
            },
        )

    @app.post("/ner", response_model=NERResponse)
    async def ner_endpoint(req: NERRequest, request: Request):
        return await _run_ner(_backend(request), req.text, req.adapter_id, req.threshold)

    @app.get("/tag")
    async def tag(
        request: Request,
        q: str = Query(default=""),
        adapter: str = Query(..., min_length=1, description="LoRA adapter id (site folder name)"),
        threshold: float = Query(default=0.5, ge=0.0, le=1.0),
    ):
        """
        Multi-LoRA GET /tag — same response shape as the ONNX service, with per-site adapters.

        `adapter` is the folder name under GLINER_MULTI_LORA_ADAPTER_DIR (typically the site id).
        """
        return await _tag_response(_backend(request), adapter, q, threshold)

    @app.get("/v1.0/sites/{site_id}/tag")
    async def site_tag(
        request: Request,
        site_id: str,
        q: str = Query(default=""),
        threshold: float = Query(default=0.5, ge=0.0, le=1.0),
    ):
        """Compatibility alias: site id in the path is treated as `adapter`. Prefer GET /tag."""
        return await _tag_response(_backend(request), site_id, q, threshold)

    @app.get("/health")
    async def health(request: Request):
        backend = _backend(request)
        payload: dict[str, object] = {
            "status": "ok",
            "version": config.server_version,
            "backend": request.app.state.backend_name,
            "model_id": config.model_id,
            "adapter_dir": config.adapter_dir,
            "loaded_adapters": sorted(backend.loaded_adapters),
        }
        payload.update(backend.health_details())
        return payload
