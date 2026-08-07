"""GET /tag routes for the v4.25 continuous-batching runtime (monolithic v2 server)."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from typing import Any

from fastapi import FastAPI, HTTPException, Query

from ner import tag_pipeline
from ner.utils.understandings import get_understandings


def register_v2_tag_routes(
    app: FastAPI,
    *,
    predict: Callable[[str, str, float], Awaitable[Mapping[str, Any]]],  # (text, adapter_id, threshold)
    available_adapters: Callable[[], set[str]],
) -> None:
    def _validate_adapter(adapter_id: str) -> None:
        loaded = available_adapters()
        if adapter_id != "base" and adapter_id not in loaded:
            raise HTTPException(
                status_code=400,
                detail={
                    "error": "unknown_adapter_id",
                    "adapter_id": adapter_id,
                    "available_adapters": sorted(loaded),
                },
            )

    async def _tag_response(adapter_id: str, q: str, threshold: float) -> dict[str, object]:
        _validate_adapter(adapter_id)
        stemmed_query = tag_pipeline.stem_query(q)

        enriched_bio = tag_pipeline.enriched_bio_tuples(stemmed_query, adapter_id)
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

        ner_result = await predict(stemmed_query, adapter_id, threshold)
        return tag_pipeline.build_tag_payload(
            q,
            stemmed_query,
            ner_result["entities"],
            {
                "executionTime": int(ner_result["latency_ms"]),
                "adapter_id": adapter_id,
                "worker_id": ner_result["worker_id"],
                "inference_path": ner_result["inference_path"],
            },
            adapter_id,
        )

    @app.get("/tag")
    async def tag(
        q: str = Query(default=""),
        adapter: str = Query(..., min_length=1, description="LoRA adapter id (site folder name)"),
        threshold: float = Query(default=0.5, ge=0.0, le=1.0),
    ):
        return await _tag_response(adapter, q, threshold)

    @app.get("/v1.0/sites/{site_id}/tag")
    async def site_tag(
        site_id: str,
        q: str = Query(default=""),
        threshold: float = Query(default=0.5, ge=0.0, le=1.0),
    ):
        return await _tag_response(site_id, q, threshold)
