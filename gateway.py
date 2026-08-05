"""Gateway for experimental CPU ONNX fallback — routes /tag to per-store workers."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import StreamingResponse


@asynccontextmanager
async def lifespan(app: FastAPI):
    limits = httpx.Limits(
        max_keepalive_connections=2000,
        max_connections=5000,
        keepalive_expiry=30.0,
    )
    app.state.client = httpx.AsyncClient(
        limits=limits,
        timeout=httpx.Timeout(10.0, connect=2.0),
    )
    yield
    await app.state.client.aclose()


app = FastAPI(title="GLiNER ONNX CPU Gateway", lifespan=lifespan)

WORKER_NAMESPACE = os.getenv("GLINER_CPU_WORKER_NAMESPACE", "search")
WORKER_PORT = int(os.getenv("GLINER_CPU_WORKER_PORT", "8000"))


@app.get("/healthz")
async def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.api_route("/tag", methods=["GET", "POST"])
async def gateway_router(
    request: Request,
    adapter: str = Query(..., description="Target store id (required)"),
):
    safe_service_name = f"gliner-svc-{adapter.lower()}"[:63].rstrip("-")
    query_string = str(request.url.query)
    target_url = (
        f"http://{safe_service_name}.{WORKER_NAMESPACE}.svc.cluster.local:"
        f"{WORKER_PORT}/tag?{query_string}"
    )

    client: httpx.AsyncClient = request.app.state.client
    try:
        headers = {
            k: v for k, v in request.headers.items()
            if k.lower() not in ("host", "content-length")
        }
        req_content = request.stream() if request.method in ("POST", "PUT") else None

        response = await client.request(
            method=request.method,
            url=target_url,
            content=req_content,
            headers=headers,
        )

        return StreamingResponse(
            response.aiter_bytes(chunk_size=65536),
            status_code=response.status_code,
            media_type=response.headers.get("content-type", "application/json"),
        )
    except httpx.ConnectError:
        raise HTTPException(
            status_code=502,
            detail=f"Store worker '{safe_service_name}' is unreachable.",
        )
    except httpx.TimeoutException:
        raise HTTPException(
            status_code=504,
            detail="Store worker request timed out.",
        )


if __name__ == "__main__":
    workers = int(os.getenv("WEB_CONCURRENCY", "4"))
    uvicorn.run(
        "gateway:app",
        host="0.0.0.0",
        port=int(os.getenv("PORT", "8000")),
        workers=workers,
    )
