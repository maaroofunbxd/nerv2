import os
import uvicorn
import httpx
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import StreamingResponse
from contextlib import asynccontextmanager

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Set up a high-performance HTTP connection pool
    limits = httpx.Limits(max_keepalive_connections=100, max_connections=500)
    app.state.client = httpx.AsyncClient(limits=limits, timeout=10.0)
    yield
    await app.state.client.aclose()

app = FastAPI(lifespan=lifespan)

@app.post("/v1/extract")
async def gateway_router(request: Request):
    try:
        body_json = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON payload")

    store_id = body_json.get("store_id")
    if not store_id:
        raise HTTPException(status_code=400, detail="Missing required 'store_id' field")

    # 1. Compute the exact same lowercased, truncated name Helm generated
    raw_service_name = f"gliner-service-{store_id}"
    safe_service_name = raw_service_name.lower()[:63].rstrip("-")

    # 2. Target the clean service name inside the search namespace
    target_url = f"http://{safe_service_name}.search.svc.cluster.local:8000/v1/extract"

    client: httpx.AsyncClient = request.app.state.client
    try:
        # Strip host AND content-length headers so HTTPX can compute them properly
        headers = [
            (k, v) for k, v in request.headers.raw 
            if k.lower() != b'host' and k.lower() != b'content-length'
        ]
        
        # Proxy request over the high-speed internal cluster network
        response = await client.post(target_url, json=body_json, headers=headers)
        
        return StreamingResponse(
            response.aiter_bytes(),
            status_code=response.status_code,
            media_type=response.headers.get("content-type")
        )
    except httpx.ConnectError:
        raise HTTPException(
            status_code=404, 
            detail=f"Store model '{store_id}' is either not deployed or still starting up."
        )
    except httpx.TimeoutException:
        raise HTTPException(
            status_code=504, 
            detail="The underlying store model pod timed out processing your request."
        )

if __name__ == "__main__":
    uvicorn.run("gateway:app", host="0.0.0.0", port=8000, workers=2)