import os
import uvicorn
import httpx
from fastapi import FastAPI, Request, HTTPException, Query
from fastapi.responses import StreamingResponse
from contextlib import asynccontextmanager

@asynccontextmanager
async def lifespan(app: FastAPI):
    # High-throughput connection pool tuned for high RPS
    limits = httpx.Limits(
        max_keepalive_connections=2000, 
        max_connections=5000,
        keepalive_expiry=30.0
    )
    app.state.client = httpx.AsyncClient(
        limits=limits, 
        timeout=httpx.Timeout(10.0, connect=2.0)
    )
    yield
    await app.state.client.aclose()

app = FastAPI(title="GLiNER Gateway", lifespan=lifespan)

@app.get("/healthz")
async def health_check():
    return {"status": "ok"}

@app.api_route("/tag", methods=["GET", "POST"])
async def gateway_router(
    request: Request,
    adapter: str = Query(..., description="Target Store ID (Mandatory)") # Enforces requirement
):
    # 1. Derive K8s Service Name from adapter
    safe_service_name = f"gliner-svc-{adapter.lower()}"[:63].rstrip("-")
    
    # 2. Preserve full query string (?q=sona&adapter=...)
    query_string = str(request.url.query)
    target_url = f"http://{safe_service_name}.search.svc.cluster.local:8000/tag?{query_string}"

    client: httpx.AsyncClient = request.app.state.client
    try:
        # Strip hop-by-hop headers
        headers = {
            k: v for k, v in request.headers.items() 
            if k.lower() not in ("host", "content-length")
        }

        # Stream request payload directly if method is POST
        req_content = request.stream() if request.method in ("POST", "PUT") else None

        response = await client.request(
            method=request.method,
            url=target_url,
            content=req_content,
            headers=headers
        )
        
        return StreamingResponse(
            response.aiter_bytes(chunk_size=65536),
            status_code=response.status_code,
            media_type=response.headers.get("content-type", "application/json")
        )
    except httpx.ConnectError:
        raise HTTPException(
            status_code=502, 
            detail=f"Store worker '{safe_service_name}' is unreachable."
        )
    except httpx.TimeoutException:
        raise HTTPException(
            status_code=504, 
            detail="Store worker request timed out."
        )

if __name__ == "__main__":
    workers = int(os.getenv("WEB_CONCURRENCY", "4"))
    uvicorn.run("gateway:app", host="0.0.0.0", port=8000, workers=workers)