# Multi-LoRA FastAPI Service

This repo has **two separate deployments**:

| Image | Entrypoint | Use case |
| --- | --- | --- |
| `Dockerfile` / `Dockerfile_gpu` | `server.py` | Single ONNX model, `GET /tag` |
| `Dockerfile.multi-lora` | `gliner_multi_lora_server.py` | GPU multi-LoRA with batching/queuing |

`server.py` is still used for the ONNX path (CPU/GPU ONNX images and `helm/gliner-ner`).
The multi-LoRA service is a separate image/chart and does not replace `server.py` unless you
migrate traffic to `helm/gliner-multi-lora`.

## Two images

| Dockerfile | Backend | Use |
| --- | --- | --- |
| `Dockerfile.multi-lora-dev` | `stub_multi_lora_server.py` (CPU stub) | Fast local/CI smoke — HTTP, adapters, enriched lookup |
| `Dockerfile.multi-lora` | `gliner_multi_lora_server.py` (GPU) | Production GPU inference with batching |

Shared HTTP/tag logic lives in `ner/multi_lora/` (`app.py`, `routes.py`, `tag_pipeline.py`). Each image uses a thin entrypoint — no `BACKEND=stub|gpu` switch.

### Stub dev image (local / CI)

```bash
docker build -f Dockerfile.multi-lora-dev -t gliner-multi-lora-dev:local .
docker run --rm -p 8000:8000 gliner-multi-lora-dev:local
BASE_URL=http://localhost:8000 bash scripts/smoke_multi_lora.sh
```

### GPU production image

Build the dedicated GPU image:

```bash
docker build -f Dockerfile.multi-lora -t gliner-multi-lora:local .
```

Run it on port `8000`:

```bash
docker run --gpus all --rm -p 8000:8000 \
  -e GLINER_MULTI_LORA_NUM_WORKERS=6 \
  -e GLINER_MULTI_LORA_ADAPTER_DIR=/app/synthetic_adapters \
  gliner-multi-lora:local
```

## Endpoints

- `GET /tag` — production tagging API (same shape as ONNX `server.py`, plus `adapter` + `threshold`)
- `GET /v1.0/sites/{site_id}/tag` — compatibility alias (`site_id` → `adapter`)
- `POST /ner` — raw multi-LoRA JSON API (internal/debug)
- `GET /health`

### `GET /tag` (production)

| Query param | Meaning |
| --- | --- |
| `q` | Query text |
| `adapter` | LoRA adapter id (folder name under `GLINER_MULTI_LORA_ADAPTER_DIR`, usually the site id) |
| `threshold` | Confidence threshold (default `0.5`) |

```bash
curl "http://localhost:8000/tag?q=mango%20ice%20cream&adapter=adapter_01&threshold=0.5"
```

Production example:

```bash
curl "http://localhost/tag?q=something&adapter=ss-unbxd-aapac-prod-live-dmart-multi-store56271744729216&threshold=0.5"
```

This matches the ONNX `GET /tag?q=…` pattern and only adds `adapter` (required) and optional `threshold`.

Response shape matches the ONNX `/tag` service:

```json
{
  "data": {
    "query": "mango ice cream",
    "stemmedQuery": "mango ice cream",
    "tags": [{"phrase": "mango", "label": "PRODUCT", "conf": 0.91}]
  },
  "diagnostics": {
    "executionTime": 42,
    "adapter_id": "adapter_01",
    "worker_id": 0,
    "inference_path": "sgmv"
  }
}
```

### Raw `/ner` API

`POST /ner` request body:

```json
{
  "text": "mango ice cream",
  "adapter_id": "adapter_01",
  "threshold": 0.5
}
```

## Smoke Tests

Single request:

```bash
curl -X POST "http://localhost:8000/ner" \
  -H "Content-Type: application/json" \
  -d '{
        "text": "mango ice cream",
        "adapter_id": "adapter_01",
        "threshold": 0.5
      }'
```

Adapter fanout (`adapter_00..adapter_14`):

```bash
for i in {00..14}; do \
  curl -s -X POST "http://localhost:8000/ner" \
    -H "Content-Type: application/json" \
    -d "{\"text\": \"mango ice cream\", \"adapter_id\": \"adapter_$i\", \"threshold\": 0.5}" & \
done | jq .
```

Scripted smoke run:

```bash
BASE_URL=http://localhost:8000 bash scripts/smoke_multi_lora.sh
```

## Runtime Configuration

Main environment variables:

- `GLINER_MULTI_LORA_MODEL_ID` (default `fastino/gliner2-multi-v1`)
- `GLINER_MULTI_LORA_ADAPTER_DIR` (default `./synthetic_adapters`)
- `GLINER_MULTI_LORA_NUM_WORKERS` (default `6`)
- `GLINER_MULTI_LORA_MAX_POOL` (default `40`)
- `GLINER_MULTI_LORA_REQUEST_TIMEOUT_S` (default `0.39`)
- `GLINER_MULTI_LORA_QUEUE_DEPTH_LIMIT` (default `500`)
- `GLINER_MULTI_LORA_BATCH_WAIT_MS` (default `15`)
- `GLINER_MULTI_LORA_BASE_LABELS` (default `product,modifier`)
- `PYTORCH_CUDA_ALLOC_CONF` (default `expandable_segments:True`)
- `HF_HOME` (default `/var/cache/huggingface`)
- `HF_TOKEN` (optional; can be injected from a Kubernetes secret)
- `PORT` (default `8000`)

## Notes

- The ONNX `GET /tag` service (`server.py`) remains for the `gliner` / `gliner-ner` deployment.
- **Local dev:** adapters ship in `synthetic_adapters/` (baked into the image for smoke tests).
- **Production:** mount a PVC (or synced volume) at `GLINER_MULTI_LORA_ADAPTER_DIR` with one folder
  per site/adapter, e.g. `.../ss-unbxd-aapac-prod-live-dmart-multi-store56271744729216/final/`.
  Enable `adapter.persistence` in `helm/gliner-multi-lora` when the PVC is ready.
- `inference_path` in responses is dynamic per worker (`sgmv` when Triton SGMV path is active, `swap` when worker falls back to adapter swap mode).

## Separate Deployment Artifacts

- Dedicated Helm chart: `helm/gliner-multi-lora`
- Dedicated CI workflow: `.github/workflows/ci-multi-lora.yml`

Helm quick start:

```bash
helm upgrade --install gliner-multi-lora ./helm/gliner-multi-lora \
  -n ner --create-namespace
```
