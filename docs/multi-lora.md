# Multi-LoRA FastAPI Service

Production deploys the multi-LoRA GPU image via `helm/gliner-ner`:

| Image | Entrypoint | Use case |
| --- | --- | --- |
| `Dockerfile.multi-lora-dev` | `stub_multi_lora_server.py` | CPU dev/CI smoke |
| `Dockerfile.multi-lora` | `gliner_multi_lora_server.py` | GPU multi-LoRA with batching/queuing |

## Docker images

The commands below are also [just](https://github.com/casey/just) recipes (`just --list` lists them;
`brew install just`, or `uvx --from rust-just just`): `just build`, `just build-dev`, `just run`,
`just run-dev`, `just smoke`. `just test` runs the checks CI runs without Docker.

| Dockerfile | Entrypoint | Use |
| --- | --- | --- |
| `Dockerfile.multi-lora-dev` | `stub_multi_lora_server.py` | CPU CI/local smoke — no PyTorch or GPU |
| `Dockerfile.multi-lora` | `gliner_multi_lora_server.py` | Production GPU multi-LoRA inference |

Legacy ONNX images (`Dockerfile`, `Dockerfile_gpu` + `server.py`) are removed; this repo deploys multi-LoRA only.

Shared HTTP/tag logic lives in `ner/multi_lora/` (`app.py`, `routes.py`, `tag_pipeline.py`). Each image uses a thin entrypoint — no `BACKEND=stub|gpu` switch.

### Stub dev image (local / CI)

```bash
docker build -f Dockerfile.multi-lora-dev -t gliner-dev:local .
docker run --rm -p 8000:8000 gliner-dev:local
BASE_URL=http://localhost:8000 bash scripts/smoke_multi_lora.sh
```

### GPU production image

Build the dedicated GPU image:

```bash
docker build -f Dockerfile.multi-lora -t gliner:local .
```

Run it on port `8000`:

```bash
docker run --gpus all --rm -p 8000:8000 \
  -e GLINER_MULTI_LORA_NUM_WORKERS=6 \
  -e GLINER_MULTI_LORA_ADAPTER_DIR=/app/synthetic_adapters \
  gliner:local
```


## v4.25 runtime (default GPU production)

Production GPU image uses `gliner_multi_lora_server_v2.py` (continuous batching + optional CUDA graphs) via `gliner_multi_lora_server.py` when `GLINER_MULTI_LORA_RUNTIME=v2` (default).

| Env | Default | Notes |
|-----|---------|-------|
| `GLINER_MULTI_LORA_RUNTIME` | `v2` | Set `v1` for legacy multiprocessing worker pool |
| `USE_CUDA_GRAPHS` | `1` | Set `0` to disable CUDA graph capture |
| `PREP_THREADS` | `2` | CPU prep thread pool |
| `POST_THREADS` | `2` | CPU postprocess thread pool |
| `GLINER_MULTI_LORA_NUM_WORKERS` | accepted | **Ignored by v2** (single-process pipeline) |
| `GLINER_MULTI_LORA_BATCH_WAIT_MS` | accepted | **Ignored by v2** (late batch formation) |

Legacy fallbacks (`MODEL_ID`, `ADAPTER_DIR`, `MAX_POOL`, etc.) are also accepted by v2.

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
curl "http://localhost:8000/tag?q=mango%20ice%20cream&adapter=ss-unbxd-aapac-prod-live-dmart-multi-store56271744729216&threshold=0.5"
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
    "tags": [{"phrase": "mango", "label": "PRODUCT_TYPE", "conf": 0.91}]
  },
  "diagnostics": {
    "executionTime": 42,
    "adapter_id": "ss-unbxd-aapac-prod-live-dmart-multi-store56271744729216",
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
  "adapter_id": "ss-unbxd-aapac-prod-live-dmart-multi-store56271744729216",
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
        "adapter_id": "ss-unbxd-aapac-prod-live-dmart-multi-store56271744729216",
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
- `GLINER_MULTI_LORA_BASE_LABELS` (default `product_type,modifier`)
- `PYTORCH_CUDA_ALLOC_CONF` (default `expandable_segments:True`)
- `HF_HOME` (default `/var/cache/huggingface`)
- `HF_TOKEN` (optional; can be injected from a Kubernetes secret)
- `PORT` (default `8000`)

## Notes

- **Local dev:** adapters ship in `synthetic_adapters/` (baked into the image for smoke tests).
- **Production:** mount a PVC (or synced volume) at `GLINER_MULTI_LORA_ADAPTER_DIR` with one folder
  per site/adapter, e.g. `.../ss-unbxd-aapac-prod-live-dmart-multi-store56271744729216/final/`.
  Enable `adapter.persistence` in `helm/gliner-ner` when the PVC is ready.
- `inference_path` in responses is dynamic per worker (`sgmv` when Triton SGMV path is active, `swap` when worker falls back to adapter swap mode).

## Deployment

- Helm chart: `helm/gliner-ner`
- CI workflow: `.github/workflows/ci.yml`

Helm quick start:

```bash
helm upgrade --install gliner-ner ./helm/gliner-ner \
  -n ner --create-namespace
```

## Benchmarking (GPU pool)

The benchmark client is **HTTP-only** — no GPU or PyTorch needed on the machine running the script.

### Where to run from

| From | Works? | Notes |
| --- | --- | --- |
| **Sleep/debug pod** in the same cluster | Recommended | Point at the Service DNS, e.g. `http://gliner-ner.ner.svc.cluster.local` — isolated load, no contention on the GPU pod |
| **Inside the gliner pod** (`kubectl exec`) | Yes | `http://127.0.0.1:8000` — simple smoke, but client CPU/network shares the pod |
| **Local laptop** via `kubectl port-forward` | Yes | Good for dev: `kubectl port-forward svc/gliner-ner 8000:80` |

Use a sleep pod for sustained load tests; use `kubectl exec` only for quick checks.

### Script

```bash
# Multi-adapter fanout (batching + routing)
python scripts/benchmark_gpu_pool.py \
  --base-url http://gliner-ner.ner.svc.cluster.local \
  --adapter-range 0-14 \
  --requests 500 \
  --concurrency 32 \
  --json-out /tmp/bench.json

# GET /tag path
python scripts/benchmark_gpu_pool.py \
  --endpoint tag \
  --adapter ss-unbxd-aapac-prod-live-dmart-multi-store56271744729216 \
  --requests 200

# Optional: sample GPU on the **client** host (co-locate client on GPU node for util)
python scripts/benchmark_gpu_pool.py \
  --base-url http://127.0.0.1:8000 \
  --monitor-resources \
  --requests 100
```

The report includes wall-clock and server-reported `latency_ms`, breakdowns by `adapter_id` / `inference_path` / `worker_id`, and `/health` snapshots (VRAM, queue depth, `inference_paths`) before and after the run.

For lighter HTTP load without adapter fanout details, `scripts/benchmark_tag.py` still works if you add `?adapter=` (or use `benchmark_gpu_pool.py --endpoint tag`).
