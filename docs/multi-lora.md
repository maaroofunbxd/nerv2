# Multi-LoRA FastAPI Service

This repo now has two separate runtimes:

- Existing ONNX Flask service (`GET /tag`) from `server.py`
- New GPU Multi-LoRA FastAPI service (`POST /ner`) from `gliner_multi_lora_server.py`

## Build and Run (Docker)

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

- `POST /ner`
- `GET /health`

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

- This setup is additive on `feature/multi-lora-server`; it does not modify ONNX `/tag` behavior.
- Adapters are loaded from `synthetic_adapters/adapter_00..adapter_14`.
- `inference_path` in responses is dynamic per worker (`sgmv` when Triton SGMV path is active, `swap` when worker falls back to adapter swap mode).

## Separate Deployment Artifacts

- Dedicated Helm chart: `helm/gliner-multi-lora`
- Dedicated CI workflow: `.github/workflows/ci-multi-lora.yml`

Helm quick start:

```bash
helm upgrade --install gliner-multi-lora ./helm/gliner-multi-lora \
  -n ner --create-namespace
```
