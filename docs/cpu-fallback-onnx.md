# CPU ONNX fallback (experimental)

Optional escape hatch if GPU multi-LoRA is unavailable. **Not wired into production CI or `helm/gliner-ner`.**

## Architecture

| Component | Entrypoint | Role |
| --- | --- | --- |
| Gateway | `gateway.py` | Routes `GET/POST /tag` to per-store worker services |
| Worker | `app.py` | Loads one ONNX model per pod (`STORE_ID` + models on PVC) |

This is separate from GPU multi-LoRA (`Dockerfile.multi-lora`, `helm/gliner-ner`).

## Build

```bash
docker build -f Dockerfile -t gliner-onnx-cpu:local .
```

## Local worker (single store)

Models are expected at `{MODEL_BASE_DIR}/gliner/<store-folder>/model/onnx/`.

```bash
docker run --rm -p 8000:8000 \
  -e STORE_ID=ss-unbxd-aapac-prod-live-dmart-multi-store56271744729216 \
  -v /path/to/models:/mnt/models:ro \
  gliner-onnx-cpu:local
```

```bash
curl "http://localhost:8000/tag?q=mango%20ice%20cream&adapter=ss-unbxd-aapac-prod-live-dmart-multi-store56271744729216"
```

## Kubernetes (experimental)

```bash
helm template onnx-cpu helm/gliner-cpu -f helm/gliner-cpu/values.yaml
helm upgrade --install onnx-cpu helm/gliner-cpu -n search -f helm/gliner-cpu/values.yaml
```

Edit `helm/gliner-cpu/values.yaml`: image tag, `stores` list, `pvcClaimName`, and resource limits before deploy.

## Stub dev image (CI)

PR smoke tests still use the stub backend — not this ONNX image:

```bash
docker build -f Dockerfile.multi-lora-dev -t gliner-dev:local .
```

## Benchmark script

`scripts/latency.py` compares CPU worker vs GPU endpoint latency (manual use).
