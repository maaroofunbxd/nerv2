# CPU ONNX fallback (experimental)

Optional escape hatch if GPU multi-LoRA is unavailable. **Not wired into production CI or `helm/gliner-ner`.**

All ONNX CPU code lives under `onnx_cpu/` to keep the repo root focused on multi-LoRA GPU.

## Architecture

| Component | File | Role |
| --- | --- | --- |
| Gateway | `onnx_cpu/gateway.py` | Routes `GET/POST /tag` to per-store worker services |
| Worker | `onnx_cpu/worker.py` | Loads one ONNX model per pod (`STORE_ID` + models on PVC) |

This is separate from GPU multi-LoRA (`Dockerfile.multi-lora`, `helm/gliner-ner`).

## Build

```bash
docker build -f onnx_cpu/Dockerfile -t gliner-onnx-cpu:local .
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

## Local gateway

```bash
docker run --rm -p 8000:8000 gliner-onnx-cpu:local python gateway.py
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

## Benchmark scripts

| Script | Purpose |
| --- | --- |
| `onnx_cpu/benchmark_http_latency.py` | HTTP `/tag` latency: local ONNX worker vs GPU endpoint |
| `scripts/benchmark_cpu_lora_vs_onnx.py` | Direct model inference: PyTorch+LoRA vs ONNX on CPU |
| `scripts/benchmark_model_core.py` | PyTorch core loop (GPU or CPU, optional adapter) |
| `scripts/s3_to_pvc.py` | Pull LoRA adapter weights from S3 into PVC path |
| `scripts/pvc-checker-pod.yaml` | Debug pod to inspect PVC mount |
