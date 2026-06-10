# Plan: Multi-LoRA Option B — Shared Router, Two Entrypoints

## Goal

Split the monolithic `gliner_multi_lora_server.py` (~1000 lines) into:

- **Shared HTTP/tag logic** (one router, one response pipeline)
- **Two thin entrypoints**: CPU stub (dev/CI) and GPU (production)
- **No `BACKEND=stub|gpu` branching** inside the GPU server

`server.py` (ONNX) stays separate until full migration to multi-LoRA.

---

## Current state (as of this plan)

| Item | Status |
|------|--------|
| `ner/tag_pipeline.py` | Done — stemming, enriched lookup, understandings |
| `ner/enriched_product_type.py` | Done — shared with ONNX `gliner_model.py` |
| `ner/multi_lora/config.py` | Done — env → `MultiLoraConfig` |
| `ner/multi_lora/schemas.py` | Done — `NERRequest`, `NERResponse`, etc. |
| `ner/multi_lora/inference.py` | Done — `InferenceBackend` protocol |
| `ner/multi_lora/stub_backend.py` | Done — CPU fake inference |
| `ner/multi_lora/gpu_pool.py` | Done — `GPUWorker` only |
| `ner/multi_lora/routes.py` | Done — shared HTTP routes |
| `ner/multi_lora/gpu_backend.py` | Done — dispatcher + `GPUBackend` |
| `ner/multi_lora/app.py` | Done — `create_multi_lora_app` factory |
| `stub_multi_lora_server.py` | Done — CPU stub entrypoint |
| `gliner_multi_lora_server.py` | Done — slim GPU entrypoint (~30 lines) |
| `Dockerfile.multi-lora-dev` | Done — `stub_multi_lora_server.py` |
| CI `smoke-stub-multi-lora` | Works against monolith stub mode |

**Risk today:** `gpu_pool.py` and `gliner_multi_lora_server.py` both contain GPU worker logic; only the monolith is wired for production.

---

## Target layout

```
ner/
  tag_pipeline.py              # shared /tag response (existing)
  enriched_product_type.py     # shared lookup (existing)
  multi_lora/
    config.py                  # existing
    schemas.py                 # existing
    inference.py               # InferenceBackend protocol (existing)
    adapters.py                # discover_adapter_names (existing)
    stub_backend.py            # existing
    gpu_pool.py                # GPUWorker only (existing, finish cleanup)
    gpu_backend.py             # NEW: dispatcher, batching, GPUBackend
    routes.py                  # NEW: GET /tag, POST /ner, GET /health
    app.py                     # NEW: create_app(config, backend_factory, backend_name)

stub_multi_lora_server.py        # NEW: ~40 lines, StubBackend + create_app
gliner_multi_lora_server.py      # SLIM: ~40 lines, GPUBackend + create_app

Dockerfile.multi-lora-dev        # CMD stub_multi_lora_server.py
Dockerfile.multi-lora            # CMD gliner_multi_lora_server.py (unchanged image stack)
```

---

## Phase 1 — Finish GPU extraction (no behaviour change)

**Effort:** ~2–3 hours | **Risk:** medium (GPU path is complex)

1. **`gpu_backend.py`**
   - Move from monolith: `DispatcherState`, `PendingRequest`, `_gather_worker`, `_dispatch_worker`, `_result_receiver_worker`
   - Implement `GPUBackend(InferenceBackend)`:
     - `start()` — spawn workers, start asyncio tasks (today’s GPU `lifespan` body)
     - `stop()` — shutdown workers and tasks
     - `async predict(text, adapter_id, threshold) -> NERResponse`
     - `health_details() -> dict` — VRAM, queue depth, inference paths
   - Use `MultiLoraConfig` instead of module-level globals
   - `GPUWorker(..., config, ...)` from `gpu_pool.py`

2. **Verify `gpu_pool.py`**
   - No references to `BACKEND`, `stub`, or FastAPI
   - All `ADAPTER_DIR` / `MODEL_ID` / `DEVICE` / `BASE_LABELS` use `self.config` locals in `run()`

3. **Keep monolith working** until Phase 3 — import `GPUBackend` from new module but don’t delete old code yet (or feature-flag).

**Acceptance:** GPU Docker image still starts and serves `/tag` (manual or staging test).

---

## Phase 2 — Shared router + app factory

**Effort:** ~1–2 hours | **Risk:** low

1. **`routes.py`**
   - `register_routes(app, config)` — routes read `request.app.state.backend: InferenceBackend`
   - Move from monolith:
     - `GET /tag?q=&adapter=&threshold=`
     - `GET /v1.0/sites/{site_id}/tag` (compat alias)
     - `POST /ner`
     - `GET /health`
   - Tag path uses `tag_pipeline` + enriched fast-path (already in monolith `_tag_response`)

2. **`app.py`**
   ```python
   def create_multi_lora_app(
       config: MultiLoraConfig,
       backend: InferenceBackend,
       *,
       backend_name: str,
       title: str,
   ) -> FastAPI:
   ```
   - `lifespan`: `ensure_nltk()` → `backend.start()` → `app.state.backend = backend` → yield → `backend.stop()`
   - Register routes

3. **Align `StubBackend`** with protocol:
   - Rename `health_extras()` → `health_details()` (or alias both)
   - Add `stop()` no-op if missing

**Acceptance:** Unit-level: `py_compile` all new modules; routes importable without torch.

---

## Phase 3 — Two entrypoints, delete monolith branching

**Effort:** ~1 hour | **Risk:** low

1. **`stub_multi_lora_server.py`**
   ```python
   config = MultiLoraConfig.from_env()
   backend = StubBackend(config.adapter_dir, config.base_labels)
   app = create_multi_lora_app(config, backend, backend_name="stub", title="...")
   ```

2. **Slim `gliner_multi_lora_server.py`**
   ```python
   config = MultiLoraConfig.from_env()
   backend = GPUBackend(config)
   app = create_multi_lora_app(config, backend, backend_name="gpu", title="...")
   ```

3. **Remove from codebase**
   - `GLINER_MULTI_LORA_BACKEND` env var and all `BACKEND == "stub"` branches
   - `dispatcher.backend_mode`
   - Duplicate `GPUWorker` / dispatcher code in monolith (~900 lines deleted)

**Acceptance:**  
- `docker build -f Dockerfile.multi-lora-dev` + `smoke_multi_lora.sh` passes  
- GPU image builds (CI); GPU inference verified on GPU host when available

---

## Phase 4 — Docker, CI, docs

**Effort:** ~30 min | **Risk:** low

| File | Change |
|------|--------|
| `Dockerfile.multi-lora-dev` | `COPY stub_multi_lora_server.py`, `CMD python stub_multi_lora_server.py`, drop `GLINER_MULTI_LORA_BACKEND` |
| `Dockerfile.multi-lora` | Optionally `COPY` only GPU entrypoint (same CMD) |
| `.github/workflows/ci-multi-lora.yml` | `py_compile` new entrypoints; smoke unchanged |
| `docs/multi-lora.md` | Document two entrypoints, remove `BACKEND=stub` |
| `helm/gliner-ner/NOTES.txt` | Multi-LoRA quick-start curls |

---

## What stays out of scope (for now)

- Merging `server.py` (ONNX) into multi-LoRA — still a separate deployment
- Real CPU PyTorch inference — stub only fakes entities
- GPU smoke in GitHub Actions — needs GPU runner or self-hosted
- Moving `synthetic_adapters` out of image into PVC — Helm scaffold exists

---

## Recommendation: two images, not one

| Image | Entrypoint | When |
|-------|------------|------|
| `Dockerfile.multi-lora-dev` | `stub_multi_lora_server.py` | Every PR — fast smoke |
| `Dockerfile.multi-lora` | `gliner_multi_lora_server.py` | Production — real LoRA + batching |

Do **not** drop the GPU-only image. The dev image is additive.

---

## Suggested PR order

1. **PR 1:** Phase 1 + 2 (new modules, monolith still default) — reviewable, no deploy change  
2. **PR 2:** Phase 3 + 4 (switch entrypoints, delete dead code) — wire CI to stub server  

Or single PR if you prefer one review — ~6–8 files touched, ~1000 lines moved, net smaller codebase.

---

## Rollback

- Revert to monolithic `gliner_multi_lora_server.py` with `BACKEND=stub|gpu` (current `main`/branch behaviour)
- Dev Dockerfile keeps working with `BACKEND=stub` on monolith until Phase 3 lands
