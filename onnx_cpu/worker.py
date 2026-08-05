"""Per-store ONNX worker for experimental CPU fallback (see docs/cpu-fallback-onnx.md)."""

from __future__ import annotations

import logging
import os
from typing import Any

import onnxruntime as ort
import uvicorn
from fastapi import FastAPI, HTTPException, Query, Request
from gliner2_onnx import GLiNER2ONNXRuntime
from pydantic import BaseModel

logger = logging.getLogger("gliner.onnx_cpu.worker")

INTRA_OP_THREADS = int(os.getenv("ORT_INTRA_OP_NUM_THREADS", "4"))
INTER_OP_THREADS = int(os.getenv("ORT_INTER_OP_NUM_THREADS", "1"))

os.environ["ORT_INTRA_OP_NUM_THREADS"] = str(INTRA_OP_THREADS)
os.environ["ORT_INTER_OP_NUM_THREADS"] = str(INTER_OP_THREADS)

session_options = ort.SessionOptions()
session_options.intra_op_num_threads = INTRA_OP_THREADS
session_options.inter_op_num_threads = INTER_OP_THREADS
session_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

providers = [
    (
        "OpenVINOExecutionProvider",
        {"device_type": "CPU_FP32", "enable_opencl": "False"},
    ),
    (
        "CPUExecutionProvider",
        {"arena_extend_strategy": "kSameAsRequested"},
    ),
]

app = FastAPI(title="GLiNER ONNX CPU Worker")

MODEL_BASE_DIR = os.getenv("MODEL_BASE_DIR", "/mnt/models")
STORE_ID = os.getenv("STORE_ID", "")
search_dir = os.path.join(MODEL_BASE_DIR, "gliner")

try:
    all_folders = os.listdir(search_dir)
    target_folder = next((f for f in all_folders if STORE_ID.lower() in f.lower()), None)
    if target_folder:
        model_path = os.path.join(search_dir, target_folder, "model", "onnx")
    else:
        model_path = os.path.join(search_dir, STORE_ID, "model", "onnx")
except OSError:
    model_path = os.path.join(search_dir, STORE_ID, "model", "onnx")

quantized_model_file = os.path.join(model_path, "model_quantized.onnx")
if os.path.exists(quantized_model_file):
    logger.info("Quantized INT8 model found: %s", quantized_model_file)

logger.info("Starting worker for store=%s model_path=%s", STORE_ID, model_path)

runtime: GLiNER2ONNXRuntime | None = None
try:
    runtime = GLiNER2ONNXRuntime(
        model_path,
        session_options=session_options,
        providers=providers,
    )
    logger.info("ONNX model loaded")
except TypeError:
    try:
        runtime = GLiNER2ONNXRuntime(model_path)
        logger.info("ONNX model loaded with default runtime settings")
    except Exception as exc:
        logger.error("Failed to load ONNX model: %s", exc)
except Exception as exc:
    logger.error("Failed to load ONNX model: %s", exc)


@app.on_event("startup")
async def warmup_onnx_engine() -> None:
    if runtime is None:
        return
    logger.info("Warming up ONNX engine")
    try:
        runtime.extract_entities(
            "warmup query text",
            ["product_type", "modifier"],
            threshold=0.5,
        )
        logger.info("ONNX warmup complete")
    except Exception as exc:
        logger.warning("ONNX warmup failed: %s", exc)


def tags_from_entities(stemmed_query: str, entities: list[Any]) -> list[dict[str, Any]]:
    tags = []
    for ent in entities:
        tags.append(
            {
                "phrase": getattr(ent, "text", str(ent)),
                "label": getattr(ent, "label", "entity"),
                "start": getattr(ent, "start", 0),
                "end": getattr(ent, "end", 0),
                "conf": float(getattr(ent, "score", 0.0)),
            }
        )
    return tags


def build_tag_payload(
    q: str,
    stemmed_query: str,
    entities: list[Any],
    diagnostics: dict[str, Any],
) -> dict[str, Any]:
    return {
        "data": {
            "query": q,
            "stemmedQuery": stemmed_query,
            "tags": tags_from_entities(stemmed_query, entities),
        },
        "diagnostics": diagnostics,
    }


class ExtractionRequest(BaseModel):
    q: str | None = None
    text: str | None = None
    labels: list[str] | None = ["product_type", "modifier"]
    threshold: float | None = 0.5


@app.get("/health")
async def health() -> dict[str, str]:
    if runtime is None:
        raise HTTPException(status_code=503, detail=f"Model for store '{STORE_ID}' is not loaded")
    return {"status": "ok", "store_id": STORE_ID}


@app.api_route("/tag", methods=["GET", "POST"])
async def extract(
    request: Request,
    adapter: str = Query(..., description="Target store id (required)"),
    q: str | None = Query(None, description="Query string for tagging"),
):
    if runtime is None:
        raise HTTPException(
            status_code=500,
            detail=f"Model for store '{STORE_ID}' failed or is uninitialized.",
        )

    query_text = q
    labels = ["product_type", "modifier"]
    threshold = 0.5

    if request.method == "POST":
        try:
            body = await request.json()
            query_text = query_text or body.get("q") or body.get("text")
            labels = body.get("labels", labels)
            threshold = body.get("threshold", threshold)
        except Exception:
            pass

    if not query_text:
        raise HTTPException(
            status_code=400,
            detail="Missing query text. Provide 'q' in query string or payload body.",
        )

    stemmed_query = query_text.lower().strip()
    raw_entities = runtime.extract_entities(query_text, labels, threshold=threshold)

    diagnostics = {
        "store_id": STORE_ID,
        "adapter": adapter,
        "model_path": model_path,
        "threshold": threshold,
        "backend": "onnx_cpu",
    }

    return build_tag_payload(
        q=query_text,
        stemmed_query=stemmed_query,
        entities=raw_entities,
        diagnostics=diagnostics,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    uvicorn.run("worker:app", host="0.0.0.0", port=int(os.getenv("PORT", "8000")), workers=1)
