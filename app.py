import os
import uvicorn
import onnxruntime as ort
from fastapi import FastAPI, HTTPException, Query, Request
from pydantic import BaseModel
from typing import List, Optional, Any, Dict
from gliner2_onnx import GLiNER2ONNXRuntime

# -----------------------------------------------------------------------------
# 1. Threading & Execution Optimizations
# -----------------------------------------------------------------------------
# Default to 2 cores for OpenMP parallel processing unless overridden by K8s limits
INTRA_OP_THREADS = int(os.getenv("ORT_INTRA_OP_NUM_THREADS", "4"))
INTER_OP_THREADS = int(os.getenv("ORT_INTER_OP_NUM_THREADS", "1"))

os.environ["ORT_INTRA_OP_NUM_THREADS"] = str(INTRA_OP_THREADS)
os.environ["ORT_INTER_OP_NUM_THREADS"] = str(INTER_OP_THREADS)

# Build custom ONNX SessionOptions
session_options = ort.SessionOptions()
session_options.intra_op_num_threads = INTRA_OP_THREADS
session_options.inter_op_num_threads = INTER_OP_THREADS
session_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

# Configure Providers with execution strategy (OpenVINO fallback -> CPU)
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

app = FastAPI(title="GLiNER Store Worker")

MODEL_BASE_DIR = os.getenv("MODEL_BASE_DIR", "/mnt/models")
STORE_ID = os.getenv("STORE_ID", "")

# Point the scan directly to the /mnt/models/gliner directory
search_dir = os.path.join(MODEL_BASE_DIR, "gliner")

try:
    all_folders = os.listdir(search_dir)
    target_folder = next((f for f in all_folders if STORE_ID.lower() in f.lower()), None)
    
    if target_folder:
        model_path = os.path.join(search_dir, target_folder, "model", "onnx")
    else:
        model_path = os.path.join(search_dir, f"{STORE_ID}", "model", "onnx")
except Exception:
    model_path = os.path.join(search_dir, f"{STORE_ID}", "model", "onnx")

# Check for INT8 quantized model file automatically if present
quantized_model_file = os.path.join(model_path, "model_quantized.onnx")
if os.path.exists(quantized_model_file):
    print(f"⚡ Quantized INT8 model found: {quantized_model_file}")

print(f"📦 Starting Model Worker for Store: {STORE_ID}")
print(f"📥 Attempting to load ONNX model from: {model_path}")

try:
    # Initialize runtime passing session options & provider settings
    runtime = GLiNER2ONNXRuntime(
        model_path,
        session_options=session_options,
        providers=providers,
    )
    print("✅ Model loaded successfully and ready for inference!")
except TypeError:
    # Fallback in case GLiNER2ONNXRuntime wrapper does not take custom session_options
    try:
        runtime = GLiNER2ONNXRuntime(model_path)
        print("✅ Model loaded successfully with default wrapper settings!")
    except Exception as e:
        print(f"❌ Critical: Failed to load ONNX model. Error: {e}")
        runtime = None
except Exception as e:
    print(f"❌ Critical: Failed to load ONNX model. Error: {e}")
    runtime = None


# -----------------------------------------------------------------------------
# 4. Pre-compilation & Warm-up Startup Event
# -----------------------------------------------------------------------------
@app.on_event("startup")
async def warmup_onnx_engine():
    if runtime:
        print("🔥 Warming up ONNX engine & initializing graph layout...")
        try:
            runtime.extract_entities(
                "warmup query text",
                ["product_type", "modifier"],
                threshold=0.5,
            )
            print("✅ ONNX Engine successfully warmed up!")
        except Exception as e:
            print(f"⚠️ Warmup query failed: {e}")


# Helper functions to construct the target payload schema
def tags_from_entities(stemmed_query: str, entities: List[Any]) -> List[Dict[str, Any]]:
    tags = []
    for ent in entities:
        tags.append({
            "phrase": getattr(ent, "text", str(ent)),
            "label": getattr(ent, "label", "entity"),
            "start": getattr(ent, "start", 0),
            "end": getattr(ent, "end", 0),
            "conf": float(getattr(ent, "score", 0.0)),
        })
    return tags


def build_tag_payload(
    q: str,
    stemmed_query: str,
    entities: List[Any],
    diagnostics: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "data": {
            "query": q,
            "stemmedQuery": stemmed_query,
            "tags": tags_from_entities(stemmed_query, entities),
        },
        "diagnostics": diagnostics,
    }


class ExtractionRequest(BaseModel):
    q: Optional[str] = None
    text: Optional[str] = None
    labels: Optional[List[str]] = ["product_type", "modifier"]
    threshold: Optional[float] = 0.5


@app.api_route("/tag", methods=["GET", "POST"])
async def extract(
    request: Request,
    adapter: str = Query(..., description="Target Store ID (Mandatory)"),
    q: Optional[str] = Query(None, description="Query string for tagging")
):
    if not runtime:
        raise HTTPException(
            status_code=500, 
            detail=f"Model for store '{STORE_ID}' failed or is uninitialized."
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
            detail="Missing query text. Provide 'q' in query string or payload body."
        )

    stemmed_query = query_text.lower().strip()
    raw_entities = runtime.extract_entities(query_text, labels, threshold=threshold)

    diagnostics = {
        "store_id": STORE_ID,
        "adapter": adapter,
        "model_path": model_path,
        "threshold": threshold,
    }

    return build_tag_payload(
        q=query_text,
        stemmed_query=stemmed_query,
        entities=raw_entities,
        diagnostics=diagnostics,
    )


if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, workers=1)