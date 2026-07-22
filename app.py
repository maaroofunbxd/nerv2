import os
import uvicorn
from fastapi import FastAPI, HTTPException, Query, Request
from pydantic import BaseModel
from typing import List, Optional, Any, Dict
from gliner2_onnx import GLiNER2ONNXRuntime

# 1. Thread optimizations for single-core physical EPYC nodes
os.environ["ORT_INTRA_OP_NUM_THREADS"] = "1"
os.environ["ORT_INTER_OP_NUM_THREADS"] = "1"

app = FastAPI(title="GLiNER Store Worker")

MODEL_BASE_DIR = os.getenv("MODEL_BASE_DIR", "/mnt/models")
STORE_ID = os.getenv("STORE_ID", "")

# Point the scan directly to the /mnt/models/gliner directory
search_dir = os.path.join(MODEL_BASE_DIR, "gliner")

try:
    all_folders = os.listdir(search_dir)
    # Convert both strings to lowercase (.lower()) to ignore case issues
    target_folder = next((f for f in all_folders if STORE_ID.lower() in f.lower()), None)
    
    if target_folder:
        model_path = os.path.join(search_dir, target_folder, "model", "onnx")
    else:
        model_path = os.path.join(search_dir, f"{STORE_ID}", "model", "onnx")
except Exception:
    model_path = os.path.join(search_dir, f"{STORE_ID}", "model", "onnx")

print(f"📦 Starting Model Worker for Store: {STORE_ID}")
print(f"📥 Attempting to load ONNX model from: {model_path}")

try:
    runtime = GLiNER2ONNXRuntime(model_path)
    print("✅ Model loaded successfully and ready for inference!")
except Exception as e:
    print(f"❌ Critical: Failed to load ONNX model. Error: {e}")
    runtime = None


# Helper functions to construct the target payload schema
def tags_from_entities(stemmed_query: str, entities: List[Any]) -> List[Dict[str, Any]]:
    tags = []
    for ent in entities:
        tags.append({
            "text": getattr(ent, "text", str(ent)),
            "label": getattr(ent, "label", "entity"),
            "start": getattr(ent, "start", 0),
            "end": getattr(ent, "end", 0),
            "score": float(getattr(ent, "score", 0.0)),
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


# Fallback Pydantic model if JSON body POST requests are used
class ExtractionRequest(BaseModel):
    q: Optional[str] = None
    text: Optional[str] = None
    labels: Optional[List[str]] = ["brand", "category", "product", "color"]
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

    # 1. Resolve query text from GET params or POST JSON body
    query_text = q
    labels = ["brand", "category", "product", "color"]
    threshold = 0.5

    if request.method == "POST":
        try:
            body = await request.json()
            query_text = query_text or body.get("q") or body.get("text")
            labels = body.get("labels", labels)
            threshold = body.get("threshold", threshold)
        except Exception:
            pass  # Fall back to query params if JSON parsing fails

    if not query_text:
        raise HTTPException(
            status_code=400, 
            detail="Missing query text. Provide 'q' in query string or payload body."
        )

    # 2. Perform simple stemming/normalization (adjust if you have custom stemming logic)
    stemmed_query = query_text.lower().strip()

    # 3. Run zero-shot entity extraction
    raw_entities = runtime.extract_entities(query_text, labels, threshold=threshold)

    # 4. Construct diagnostics metadata
    diagnostics = {
        "store_id": STORE_ID,
        "adapter": adapter,
        "model_path": model_path,
        "threshold": threshold,
    }

    # 5. Return standardized tag payload
    return build_tag_payload(
        q=query_text,
        stemmed_query=stemmed_query,
        entities=raw_entities,
        diagnostics=diagnostics,
    )


if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, workers=1)