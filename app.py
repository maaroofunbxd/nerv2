import os
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
from gliner2_onnx import GLiNER2ONNXRuntime

# 1. Thread optimizations for your single-core physical EPYC nodes
os.environ["ORT_INTRA_OP_NUM_THREADS"] = "1"
os.environ["ORT_INTER_OP_NUM_THREADS"] = "1"

app = FastAPI()

MODEL_BASE_DIR = os.getenv("MODEL_BASE_DIR", "/mnt/models")
STORE_ID = os.getenv("STORE_ID", "")

# 1. Point the scan directly to the /mnt/models/gliner directory
search_dir = os.path.join(MODEL_BASE_DIR, "gliner")

try:
    all_folders = os.listdir(search_dir)
    
    # 2. Convert both strings to lowercase (.lower()) to completely ignore case issues
    target_folder = next((f for f in all_folders if STORE_ID.lower() in f.lower()), None)
    
    if target_folder:
        # Point directly to the found folder matching your store
        model_path = os.path.join(search_dir, target_folder, "model", "onnx")
    else:
        # A much safer fallback path structure if it still can't find it
        model_path = os.path.join(search_dir, f"{STORE_ID}", "model", "onnx")
except Exception:
    model_path = os.path.join(search_dir, f"{STORE_ID}", "model", "onnx")

print(f"📥 Resolved model path: {model_path}")

print(f"📦 Starting Model Worker for Store: {STORE_ID}")
print(f"📥 Attempting to load ONNX model from: {model_path}")

try:
    # Initialize GLiNER2 ONNX Runtime directly
    runtime = GLiNER2ONNXRuntime(model_path)
    print("✅ Model loaded successfully and ready for inference!")
except Exception as e:
    print(f"❌ Critical: Failed to load ONNX model. Error: {e}")
    runtime = None

class ExtractionRequest(BaseModel):
    text: str
    labels: List[str]
    threshold: Optional[float] = 0.5

@app.post("/v1/extract")
def extract(request: ExtractionRequest):
    if not runtime:
        raise HTTPException(status_code=500, detail=f"Model for store {STORE_ID} is failed or uninitialized.")
    
    # Run the zero-shot extraction engine
    entities = runtime.extract_entities(request.text, request.labels, threshold=request.threshold)
    return {
        "store_id": STORE_ID, 
        "entities": [
            {
                "text": ent.text, 
                "label": ent.label, 
                "start": ent.start, 
                "end": ent.end, 
                "score": float(ent.score)
            } for ent in entities
        ]
    }

if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, workers=1)