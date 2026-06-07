import os
import sys
import logging

# Configure basic logging to match your application style
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("gpu_test")

print("=" * 60)
print("🚀 STARTING GLiNER ONNX GPU TEST")
print("=" * 60)

# 1. Check PyTorch System visibility
try:
    import torch
    print(f"🔹 PyTorch Version: {torch.__version__}")
    print(f"🔹 CUDA Available to PyTorch: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"🔹 GPU Device Name: {torch.cuda.get_device_name(0)}")
except ImportError:
    print("❌ PyTorch is not installed in this environment.")

# 2. Check ONNX Runtime execution providers
try:
    import onnxruntime as ort
    print(f"🔹 ONNX Runtime Version: {ort.__version__}")
    print(f"🔹 System Available Providers: {ort.get_available_providers()}")
except ImportError:
    print("❌ onnxruntime/onnxruntime-gpu is not installed.")

print("-" * 60)

# 3. Test GLiNER ONNX loading behavior
try:
    from gliner2_onnx import GLiNER2ONNXRuntime
    
    model_path = os.environ.get("GLINER_NER_BASE_PATH", "../models/gliner_ner") + "/v0"
    print(f"📦 Attempting to load GLiNER model from: {model_path}")
    
    # We pass both CUDA and CPU. It should prioritize CUDA.
    runtime = GLiNER2ONNXRuntime.from_pretrained(
        model_path,
        precision="fp16",
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
    )
    
    # Inspect the underlying ONNX Runtime session providers
    active_providers = runtime.session.get_providers()
    print(f"🔥 Active ONNX Runtime Session Providers: {active_providers}")
    
    if "CUDAExecutionProvider" in active_providers:
        print("\n✅ SUCCESS: GLiNER is successfully running on your GPU!")
    else:
        print("\n❌ FAILURE: GLiNER fell back to CPU.")
        
except Exception as e:
    print(f"\n💥 Error occurred during model loading: {e}")

print("=" * 60)