# Experimental CPU ONNX fallback (not production). See docs/cpu-fallback-onnx.md.
# Build: docker build -f onnx_cpu/Dockerfile -t gliner-onnx-cpu:local .
# Worker: docker run --rm -p 8000:8000 -e STORE_ID=<site-id> -v /path/to/models:/mnt/models gliner-onnx-cpu:local
# Gateway: docker run --rm -p 8000:8000 gliner-onnx-cpu:local python gateway.py
FROM python:3.10-slim

WORKDIR /app/onnx_cpu

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    fastapi==0.110.0 \
    uvicorn[standard]==0.28.0 \
    pydantic==2.6.4 \
    httpx==0.27.0 \
    numpy==1.26.4 \
    onnxruntime==1.17.1 \
    gliner2-onnx==0.1.0

COPY onnx_cpu/worker.py onnx_cpu/gateway.py ./

EXPOSE 8000

CMD ["python", "worker.py"]
