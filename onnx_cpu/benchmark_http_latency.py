"""Manual CPU vs GPU /tag latency benchmark for onnx_cpu fallback."""

import time

import numpy as np
import requests

CPU_URL = "http://localhost:8000/tag"
GPU_URL = "http://gliner.prod.ap-southeast-1.infra/tag"

PARAMS = {
    "q": "sona masoori rice 5kg pack",
    "adapter": "ss-unbxd-aapac-prod-live-dmart-multi-store56271744729216",
}


def benchmark(url: str, name: str, num_requests: int = 100) -> None:
    requests.get(url, params=PARAMS)

    latencies = []
    for _ in range(num_requests):
        start = time.perf_counter()
        res = requests.get(url, params=PARAMS)
        end = time.perf_counter()

        if res.status_code == 200:
            latencies.append((end - start) * 1000)

    print(f"=== {name} Benchmark Results ({num_requests} requests) ===")
    print(f"  Mean Latency : {np.mean(latencies):.2f} ms")
    print(f"  p50 Latency  : {np.percentile(latencies, 50):.2f} ms")
    print(f"  p95 Latency  : {np.percentile(latencies, 95):.2f} ms")
    print(f"  p99 Latency  : {np.percentile(latencies, 99):.2f} ms")
    print(f"  Min / Max    : {np.min(latencies):.2f} ms / {np.max(latencies):.2f} ms\n")


if __name__ == "__main__":
    benchmark(CPU_URL, "CPU Worker")
    benchmark(GPU_URL, "GPU Worker")
