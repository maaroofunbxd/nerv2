#!/usr/bin/env python3
import argparse
import concurrent.futures
import json
import os
import shutil
import sys
import time
from pathlib import Path

# Ensure your repository pathing is correct
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmark_resource_monitor import BackgroundResourceMonitor, sample_once, current_process_rss_mb
from ner.gliner_ner.gliner_model import GLiNERNER

MIXED_QUERIES = [
    "blue cotton shirt",
    "nike running shoes",
    "apple iphone 15 pro",
    "The new 2026 Tesla Model Y features an updated battery pack manufactured in Texas.",
    "Dr. Elizabeth Blackwell was the first woman to receive a medical degree in the United States.",
    "Amazon Web Services (AWS) announced a strategic collaboration with Anthropic to accelerate the development of generative AI models, deploying Claude 3.5 Sonnet across multiple global cloud data centers including Northern Virginia and Frankfurt.",
    "During the second quarter financial call, Alphabet Inc. CEO Sundar Pichai highlighted a 14% increase in Google Cloud revenues, primarily driven by enterprise adoption of Vertex AI platforms and custom TPU v5e infrastructure hardware clusters."
]

DEFAULT_LABELS = ["organization", "person", "location", "product_type", "modifier"]

def clear_gpu_cache():
    try:
        import torch
        torch.cuda.empty_cache()
    except ImportError:
        pass

def execute_continuous_test(provider: str, model_path: Path, labels: list[str], duration_sec=60, concurrency=35):
    """Loads a single model and sustains a non-stop parallel load for a set duration."""
    os.environ["GLINER_ONNX_PROVIDERS"] = provider
    
    rss_start = current_process_rss_mb()
    gpu_start = sample_once(gpu_index=0)
    
    print(f"Loading engine on {provider}...")
    ner = GLiNERNER(str(model_path))
    _ = ner.preload()
    
    rss_after_load = current_process_rss_mb()
    gpu_after_load = sample_once(gpu_index=0)
    
    # Warmup
    ner.predict(MIXED_QUERIES[0], entity_labels=labels, clean_text=False)
    clear_gpu_cache()

    print(f"Starting continuous stress test: Sustaining concurrency={concurrency} for {duration_sec}s...")
    monitor = BackgroundResourceMonitor(interval_sec=0.5, gpu_index=0)
    monitor.start()
    
    total_completed_requests = 0
    stop_time = time.perf_counter() + duration_sec
    
    def worker_loop():
        nonlocal total_completed_requests
        local_count = 0
        idx = 0
        # Keep worker loop saturated until duration wall is hit
        while time.perf_counter() < stop_time:
            query = MIXED_QUERIES[idx % len(MIXED_QUERIES)]
            ner.predict(query, entity_labels=labels, clean_text=False)
            local_count += 1
            idx += 1
        return local_count

    t0_stress = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
        # Submit persistent workers equal to your concurrency limit
        futures = [executor.submit(worker_loop) for _ in range(concurrency)]
        for fut in concurrent.futures.as_completed(futures):
            total_completed_requests += fut.result()
            
    total_stress_wall = time.perf_counter() - t0_stress
    peak_metrics = monitor.stop()
    calculated_rps = total_completed_requests / total_stress_wall
    
    del ner
    clear_gpu_cache()
    
    return {
        "duration_tested_sec": total_stress_wall,
        "total_requests_processed": total_completed_requests,
        "ram_load_delta_mb": rss_after_load - rss_start,
        "vram_load_delta_mb": gpu_after_load.vram_used_mb - gpu_start.vram_used_mb,
        "sustained_rps": calculated_rps,
        "peak_resources_during_stress": peak_metrics.to_dict()
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=str, required=True)
    parser.add_argument("--duration", type=int, default=300, help="Duration in seconds (default: 5 min)")
    parser.add_argument("--concurrency", type=int, default=35, help="Simultaneous execution workers")
    args = parser.parse_args()
    
    base_model_path = Path(args.model_dir)
    
    print("================ SUSTAINED ENDURACE STRESS TEST ================")
    results = execute_continuous_test(
        provider="CUDAExecutionProvider,CPUExecutionProvider",
        model_path=base_model_path,
        labels=DEFAULT_LABELS,
        duration_sec=args.duration,
        concurrency=args.concurrency
    )
    
    print("\n================ FINAL ENDURANCE SUMMARY ================")
    print(json.dumps(results, indent=2))

if __name__ == "__main__":
    main()