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

# Real-world payload variety
MIXED_QUERIES = [
    # Short queries
    "blue cotton shirt",
    "nike running shoes",
    "apple iphone 15 pro",
    # Medium queries
    "The new 2026 Tesla Model Y features an updated battery pack manufactured in Texas.",
    "Dr. Elizabeth Blackwell was the first woman to receive a medical degree in the United States.",
    # Long complex queries
    "Amazon Web Services (AWS) announced a strategic collaboration with Anthropic to accelerate the development of generative AI models, deploying Claude 3.5 Sonnet across multiple global cloud data centers including Northern Virginia and Frankfurt.",
    "During the second quarter financial call, Alphabet Inc. CEO Sundar Pichai highlighted a 14% increase in Google Cloud revenues, primarily driven by enterprise adoption of Vertex AI platforms and custom TPU v5e infrastructure hardware clusters."
]

DEFAULT_LABELS = ["organization", "person", "location", "product_type", "modifier"]

def clear_gpu_cache():
    """Tries to clear PyTorch/CUDA cache if torch is available."""
    try:
        import torch
        torch.cuda.empty_cache()
    except ImportError:
        pass

def setup_isolated_models(base_dir: Path, count: int) -> list[Path]:
    """
    Creates physical copies of the model directory on disk.
    This forces ONNX Runtime to allocate separate memory channels
    and bypasses file-system mapping shortcuts.
    """
    base_dir = Path(base_dir)
    isolated_paths = []
    for i in range(count):
        copy_dir = base_dir.parent / f"{base_dir.name}_isolated_test_node_{i}"
        if not copy_dir.exists():
            shutil.copytree(base_dir, copy_dir)
        isolated_paths.append(copy_dir)
    return isolated_paths

def cleanup_isolated_models(paths: list[Path]):
    """Removes the temporary directory clones."""
    for p in paths:
        if p.exists():
            shutil.rmtree(p)

def execute_load_test(provider: str, model_paths: list[Path], labels: list[str], total_reqs=100, concurrency=10):
    """Loads target models and runs a parallel blast of mixed queries."""
    os.environ["GLINER_ONNX_PROVIDERS"] = provider
    
    # 1. Track Allocation & Load Times
    rss_start = current_process_rss_mb()
    gpu_start = sample_once(gpu_index=0)
    
    models = []
    load_times = []
    
    t0_load = time.perf_counter()
    for p in model_paths:
        ner = GLiNERNER(str(p))
        t_init = time.perf_counter()
        _ = ner.preload()
        load_times.append(time.perf_counter() - t_init)
        models.append(ner)
    total_load_wall = time.perf_counter() - t0_load
    
    rss_after_load = current_process_rss_mb()
    gpu_after_load = sample_once(gpu_index=0)
    
    # Warm up all engines to eliminate compilation spike from the actual RPS loop
    for m in models:
        m.predict(MIXED_QUERIES[0], entity_labels=labels, clean_text=False)
        
    clear_gpu_cache()

    # 2. Run Parallel Stress Test
    monitor = BackgroundResourceMonitor(interval_sec=0.1, gpu_index=0)
    monitor.start()
    
    def worker_task(index):
        # Round-robin selection of both model instance and query size
        model_instance = models[index % len(models)]
        query = MIXED_QUERIES[index % len(MIXED_QUERIES)]
        model_instance.predict(query, entity_labels=labels, clean_text=False)

    t0_rps = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = [executor.submit(worker_task, i) for i in range(total_reqs)]
        concurrent.futures.wait(futures)
    total_rps_wall = time.perf_counter() - t0_rps
    
    peak_metrics = monitor.stop()
    calculated_rps = total_reqs / total_rps_wall
    
    # Clean up instances completely from memory
    del models
    clear_gpu_cache()
    
    return {
        "avg_individual_load_sec": sum(load_times) / len(load_times),
        "total_load_wall_sec": total_load_wall,
        "ram_load_delta_mb": rss_after_load - rss_start,
        "vram_load_delta_mb": gpu_after_load.vram_used_mb - gpu_start.vram_used_mb,
        "achieved_rps": calculated_rps,
        "peak_resources_during_rps": peak_metrics.to_dict()
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=str, required=True, help="Base GLiNER model path")
    parser.add_argument("--out", type=str, default="benchmark_results.json")
    args = parser.parse_args()
    
    base_model_path = Path(args.model_dir)
    labels = DEFAULT_LABELS
    
    print("Initializing isolated environments on disk to ensure honest tracking...")
    five_model_paths = setup_isolated_models(base_model_path, 5)
    single_model_path = [base_model_path]
    
    results = {}
    
    try:
        # Configuration Run 1: Single Model on CPU
        print("Running: Single Model -> CPU...")
        results["cpu_single"] = execute_load_test("CPUExecutionProvider", single_model_path, labels, total_reqs=40, concurrency=4)
        
        # Configuration Run 2: 5 Models on CPU
        print("Running: 5 Multi-Adapter Models -> CPU...")
        results["cpu_multi_5"] = execute_load_test("CPUExecutionProvider", five_model_paths, labels, total_reqs=100, concurrency=10)
        
        # Configuration Run 3: Single Model on GPU
        print("Running: Single Model -> GPU...")
        results["gpu_single"] = execute_load_test("CUDAExecutionProvider,CPUExecutionProvider", single_model_path, labels, total_reqs=100, concurrency=10)
        
        # Configuration Run 4: 5 Models on GPU
        print("Running: 5 Multi-Adapter Models -> GPU...")
        results["gpu_multi_5"] = execute_load_test("CUDAExecutionProvider,CPUExecutionProvider", five_model_paths, labels, total_reqs=250, concurrency=25)
        
    finally:
        print("Cleaning up temporary disk clones...")
        cleanup_isolated_models(five_model_paths)
        
    # Standard output summary
    print("\n================ BENCHMARK MATRIX SUMMARY ================")
    print(json.dumps(results, indent=2))
    
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nMatrix results successfully saved to: {args.out}")

if __name__ == "__main__":
    main()