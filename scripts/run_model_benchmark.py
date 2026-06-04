#!/usr/bin/env python3
"""
GLiNER Performance Testing & Diagnostic Suite

Subcommands:
  load       - Validate resource footprints and timings for a single model load.
  matrix     - Stress test multiple configurations (CPU/GPU, Single/Multi-node).
  endurance  - Sustain a non-stop execution load to verify long-term stability.
"""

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

# Shared Test Payloads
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


# ==========================================
# SHARED UTILITIES
# ==========================================

def clear_gpu_cache():
    """Tries to clear PyTorch/CUDA cache if torch is available."""
    try:
        import torch
        torch.cuda.empty_cache()
    except ImportError:
        pass


def setup_isolated_models(base_dir: Path, count: int) -> list[Path]:
    """Creates physical copies of the model directory on disk to isolate ORT allocations."""
    base_dir = Path(base_dir)
    isolated_paths = []
    for i in range(count):
        copy_dir = base_dir.parent / f"{base_dir.name}_isolated_test_node_{i}"
        if not copy_dir.exists():
            shutil.copytree(base_dir, copy_dir)
        isolated_paths.append(copy_dir)
    return isolated_paths


def cleanup_isolated_models(paths: list[Path]):
    """Removes temporary directory clones."""
    for p in paths:
        if p.exists():
            shutil.rmtree(p)


# ==========================================
# COMMAND ENGINE 1: LOAD DIAGNOSTIC
# ==========================================

def handle_load(args):
    # Import inside the runner after env variables are parsed/set by the caller
    from ner.gliner_ner.gliner_model import GLiNERNER

    model_dir = Path(args.model_dir)
    if not model_dir.is_dir():
        print(f"Model directory missing: {model_dir}", file=sys.stderr)
        sys.exit(1)

    labels = [x.strip() for x in args.labels.split(",") if x.strip()]
    providers = os.environ.get("GLINER_ONNX_PROVIDERS", "CPUExecutionProvider")

    rss_before_mb = current_process_rss_mb()
    host_before = sample_once(gpu_index=args.gpu_index)

    monitor = BackgroundResourceMonitor(interval_sec=args.sample_interval, gpu_index=args.gpu_index)
    monitor.start()

    t0 = time.perf_counter()
    ner = GLiNERNER(str(model_dir))
    load_sec = ner.preload()
    load_wall_sec = time.perf_counter() - t0

    predict_ms = None
    if args.run_predict:
        t1 = time.perf_counter()
        ner.predict(args.query, entity_labels=labels, clean_text=False)
        predict_ms = (time.perf_counter() - t1) * 1000.0

    resources = monitor.stop()
    rss_after_mb = current_process_rss_mb()
    host_after = sample_once(gpu_index=args.gpu_index)

    try:
        active_providers = ner.runtime.encoder.get_providers()
    except Exception:
        active_providers = []

    report = {
        "model_dir": str(model_dir.resolve()),
        "GLINER_ONNX_PROVIDERS": providers,
        "active_onnx_providers": active_providers,
        "load_time_sec": load_sec,
        "load_wall_sec": load_wall_sec,
        "predict_ms": predict_ms,
        "process_rss_mb": {
            "before": rss_before_mb,
            "after": rss_after_mb,
            "delta": rss_after_mb - rss_before_mb,
        },
        "host_ram_used_mb": {
            "before": host_before.ram_used_mb,
            "after": host_after.ram_used_mb,
        },
        "gpu_at_end": {
            "util_pct": host_after.gpu_util_pct,
            "vram_used_mb": host_after.vram_used_mb,
            "vram_total_mb": host_after.vram_total_mb,
        },
        "resources_during_load": resources.to_dict(),
    }

    print(json.dumps(report, indent=2))
    if args.json_out:
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved report to {args.json_out}", file=sys.stderr)


# ==========================================
# COMMAND ENGINE 2: MATRIX LOAD TEST
# ==========================================

def execute_matrix_run(provider: str, model_paths: list[Path], labels: list[str], total_reqs, concurrency):
    from ner.gliner_ner.gliner_model import GLiNERNER
    os.environ["GLINER_ONNX_PROVIDERS"] = provider
    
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
    
    for m in models:
        m.predict(MIXED_QUERIES[0], entity_labels=labels, clean_text=False)
    clear_gpu_cache()

    monitor = BackgroundResourceMonitor(interval_sec=0.1, gpu_index=0)
    monitor.start()
    
    def worker_task(index):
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


def handle_matrix(args):
    base_model_path = Path(args.model_dir)
    labels = DEFAULT_LABELS
    n = args.nodes
    
    print("Initializing isolated environments on disk to ensure honest tracking...")
    model_paths = setup_isolated_models(base_model_path, n)
    single_model_path = [base_model_path]
    
    results = {}
    try:
        print("Running: Single Model -> CPU...")
        results["cpu_single"] = execute_matrix_run("CPUExecutionProvider", single_model_path, labels, total_reqs=40, concurrency=4)
        
        print(f"Running: {n} Multi-Adapter Models -> CPU...")
        results["cpu_multi_2"] = execute_matrix_run("CPUExecutionProvider", model_paths, labels, total_reqs=100, concurrency=10)
        
        print("Running: Single Model -> GPU...")
        results["gpu_single"] = execute_matrix_run("CUDAExecutionProvider,CPUExecutionProvider", single_model_path, labels, total_reqs=100, concurrency=10)
        
        print(f"Running: {n} Multi-Adapter Models -> GPU...")
        results["gpu_multi_2"] = execute_matrix_run("CUDAExecutionProvider,CPUExecutionProvider", model_paths, labels, total_reqs=250, concurrency=25)
    finally:
        print("Cleaning up temporary disk clones...")
        cleanup_isolated_models(model_paths)
        
    print("\n================ BENCHMARK MATRIX SUMMARY ================")
    print(json.dumps(results, indent=2))
    
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nMatrix results successfully saved to: {args.out}")


# ==========================================
# COMMAND ENGINE 3: CONTINUOUS ENDURANCE
# ==========================================

def handle_endurance(args):
    from ner.gliner_ner.gliner_model import GLiNERNER
    base_model_path = Path(args.model_dir)
    labels = DEFAULT_LABELS
    provider = "CUDAExecutionProvider,CPUExecutionProvider"
    
    print("================ SUSTAINED ENDURANCE STRESS TEST ================")
    os.environ["GLINER_ONNX_PROVIDERS"] = provider
    
    rss_start = current_process_rss_mb()
    gpu_start = sample_once(gpu_index=0)
    
    print(f"Loading engine on {provider}...")
    ner = GLiNERNER(str(base_model_path))
    _ = ner.preload()
    
    rss_after_load = current_process_rss_mb()
    gpu_after_load = sample_once(gpu_index=0)
    
    ner.predict(MIXED_QUERIES[0], entity_labels=labels, clean_text=False)
    clear_gpu_cache()

    print(f"Starting continuous stress test: Sustaining concurrency={args.concurrency} for {args.duration}s...")
    monitor = BackgroundResourceMonitor(interval_sec=0.5, gpu_index=0)
    monitor.start()
    
    total_completed_requests = 0
    stop_time = time.perf_counter() + args.duration
    
    def worker_loop():
        nonlocal total_completed_requests
        local_count = 0
        idx = 0
        while time.perf_counter() < stop_time:
            query = MIXED_QUERIES[idx % len(MIXED_QUERIES)]
            ner.predict(query, entity_labels=labels, clean_text=False)
            local_count += 1
            idx += 1
        return local_count

    t0_stress = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        futures = [executor.submit(worker_loop) for _ in range(args.concurrency)]
        for fut in concurrent.futures.as_completed(futures):
            total_completed_requests += fut.result()
            
    total_stress_wall = time.perf_counter() - t0_stress
    peak_metrics = monitor.stop()
    calculated_rps = total_completed_requests / total_stress_wall
    
    del ner
    clear_gpu_cache()
    
    results = {
        "duration_tested_sec": total_stress_wall,
        "total_requests_processed": total_completed_requests,
        "ram_load_delta_mb": rss_after_load - rss_start,
        "vram_load_delta_mb": gpu_after_load.vram_used_mb - gpu_start.vram_used_mb,
        "sustained_rps": calculated_rps,
        "peak_resources_during_stress": peak_metrics.to_dict()
    }
    
    print("\n================ FINAL ENDURANCE SUMMARY ================")
    print(json.dumps(results, indent=2))


# ==========================================
# CLI ROUTER ENTRIES
# ==========================================

def main():
    parser = argparse.ArgumentParser(description="GLiNER Model Performance Toolkit")
    subparsers = parser.add_subparsers(dest="command", required=True, help="Testing strategy mode")
    
    # 1. Command: load
    parser_load = subparsers.add_parser("load", help="Benchmark single GLiNER model load + resources.")
    parser_load.add_argument("--model-dir", required=True, help="Path to v0/ directory.")
    parser_load.add_argument("--run-predict", action="store_true", help="Run one predict loop directly after load.")
    parser_load.add_argument("--query", default="mango icecream", help="Query string to predict against.")
    parser_load.add_argument("--labels", default="product_type,modifier", help="Comma-separated entity labels.")
    parser_load.add_argument("--gpu-index", type=int, default=0)
    parser_load.add_argument("--sample-interval", type=float, default=0.2)
    parser_load.add_argument("--json-out", type=Path)
    parser_load.set_defaults(func=handle_load)
    
    # 2. Command: matrix
    parser_matrix = subparsers.add_parser("matrix", help="Run multi-provider/multi-model hardware matrix profiles.")
    parser_matrix.add_argument("--model-dir", type=str, required=True, help="Base GLiNER model path")
    parser_matrix.add_argument("--nodes", type=int, default=2, help="Number of multi-adapter filesystem copies to build.")
    parser_matrix.add_argument("--out", type=str, default="benchmark_results.json", help="Destination metadata file.")
    parser_matrix.set_defaults(func=handle_matrix)
    
    # 3. Command: endurance
    parser_endurance = subparsers.add_parser("endurance", help="Run single-model persistent time-box stress testing.")
    parser_endurance.add_argument("--model-dir", type=str, required=True, help="Base GLiNER model path")
    parser_endurance.add_argument("--duration", type=int, default=300, help="Window length run time in seconds.")
    parser_endurance.add_argument("--concurrency", type=int, default=35, help="Simultaneous processing threading workers.")
    parser_endurance.set_defaults(func=handle_endurance)
    
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    try:
        main()
    except SystemExit as e:
        sys.exit(e.code)