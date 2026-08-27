#!/usr/bin/env python3
"""
Compare GLiNER2 PyTorch+LoRA vs split-ONNX inference on CPU.

Requires: torch, gliner2, gliner2-onnx, onnxruntime

Example:
  python3 scripts/benchmark_cpu_lora_vs_onnx.py \\
    --lora_dir /mnt/models/gliner/<site>/model/lora_adapter \\
    --onnx_dir /mnt/models/gliner/<site>/model/onnx
"""

from __future__ import annotations

import argparse
import time

import numpy as np
from gliner2 import GLiNER2

try:
    from gliner2_onnx import GLiNER2ONNXRuntime
except ImportError:
    raise SystemExit(
        "gliner2-onnx is required: pip install gliner2-onnx onnxruntime"
    ) from None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark GLiNER2 PyTorch+LoRA vs split-ONNX on CPU",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--text",
        type=str,
        default="The new ultra-premium smartphone model-X features a dynamic modifier array.",
        help="Input text for NER",
    )
    parser.add_argument(
        "--labels",
        type=str,
        nargs="+",
        default=["product", "modifier"],
        help="Entity labels to extract",
    )
    parser.add_argument(
        "--pytorch_model",
        type=str,
        default="fastino/gliner2-multi-v1",
        help="Base PyTorch model ID or path",
    )
    parser.add_argument(
        "--lora_dir",
        type=str,
        required=True,
        help="Directory with LoRA adapter weights",
    )
    parser.add_argument(
        "--onnx_dir",
        type=str,
        required=True,
        help="Directory with ONNX sub-graphs and JSON configs",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=10,
        help="Benchmark iterations per backend",
    )
    args = parser.parse_args()

    print("\n=== PyTorch + LoRA (CPU) ===")
    print(f"Loading {args.pytorch_model} + adapter {args.lora_dir} ...")
    start_load = time.time()
    try:
        model = GLiNER2.from_pretrained(args.pytorch_model, map_location="cpu")
        model.load_adapter(args.lora_dir)
        print(f"Loaded in {time.time() - start_load:.2f}s")

        model.extract_entities(args.text, args.labels)
        pytorch_latencies = []
        for _ in range(args.iterations):
            t0 = time.time()
            model.extract_entities(args.text, args.labels)
            pytorch_latencies.append(time.time() - t0)
        print(f"-> PyTorch CPU avg latency: {np.mean(pytorch_latencies) * 1000:.2f} ms")
    except Exception as exc:
        print(f"PyTorch baseline failed: {exc}")

    print("\n=== Split-ONNX (CPU) ===")
    print(f"Loading ONNX sessions from {args.onnx_dir} ...")
    start_load = time.time()
    try:
        runtime = GLiNER2ONNXRuntime(args.onnx_dir)
        print(f"Loaded in {time.time() - start_load:.2f}s")

        runtime.extract_entities(args.text, args.labels)
        onnx_latencies = []
        for _ in range(args.iterations):
            t0 = time.time()
            runtime.extract_entities(args.text, args.labels)
            onnx_latencies.append(time.time() - t0)
        print(f"-> ONNX CPU avg latency: {np.mean(onnx_latencies) * 1000:.2f} ms")
    except Exception as exc:
        print(f"ONNX benchmark failed: {exc}")
        print("Ensure ONNX graphs and JSON configs are in --onnx_dir.")


if __name__ == "__main__":
    main()
