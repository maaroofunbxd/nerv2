#!/usr/bin/env python3
"""
Core GLiNER2 model benchmark (PyTorch, optional LoRA adapter).

Examples:
  CUDA_VISIBLE_DEVICES="" python3 scripts/benchmark_model_core.py
  python3 scripts/benchmark_model_core.py --adapter_path /mnt/models/adapters/model_1 --cpu
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch
from gliner2 import GLiNER2


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Core GLiNER2 model performance benchmark")
    parser.add_argument(
        "--model_path",
        type=str,
        default="fastino/gliner2-multi-v1",
        help="Base model ID or path",
    )
    parser.add_argument(
        "--adapter_path",
        type=str,
        default=None,
        help="Optional path to a LoRA adapter directory",
    )
    parser.add_argument("--runs", type=int, default=50, help="Timed iterations")
    parser.add_argument("--warmup", type=int, default=10, help="Warmup iterations")
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Force CPU execution even if CUDA is available",
    )
    return parser.parse_args()


def run_benchmark() -> None:
    args = get_args()

    print(f"--- Isolating model: {args.model_path} ---")
    device = "cpu" if args.cpu else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on: {device.upper()}")

    model = GLiNER2.from_pretrained(args.model_path, map_location=device).to(device)
    if args.adapter_path:
        print(f"Applying adapter: {args.adapter_path}")
        model.load_adapter(args.adapter_path)

    test_suites = {
        "Short Input (2 Labels)": {
            "text": "The new smartphone model-X features a dynamic modifier.",
            "labels": ["product", "modifier"],
        },
        "Medium Input (5 Labels)": {
            "text": "Acme Corp bought 50 units of model-X from distributor GlobalTrade in NY on 2026-07-14.",
            "labels": ["company", "quantity", "product", "location", "date"],
        },
        "Heavy Input (12 Labels)": {
            "text": "Please redact the email tech-support@acme.com, credit card 4111-2222-3333-4444, and phone 555-0199 immediately.",
            "labels": [
                "email",
                "credit_card",
                "phone",
                "name",
                "address",
                "ssn",
                "ip",
                "dns",
                "url",
                "password",
                "username",
                "account",
            ],
        },
    }

    for suite_name, payload in test_suites.items():
        print(f"\nEvaluating suite: {suite_name}")

        for _ in range(args.warmup):
            model.extract_entities(payload["text"], payload["labels"])

        latencies = []
        for _ in range(args.runs):
            t0 = time.time()
            model.extract_entities(payload["text"], payload["labels"])
            latencies.append((time.time() - t0) * 1000)

        print(f"  -> Min latency: {np.min(latencies):.2f} ms")
        print(f"  -> Max latency: {np.max(latencies):.2f} ms")
        print(f"  -> Avg latency: {np.mean(latencies):.2f} ms")
        print(f"  -> Std dev:     {np.std(latencies):.2f} ms")


if __name__ == "__main__":
    run_benchmark()
