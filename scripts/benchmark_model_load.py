#!/usr/bin/env python3
"""
Measure ONNX model load time and memory for one GLiNER bundle (in-process).

Best for CPU vs GPU provider comparison and load-time baselines.
Does not start the HTTP server.

Examples:
  GLINER_ONNX_PROVIDERS=CPUExecutionProvider \\
    python scripts/benchmark_model_load.py --model-dir ./models/gliner_ner/v0

  GLINER_ONNX_PROVIDERS=CUDAExecutionProvider,CPUExecutionProvider \\
    python scripts/benchmark_model_load.py --model-dir ./models/gliner_ner/v0 \\
    --run-predict --json-out load-gpu.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from benchmark_resource_monitor import (  # noqa: E402
    BackgroundResourceMonitor,
    current_process_rss_mb,
    sample_once,
)

DEFAULT_LABELS = ["product_type", "modifier"]
DEFAULT_QUERY = "mango icecream"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Benchmark single GLiNER model load + resources.")
    p.add_argument("--model-dir", required=True, help="Path to v0/ (contains config.json).")
    p.add_argument("--run-predict", action="store_true", help="Run one predict after load.")
    p.add_argument("--query", default=DEFAULT_QUERY)
    p.add_argument(
        "--labels",
        default=",".join(DEFAULT_LABELS),
        help="Comma-separated entity labels.",
    )
    p.add_argument("--gpu-index", type=int, default=0)
    p.add_argument("--sample-interval", type=float, default=0.2)
    p.add_argument("--json-out", type=Path)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    model_dir = Path(args.model_dir)
    if not model_dir.is_dir():
        print(f"model dir missing: {model_dir}", file=sys.stderr)
        return 1

    # Import after env is set (GLINER_ONNX_PROVIDERS read at init).
    from ner.gliner_ner.gliner_model import GLiNERNER  # noqa: PLC0415

    labels = [x.strip() for x in args.labels.split(",") if x.strip()]
    providers = os.environ.get("GLINER_ONNX_PROVIDERS", "CPUExecutionProvider")

    rss_before_mb = current_process_rss_mb()
    host_before = sample_once(gpu_index=args.gpu_index)

    monitor = BackgroundResourceMonitor(
        interval_sec=args.sample_interval,
        gpu_index=args.gpu_index,
    )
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
    except Exception:  # noqa: BLE001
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
        print(f"\nSaved {args.json_out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
