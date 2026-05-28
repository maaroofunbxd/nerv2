#!/usr/bin/env python3
"""
Load multiple GLiNERNER instances (simulates ~N site adapters) and report
load time + RAM / GPU memory.

Uses the same model directory repeated unless you pass --model-dir multiple times.
Peak VRAM/GPU util during a short predict loop approximates multi-adapter inference load.

Examples:
  python scripts/benchmark_multi_model.py \\
    --model-dir ./models/gliner_ner/v0 --count 5 --run-predict

  GLINER_ONNX_PROVIDERS=CUDAExecutionProvider,CPUExecutionProvider \\
    python scripts/benchmark_multi_model.py --model-dir ./models/gliner_ner/v0 \\
    --count 5 --predict-rounds 20 --json-out multi5-gpu.json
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
DEFAULT_QUERIES = ["mango icecream", "red running shoes", "blue cotton shirt"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Benchmark loading N GLiNER models in one process.")
    p.add_argument(
        "--model-dir",
        action="append",
        required=True,
        help="Model directory (repeat for different bundles).",
    )
    p.add_argument(
        "--count",
        type=int,
        default=5,
        help="If one --model-dir given, load this many instances of it (default 5).",
    )
    p.add_argument("--run-predict", action="store_true", help="Run predict loop after all loads.")
    p.add_argument(
        "--predict-rounds",
        type=int,
        default=10,
        help="Predictions per model when --run-predict (round-robin queries).",
    )
    p.add_argument("--labels", default=",".join(DEFAULT_LABELS))
    p.add_argument("--gpu-index", type=int, default=0)
    p.add_argument("--sample-interval", type=float, default=0.2)
    p.add_argument("--json-out", type=Path)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    dirs = [Path(d) for d in args.model_dir]
    if len(dirs) == 1:
        dirs = [dirs[0]] * args.count
    if not dirs:
        print("no model dirs", file=sys.stderr)
        return 1
    for d in dirs:
        if not d.is_dir():
            print(f"model dir missing: {d}", file=sys.stderr)
            return 1

    from ner.gliner_ner.gliner_model import GLiNERNER  # noqa: PLC0415

    labels = [x.strip() for x in args.labels.split(",") if x.strip()]
    providers = os.environ.get("GLINER_ONNX_PROVIDERS", "CPUExecutionProvider")

    rss_before = current_process_rss_mb()
    per_model: list[dict] = []

    load_monitor = BackgroundResourceMonitor(
        interval_sec=args.sample_interval,
        gpu_index=args.gpu_index,
    )
    load_monitor.start()

    models: list[GLiNERNER] = []
    total_load_sec = 0.0
    t_all = time.perf_counter()
    for i, model_dir in enumerate(dirs):
        ner = GLiNERNER(str(model_dir))
        t0 = time.perf_counter()
        load_sec = ner.preload()
        wall = time.perf_counter() - t0
        total_load_sec += load_sec
        rss_now = current_process_rss_mb()
        snap = sample_once(gpu_index=args.gpu_index)
        per_model.append(
            {
                "index": i,
                "model_dir": str(model_dir.resolve()),
                "load_time_sec": load_sec,
                "load_wall_sec": wall,
                "process_rss_mb_after": rss_now,
                "vram_used_mb_after": snap.vram_used_mb,
                "gpu_util_pct_after": snap.gpu_util_pct,
            }
        )
        models.append(ner)

    load_resources = load_monitor.stop()
    load_phase_wall_sec = time.perf_counter() - t_all
    rss_after_load = current_process_rss_mb()

    predict_resources = None
    predict_wall_sec = None
    if args.run_predict:
        pred_monitor = BackgroundResourceMonitor(
            interval_sec=args.sample_interval,
            gpu_index=args.gpu_index,
        )
        pred_monitor.start()
        t_pred = time.perf_counter()
        for r in range(args.predict_rounds):
            ner = models[r % len(models)]
            q = DEFAULT_QUERIES[r % len(DEFAULT_QUERIES)]
            ner.predict(q, entity_labels=labels, clean_text=False)
        predict_wall_sec = time.perf_counter() - t_pred
        predict_resources = pred_monitor.stop()

    host_end = sample_once(gpu_index=args.gpu_index)

    report = {
        "model_count": len(models),
        "GLINER_ONNX_PROVIDERS": providers,
        "total_load_time_sec": total_load_sec,
        "load_phase_wall_sec": load_phase_wall_sec,
        "predict_wall_sec": predict_wall_sec,
        "process_rss_mb": {
            "before": rss_before,
            "after_load": rss_after_load,
            "delta_load": rss_after_load - rss_before,
            "end": current_process_rss_mb(),
        },
        "per_model": per_model,
        "resources_during_load": load_resources.to_dict(),
        "resources_during_predict": (
            predict_resources.to_dict() if predict_resources else None
        ),
        "gpu_at_end": {
            "util_pct": host_end.gpu_util_pct,
            "vram_used_mb": host_end.vram_used_mb,
            "vram_total_mb": host_end.vram_total_mb,
        },
        "note": (
            "Same model_dir repeated simulates N adapters with identical weights; "
            "use multiple --model-dir values when you have distinct bundles."
        ),
    }

    print(json.dumps(report, indent=2))
    if args.json_out:
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved {args.json_out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
