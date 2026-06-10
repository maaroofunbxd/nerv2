#!/usr/bin/env python3
"""
HTTP benchmark for the multi-LoRA GPU pool (POST /ner or GET /tag).

Runs from any machine/pod with network access to the service — no GPU required on
the client. Use a sleep/debug pod in-cluster or port-forward for isolated load.

Examples:
  # Single-adapter throughput
  python scripts/benchmark_gpu_pool.py \\
      --base-url http://gliner-ner.ner.svc:80 \\
      --adapter adapter_01 --requests 200 --concurrency 8

  # Multi-adapter fanout (exercises batching + per-adapter routing)
  python scripts/benchmark_gpu_pool.py \\
      --base-url http://127.0.0.1:8000 \\
      --adapter-range 0-14 --requests 500 --concurrency 32 --json-out bench.json

  # GET /tag path (includes stem + enriched lookup)
  python scripts/benchmark_gpu_pool.py \\
      --endpoint tag --adapter adapter_01 --requests 100
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))


@dataclass
class Sample:
    status: int
    wall_latency_ms: float
    server_latency_ms: float | None = None
    adapter_id: str = ""
    inference_path: str = ""
    worker_id: int | None = None
    ok: bool = False
    error: str = ""


@dataclass
class HealthSnapshot:
    fetched_at: float
    status: int
    body: dict = field(default_factory=dict)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Benchmark multi-LoRA GPU pool over HTTP.")
    p.add_argument("--base-url", default="http://127.0.0.1:8000", help="Service base URL.")
    p.add_argument("--endpoint", choices=("ner", "tag"), default="ner", help="API to hit.")
    p.add_argument("--adapter", action="append", dest="adapters", help="Adapter id (repeatable).")
    p.add_argument(
        "--adapter-range",
        help="Inclusive adapter index range, e.g. 0-14 → adapter_00..adapter_14.",
    )
    p.add_argument("--text", default="mango ice cream", help="Default query text.")
    p.add_argument("--query-file", type=Path, help="One query per line.")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--requests", type=int, default=300)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--timeout-sec", type=float, default=30.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--json-out", type=Path, help="Write full JSON report here.")
    p.add_argument(
        "--monitor-resources",
        action="store_true",
        help="Sample host RAM/GPU during measure phase (client host; use co-located pod for server GPU).",
    )
    p.add_argument("--gpu-index", type=int, default=0)
    p.add_argument("--sample-interval", type=float, default=0.25)
    return p.parse_args()


def _adapter_names(args: argparse.Namespace) -> list[str]:
    if args.adapters:
        return list(args.adapters)
    if args.adapter_range:
        lo_s, hi_s = args.adapter_range.split("-", 1)
        lo, hi = int(lo_s), int(hi_s)
        return [f"adapter_{i:02d}" for i in range(lo, hi + 1)]
    return ["adapter_01"]


def _load_texts(args: argparse.Namespace) -> list[str]:
    if args.query_file:
        if not args.query_file.exists():
            raise FileNotFoundError(args.query_file)
        lines = [ln.strip() for ln in args.query_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if lines:
            return lines
    return [args.text]


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return float("nan")
    if pct <= 0:
        return sorted_values[0]
    if pct >= 100:
        return sorted_values[-1]
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return sorted_values[lo]
    frac = rank - lo
    return sorted_values[lo] * (1 - frac) + sorted_values[hi] * frac


def _latency_stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {"count": 0}
    s = sorted(values)
    return {
        "count": len(s),
        "min": s[0],
        "p50": _percentile(s, 50),
        "p95": _percentile(s, 95),
        "p99": _percentile(s, 99),
        "max": s[-1],
        "mean": statistics.fmean(s),
    }


def _fetch_health(base_url: str, timeout_sec: float) -> HealthSnapshot:
    url = f"{base_url.rstrip('/')}/health"
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(url, timeout=timeout_sec) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            return HealthSnapshot(fetched_at=start, status=int(resp.status), body=body)
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw)
        except json.JSONDecodeError:
            body = {"error": raw}
        return HealthSnapshot(fetched_at=start, status=int(e.code), body=body)
    except Exception as e:  # noqa: BLE001
        return HealthSnapshot(fetched_at=start, status=0, body={"error": str(e)})


def _one_ner(base_url: str, text: str, adapter_id: str, threshold: float, timeout_sec: float) -> Sample:
    url = f"{base_url.rstrip('/')}/ner"
    payload = json.dumps({"text": text, "adapter_id": adapter_id, "threshold": threshold}).encode("utf-8")
    req = urllib.request.Request(url, data=payload, method="POST", headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    status = 0
    err = ""
    server_ms: float | None = None
    inference_path = ""
    worker_id: int | None = None
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            status = int(resp.status)
            data = json.loads(resp.read().decode("utf-8"))
            server_ms = float(data.get("latency_ms", 0))
            inference_path = str(data.get("inference_path", ""))
            wid = data.get("worker_id")
            worker_id = int(wid) if wid is not None else None
    except urllib.error.HTTPError as e:
        status = int(e.code)
        err = e.read().decode("utf-8", errors="replace")[:500]
    except Exception as e:  # noqa: BLE001
        err = str(e)
    wall_ms = (time.perf_counter() - start) * 1000.0
    return Sample(
        status=status,
        wall_latency_ms=wall_ms,
        server_latency_ms=server_ms,
        adapter_id=adapter_id,
        inference_path=inference_path,
        worker_id=worker_id,
        ok=status == 200 and not err,
        error=err,
    )


def _one_tag(base_url: str, text: str, adapter_id: str, threshold: float, timeout_sec: float) -> Sample:
    q = urllib.parse.quote(text)
    url = (
        f"{base_url.rstrip('/')}/tag"
        f"?q={q}&adapter={urllib.parse.quote(adapter_id)}&threshold={threshold}"
    )
    start = time.perf_counter()
    status = 0
    err = ""
    inference_path = ""
    server_ms: float | None = None
    try:
        with urllib.request.urlopen(url, timeout=timeout_sec) as resp:
            status = int(resp.status)
            data = json.loads(resp.read().decode("utf-8"))
            diag = data.get("diagnostics") or {}
            inference_path = str(diag.get("inference_path", ""))
            if "executionTime" in diag:
                server_ms = float(diag["executionTime"])
    except urllib.error.HTTPError as e:
        status = int(e.code)
        err = e.read().decode("utf-8", errors="replace")[:500]
    except Exception as e:  # noqa: BLE001
        err = str(e)
    wall_ms = (time.perf_counter() - start) * 1000.0
    return Sample(
        status=status,
        wall_latency_ms=wall_ms,
        server_latency_ms=server_ms,
        adapter_id=adapter_id,
        inference_path=inference_path,
        ok=status == 200 and not err,
        error=err,
    )


def _run_phase(
    *,
    phase_name: str,
    n_requests: int,
    concurrency: int,
    base_url: str,
    endpoint: str,
    timeout_sec: float,
    adapters: list[str],
    texts: list[str],
    threshold: float,
    rnd: random.Random,
) -> tuple[list[Sample], float]:
    plan = [(rnd.choice(adapters), rnd.choice(texts)) for _ in range(n_requests)]
    fn = _one_ner if endpoint == "ner" else _one_tag
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(
            pool.map(lambda pair: fn(base_url, pair[1], pair[0], threshold, timeout_sec), plan)
        )
    elapsed = time.perf_counter() - t0
    print(f"{phase_name}: {n_requests} requests in {elapsed:.2f}s")
    return results, elapsed


def _summarize(samples: list[Sample], elapsed_sec: float) -> dict:
    wall = [s.wall_latency_ms for s in samples]
    server = [s.server_latency_ms for s in samples if s.server_latency_ms is not None]
    by_adapter: dict[str, list[float]] = defaultdict(list)
    by_path: dict[str, list[float]] = defaultdict(list)
    by_worker: dict[str, list[float]] = defaultdict(list)
    for s in samples:
        by_adapter[s.adapter_id].append(s.wall_latency_ms)
        if s.inference_path:
            by_path[s.inference_path].append(s.wall_latency_ms)
        if s.worker_id is not None:
            by_worker[str(s.worker_id)].append(s.wall_latency_ms)

    failed = [s for s in samples if not s.ok]
    return {
        "requests": len(samples),
        "elapsed_sec": elapsed_sec,
        "rps": len(samples) / elapsed_sec if elapsed_sec > 0 else 0.0,
        "status_counts": dict(sorted(Counter(s.status for s in samples).items())),
        "ok_count": len(samples) - len(failed),
        "failed_count": len(failed),
        "wall_latency_ms": _latency_stats(wall),
        "server_latency_ms": _latency_stats(server),
        "by_adapter_wall_ms": {k: _latency_stats(v) for k, v in sorted(by_adapter.items())},
        "by_inference_path_wall_ms": {k: _latency_stats(v) for k, v in sorted(by_path.items())},
        "by_worker_wall_ms": {k: _latency_stats(v) for k, v in sorted(by_worker.items())},
    }


def main() -> int:
    args = _parse_args()
    if args.requests <= 0 or args.concurrency <= 0:
        print("--requests and --concurrency must be > 0", file=sys.stderr)
        return 2

    adapters = _adapter_names(args)
    texts = _load_texts(args)
    rnd = random.Random(args.seed)

    print(f"base_url={args.base_url} endpoint={args.endpoint}")
    print(f"adapters={adapters}")
    print(f"concurrency={args.concurrency} requests={args.requests} warmup={args.warmup}")

    health_before = _fetch_health(args.base_url, args.timeout_sec)
    print(f"health_before: status={health_before.status}")

    if args.warmup > 0:
        _run_phase(
            phase_name="warmup",
            n_requests=args.warmup,
            concurrency=min(args.concurrency, args.warmup),
            base_url=args.base_url,
            endpoint=args.endpoint,
            timeout_sec=args.timeout_sec,
            adapters=adapters,
            texts=texts,
            threshold=args.threshold,
            rnd=rnd,
        )

    monitor = None
    if args.monitor_resources:
        from benchmark_resource_monitor import BackgroundResourceMonitor  # noqa: PLC0415

        monitor = BackgroundResourceMonitor(interval_sec=args.sample_interval, gpu_index=args.gpu_index)
        monitor.start()

    samples, elapsed = _run_phase(
        phase_name="measure",
        n_requests=args.requests,
        concurrency=args.concurrency,
        base_url=args.base_url,
        endpoint=args.endpoint,
        timeout_sec=args.timeout_sec,
        adapters=adapters,
        texts=texts,
        threshold=args.threshold,
        rnd=rnd,
    )

    resource_summary = monitor.stop() if monitor else None
    health_after = _fetch_health(args.base_url, args.timeout_sec)

    report = {
        "base_url": args.base_url,
        "endpoint": args.endpoint,
        "adapters": adapters,
        "threshold": args.threshold,
        "concurrency": args.concurrency,
        "health_before": health_before.body,
        "health_after": health_after.body,
        "measure": _summarize(samples, elapsed),
    }
    if resource_summary is not None:
        report["client_resources_during_measure"] = resource_summary.to_dict()

    print("\n=== GPU pool benchmark ===")
    print(json.dumps(report, indent=2))

    if args.json_out:
        payload = {"report": report, "samples": [asdict(s) for s in samples]}
        args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved JSON to {args.json_out}")

    return 1 if report["measure"]["failed_count"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
