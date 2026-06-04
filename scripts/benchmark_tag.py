#!/usr/bin/env python3
"""
Simple local benchmark for GET /tag.

Examples:
  python scripts/benchmark_tag.py --base-url http://127.0.0.1:8080 \
      --concurrency 8 --requests 400 --query "mango icecream"

  python scripts/benchmark_tag.py --base-url http://127.0.0.1:8080 \
      --concurrency 16 --requests 1000 --query-file queries.txt --json-out bench.json

  # Host RAM / GPU util during measure phase (run on same machine as the server process):
  python scripts/benchmark_tag.py --base-url http://127.0.0.1:8080 \
      --monitor-resources --monitor-pid $(pgrep -f 'gunicorn.*server:app' | head -1) \
      --json-out bench-http.json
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
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPTS_DIR.parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))


@dataclass
class Sample:
    status: int
    latency_ms: float
    ok: bool
    error: str = ""


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Benchmark nerv2 /tag endpoint.")
    p.add_argument("--base-url", default="http://127.0.0.1:8080", help="Base URL for service.")
    p.add_argument("--requests", type=int, default=300, help="Total measured requests.")
    p.add_argument("--warmup", type=int, default=20, help="Warmup requests (not measured).")
    p.add_argument("--concurrency", type=int, default=16, help="Parallel workers.")
    p.add_argument("--timeout-sec", type=float, default=5.0, help="Per-request timeout.")
    p.add_argument("--seed", type=int, default=42, help="Random seed for query sampling.")
    p.add_argument(
        "--query",
        action="append",
        dest="queries",
        help="One query value. Repeat for multiple queries.",
    )
    p.add_argument(
        "--query-file",
        type=Path,
        help="Text file with one query per line.",
    )
    p.add_argument(
        "--expected-status",
        type=int,
        action="append",
        default=[200],
        help="Expected status code (repeatable). Default: 200",
    )
    p.add_argument("--json-out", type=Path, help="Optional path to save full JSON result.")
    p.add_argument(
        "--monitor-resources",
        action="store_true",
        help="Sample host RAM and GPU (nvidia-smi) during the measure phase.",
    )
    p.add_argument(
        "--monitor-pid",
        type=int,
        default=None,
        help="Optional server PID for process RSS (pgrep gunicorn).",
    )
    p.add_argument("--gpu-index", type=int, default=0, help="GPU index for nvidia-smi.")
    p.add_argument(
        "--sample-interval",
        type=float,
        default=0.25,
        help="Resource sample interval in seconds when --monitor-resources.",
    )
    return p.parse_args()


def _load_queries(args: argparse.Namespace) -> list[str]:
    queries: list[str] = []
    if args.queries:
        queries.extend(args.queries)
    if args.query_file:
        if not args.query_file.exists():
            raise FileNotFoundError(f"query file not found: {args.query_file}")
        for line in args.query_file.read_text(encoding="utf-8").splitlines():
            q = line.strip()
            if q:
                queries.append(q)
    if not queries:
        queries = ["mango icecream", "red running shoes", "blue cotton shirt"]
    return queries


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


def _one_request(base_url: str, query: str, timeout_sec: float, expected: set[int]) -> Sample:
    encoded_q = urllib.parse.quote_plus(query)
    url = f"{base_url.rstrip('/')}/tag?q={encoded_q}"
    start = time.perf_counter()
    status = 0
    err = ""
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            status = int(resp.status)
            _ = resp.read()
    except urllib.error.HTTPError as e:
        status = int(e.code)
        _ = e.read()
    except Exception as e:  # noqa: BLE001
        err = str(e)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    ok = (status in expected) and not err
    return Sample(status=status, latency_ms=elapsed_ms, ok=ok, error=err)


def _run_phase(
    *,
    phase_name: str,
    n_requests: int,
    concurrency: int,
    base_url: str,
    timeout_sec: float,
    expected: set[int],
    queries: list[str],
    rnd: random.Random,
) -> tuple[list[Sample], float]:
    picks = [rnd.choice(queries) for _ in range(n_requests)]
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(pool.map(lambda q: _one_request(base_url, q, timeout_sec, expected), picks))
    elapsed = time.perf_counter() - t0
    print(f"{phase_name}: {n_requests} requests in {elapsed:.2f}s")
    return results, elapsed


def main() -> int:
    args = _parse_args()
    if args.requests <= 0:
        print("--requests must be > 0", file=sys.stderr)
        return 2
    if args.concurrency <= 0:
        print("--concurrency must be > 0", file=sys.stderr)
        return 2

    queries = _load_queries(args)
    expected = set(args.expected_status)
    rnd = random.Random(args.seed)

    print(f"base_url={args.base_url}")
    print(f"queries={len(queries)}")
    print(f"concurrency={args.concurrency} requests={args.requests} warmup={args.warmup}")
    print(f"expected_status={sorted(expected)}")

    if args.warmup > 0:
        _run_phase(
            phase_name="warmup",
            n_requests=args.warmup,
            concurrency=min(args.concurrency, args.warmup),
            base_url=args.base_url,
            timeout_sec=args.timeout_sec,
            expected=expected,
            queries=queries,
            rnd=rnd,
        )

    resource_summary = None
    monitor = None
    if args.monitor_resources:
        from benchmark_resource_monitor import BackgroundResourceMonitor  # noqa: PLC0415

        monitor = BackgroundResourceMonitor(
            interval_sec=args.sample_interval,
            pid=args.monitor_pid,
            gpu_index=args.gpu_index,
        )
        print(
            "resource monitor: ON (host RAM + nvidia-smi; co-locate with server or set --monitor-pid)"
        )
        monitor.start()

    samples, elapsed = _run_phase(
        phase_name="measure",
        n_requests=args.requests,
        concurrency=args.concurrency,
        base_url=args.base_url,
        timeout_sec=args.timeout_sec,
        expected=expected,
        queries=queries,
        rnd=rnd,
    )

    if monitor is not None:
        resource_summary = monitor.stop()
    lats = sorted(s.latency_ms for s in samples)
    status_counts = Counter(s.status for s in samples)
    errors = [s.error for s in samples if s.error]
    failed = [s for s in samples if not s.ok]

    report = {
        "base_url": args.base_url,
        "requests": args.requests,
        "warmup": args.warmup,
        "concurrency": args.concurrency,
        "expected_status": sorted(expected),
        "elapsed_sec": elapsed,
        "rps": args.requests / elapsed if elapsed > 0 else 0.0,
        "latency_ms": {
            "min": min(lats) if lats else float("nan"),
            "p50": _percentile(lats, 50),
            "p95": _percentile(lats, 95),
            "p99": _percentile(lats, 99),
            "max": max(lats) if lats else float("nan"),
            "mean": statistics.fmean(lats) if lats else float("nan"),
        },
        "status_counts": dict(sorted(status_counts.items())),
        "ok_count": args.requests - len(failed),
        "failed_count": len(failed),
    }
    if resource_summary is not None:
        report["resources_during_measure"] = resource_summary.to_dict()

    print("\n=== Benchmark Report ===")
    print(json.dumps(report, indent=2))
    if errors:
        unique_err = sorted(set(errors))
        print("\nerrors:")
        for e in unique_err[:10]:
            print(f"- {e}")
        if len(unique_err) > 10:
            print(f"- ... and {len(unique_err) - 10} more")

    if args.json_out:
        payload = {
            "report": report,
            "samples": [asdict(s) for s in samples],
        }
        args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved JSON to {args.json_out}")

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
