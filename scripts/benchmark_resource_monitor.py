"""
Host resource sampling for nerv2 benchmarks (stdlib + optional psutil).

Used by benchmark_tag.py (HTTP, co-located server) and benchmark_model_load.py /
benchmark_multi_model.py (in-process).

GPU metrics use `nvidia-smi` when available. RAM uses psutil if installed, else
system virtual_memory via psutil only (install: uv pip install psutil).
"""

from __future__ import annotations

import subprocess
import threading
import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ResourceSample:
    ts: float
    ram_used_mb: float | None = None
    ram_total_mb: float | None = None
    process_rss_mb: float | None = None
    gpu_index: int = 0
    gpu_util_pct: float | None = None
    vram_used_mb: float | None = None
    vram_total_mb: float | None = None


@dataclass
class ResourceSummary:
    samples: int = 0
    ram_used_mb: dict[str, float] = field(default_factory=dict)
    process_rss_mb: dict[str, float] = field(default_factory=dict)
    gpu_util_pct: dict[str, float] = field(default_factory=dict)
    vram_used_mb: dict[str, float] = field(default_factory=dict)
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "samples": self.samples,
            "ram_used_mb": self.ram_used_mb,
            "process_rss_mb": self.process_rss_mb,
            "gpu_util_pct": self.gpu_util_pct,
            "vram_used_mb": self.vram_used_mb,
            "note": self.note,
        }


def _require_psutil():
    try:
        import psutil  # noqa: PLC0415
    except ImportError as e:
        raise RuntimeError(
            "psutil is required for RAM monitoring. Install with: uv pip install psutil"
        ) from e
    return psutil


def sample_once(*, pid: int | None = None, gpu_index: int = 0) -> ResourceSample:
    psutil = _require_psutil()
    vm = psutil.virtual_memory()
    sample = ResourceSample(
        ts=time.time(),
        ram_used_mb=vm.used / (1024 * 1024),
        ram_total_mb=vm.total / (1024 * 1024),
        gpu_index=gpu_index,
    )
    if pid is not None:
        try:
            proc = psutil.Process(pid)
            sample.process_rss_mb = proc.memory_info().rss / (1024 * 1024)
        except Exception:  # noqa: BLE001
            sample.process_rss_mb = None
    gpu = _sample_nvidia_gpu(gpu_index)
    if gpu:
        sample.gpu_util_pct = gpu.get("gpu_util_pct")
        sample.vram_used_mb = gpu.get("vram_used_mb")
        sample.vram_total_mb = gpu.get("vram_total_mb")
    return sample


def _sample_nvidia_gpu(index: int = 0) -> dict[str, float] | None:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={index}",
                "--query-gpu=utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=3,
        )
        parts = [p.strip() for p in out.strip().split(",")]
        if len(parts) != 3:
            return None
        util, used, total = parts
        return {
            "gpu_util_pct": float(util),
            "vram_used_mb": float(used),
            "vram_total_mb": float(total),
        }
    except (subprocess.SubprocessError, FileNotFoundError, ValueError):
        return None


def _summarize_values(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    return {
        "min": min(values),
        "max": max(values),
        "mean": sum(values) / len(values),
    }


def summarize(samples: list[ResourceSample]) -> ResourceSummary:
    if not samples:
        return ResourceSummary(samples=0, note="no samples")

    ram = [s.ram_used_mb for s in samples if s.ram_used_mb is not None]
    rss = [s.process_rss_mb for s in samples if s.process_rss_mb is not None]
    util = [s.gpu_util_pct for s in samples if s.gpu_util_pct is not None]
    vram = [s.vram_used_mb for s in samples if s.vram_used_mb is not None]

    note_parts = []
    if not util and not vram:
        note_parts.append("no GPU samples (nvidia-smi missing or no NVIDIA GPU)")
    if not ram:
        note_parts.append("no RAM samples")

    return ResourceSummary(
        samples=len(samples),
        ram_used_mb=_summarize_values(ram),
        process_rss_mb=_summarize_values(rss),
        gpu_util_pct=_summarize_values(util),
        vram_used_mb=_summarize_values(vram),
        note="; ".join(note_parts),
    )


class BackgroundResourceMonitor:
    """Poll host (and optional PID) while a benchmark phase runs."""

    def __init__(
        self,
        *,
        interval_sec: float = 0.25,
        pid: int | None = None,
        gpu_index: int = 0,
    ):
        self.interval_sec = interval_sec
        self.pid = pid
        self.gpu_index = gpu_index
        self._samples: list[ResourceSample] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> ResourceSummary:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10)
        return summarize(self._samples)

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self._samples.append(
                    sample_once(pid=self.pid, gpu_index=self.gpu_index)
                )
            except RuntimeError:
                break
            self._stop.wait(self.interval_sec)


def current_process_rss_mb() -> float:
    psutil = _require_psutil()
    return psutil.Process().memory_info().rss / (1024 * 1024)
