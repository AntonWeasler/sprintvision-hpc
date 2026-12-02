"""Runtime inspection and lightweight resource telemetry for SprintVision HPC.

The module reads Linux cgroup v2/v1 values when available (Docker), and falls
back to psutil/OS information. It deliberately labels host and container values
separately to avoid presenting host capacity as the container's resource limit.
"""
from __future__ import annotations

import os
import platform
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _read_text(path: str) -> str | None:
    try:
        return Path(path).read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError):
        return None


def _int_or_none(value: str | None) -> int | None:
    if value is None or value in {"", "max"}:
        return None
    try:
        return int(value)
    except ValueError:
        return None


def _cgroup_v2() -> dict[str, Any]:
    cpu_max = _read_text("/sys/fs/cgroup/cpu.max")
    memory_limit_raw = _read_text("/sys/fs/cgroup/memory.max")
    memory_current_raw = _read_text("/sys/fs/cgroup/memory.current")
    memory_peak_raw = _read_text("/sys/fs/cgroup/memory.peak")
    cpu_stat_raw = _read_text("/sys/fs/cgroup/cpu.stat")
    quota_cpus = None
    if cpu_max:
        parts = cpu_max.split()
        if len(parts) == 2 and parts[0] != "max":
            try:
                quota_cpus = int(parts[0]) / int(parts[1])
            except (ValueError, ZeroDivisionError):
                quota_cpus = None
    cpu_usage_usec = None
    if cpu_stat_raw:
        for line in cpu_stat_raw.splitlines():
            fields = line.split()
            if len(fields) == 2 and fields[0] == "usage_usec":
                cpu_usage_usec = _int_or_none(fields[1])
                break
    memory_limit = _int_or_none(memory_limit_raw)
    return {
        "source": "cgroup v2" if any(x is not None for x in (cpu_max, memory_limit_raw, memory_current_raw)) else None,
        "cpu_quota_cores": quota_cpus,
        "cpu_usage_usec": cpu_usage_usec,
        "memory_limit_bytes": memory_limit,
        "memory_current_bytes": _int_or_none(memory_current_raw),
        "memory_peak_bytes": _int_or_none(memory_peak_raw),
    }


def _cgroup_v1() -> dict[str, Any]:
    quota = _int_or_none(_read_text("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"))
    period = _int_or_none(_read_text("/sys/fs/cgroup/cpu/cpu.cfs_period_us"))
    quota_cpus = quota / period if quota and period and quota > 0 and period > 0 else None
    limit = _int_or_none(_read_text("/sys/fs/cgroup/memory/memory.limit_in_bytes"))
    current = _int_or_none(_read_text("/sys/fs/cgroup/memory/memory.usage_in_bytes"))
    usage = _int_or_none(_read_text("/sys/fs/cgroup/cpuacct/cpuacct.usage"))
    return {
        "source": "cgroup v1" if any(x is not None for x in (quota_cpus, limit, current)) else None,
        "cpu_quota_cores": quota_cpus,
        "cpu_usage_usec": usage / 1000 if usage is not None else None,
        "memory_limit_bytes": limit,
        "memory_current_bytes": current,
        "memory_peak_bytes": None,
    }


def get_runtime_telemetry() -> dict[str, Any]:
    """Return a point-in-time resource view; unavailable values remain null."""
    try:
        import psutil  # type: ignore
        process = psutil.Process()
        process_rss = int(process.memory_info().rss)
        host_ram_total = int(psutil.virtual_memory().total)
        host_ram_available = int(psutil.virtual_memory().available)
        host_cpu_logical = psutil.cpu_count(logical=True)
    except Exception:
        process_rss = host_ram_total = host_ram_available = None
        host_cpu_logical = os.cpu_count()

    cg = _cgroup_v2()
    if cg.get("source") is None:
        cg = _cgroup_v1()

    allowed_cpus = None
    try:
        allowed_cpus = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        allowed_cpus = os.cpu_count()

    return {
        "captured_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "host_logical_cpus_visible": host_cpu_logical,
        "process_allowed_cpus": allowed_cpus,
        "container_cpu_quota_cores": cg.get("cpu_quota_cores"),
        "container_memory_limit_bytes": cg.get("memory_limit_bytes"),
        "container_memory_current_bytes": cg.get("memory_current_bytes"),
        "container_memory_peak_bytes": cg.get("memory_peak_bytes"),
        "streamlit_process_rss_bytes": process_rss,
        "host_memory_total_bytes": host_ram_total,
        "host_memory_available_bytes": host_ram_available,
        "cgroup_source": cg.get("source"),
    }


class ResourceSampler:
    """Sample cgroup memory/CPU during a benchmark; no third-party dependency."""
    def __init__(self, interval_seconds: float = 0.25) -> None:
        self.interval = max(0.1, float(interval_seconds))
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._samples: list[dict[str, Any]] = []
        self._start = 0.0

    def _sample(self) -> dict[str, Any]:
        current = get_runtime_telemetry()
        return {
            "elapsed_seconds": time.perf_counter() - self._start,
            "memory_current_bytes": current.get("container_memory_current_bytes"),
            "memory_peak_bytes": current.get("container_memory_peak_bytes"),
            "cpu_usage_usec": _cgroup_v2().get("cpu_usage_usec") or _cgroup_v1().get("cpu_usage_usec"),
        }

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._samples.append(self._sample())
            self._stop.wait(self.interval)
        self._samples.append(self._sample())

    def start(self) -> None:
        self._start = time.perf_counter()
        self._samples = []
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="hpc-resource-sampler", daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        telemetry = get_runtime_telemetry()
        currents = [s["memory_current_bytes"] for s in self._samples if isinstance(s.get("memory_current_bytes"), int)]
        reported_peaks = [s["memory_peak_bytes"] for s in self._samples if isinstance(s.get("memory_peak_bytes"), int)]
        cpu_points = [s for s in self._samples if isinstance(s.get("cpu_usage_usec"), int)]
        cpu_percentages: list[float] = []
        quota = telemetry.get("container_cpu_quota_cores") or telemetry.get("process_allowed_cpus") or os.cpu_count() or 1
        for previous, current in zip(cpu_points, cpu_points[1:]):
            elapsed = float(current["elapsed_seconds"]) - float(previous["elapsed_seconds"])
            delta_usec = int(current["cpu_usage_usec"]) - int(previous["cpu_usage_usec"])
            if elapsed > 0 and delta_usec >= 0:
                cpu_percentages.append((delta_usec / 1_000_000 / elapsed / float(quota)) * 100.0)
        telemetry["benchmark_monitoring"] = {
            "sample_interval_seconds": self.interval,
            "sample_count": len(self._samples),
            "sampled_memory_current_max_bytes": max(currents) if currents else None,
            "cgroup_memory_peak_bytes_seen": max(reported_peaks) if reported_peaks else telemetry.get("container_memory_peak_bytes"),
            "average_cpu_percent_of_quota": sum(cpu_percentages) / len(cpu_percentages) if cpu_percentages else None,
            "max_cpu_percent_of_quota": max(cpu_percentages) if cpu_percentages else None,
            "cpu_percent_note": "100% means the full configured container CPU quota; >100% can occur when normalization is unavailable or multiple cores are used, depending on cgroup quota.",
        }
        telemetry["resource_samples"] = self._samples
        return telemetry


def bytes_to_gib(value: int | None) -> str:
    if value is None:
        return "Not available"
    return f"{value / (1024 ** 3):.2f} GiB"


def build_hpc_report_markdown(runtime: dict[str, Any] | None = None, benchmark: dict[str, Any] | None = None) -> str:
    """Build a factual six-step report; never fabricate benchmark values."""
    runtime = runtime or get_runtime_telemetry()
    benchmark = benchmark or {}
    extraction = benchmark.get("extraction") or {}
    monitoring = (benchmark.get("system_telemetry") or {}).get("benchmark_monitoring") or {}
    avg_cpu_text = (
        f"{monitoring['average_cpu_percent_of_quota']:.1f}%"
        if isinstance(monitoring.get("average_cpu_percent_of_quota"), (int, float))
        else "Not captured"
    )
    peak_cpu_text = (
        f"{monitoring['max_cpu_percent_of_quota']:.1f}%"
        if isinstance(monitoring.get("max_cpu_percent_of_quota"), (int, float))
        else "Not captured"
    )
    lines = [
        "# SprintVision HPC — Integrated System Design Report",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        "",
        "## 1. Characterize the workload",
        "- Workload: AI human-pose inference over sampled sprint-video frames.",
        "- Parallelism: data parallel; each sampled frame is an independent inference input.",
        "- Communication: low between workers; each worker returns pose/keypoint records.",
        "- Access pattern: sequential video decode, JPEG frame files, independent frame reads, result aggregation.",
        f"- Input video: {benchmark.get('uploaded_filename', 'Not run yet')}.",
        f"- Sampled frames: {extraction.get('sampled_frames', 'Not measured')}.",
        f"- Source dimensions: {extraction.get('width', '—')} × {extraction.get('height', '—')}.",
        f"- Source FPS: {benchmark.get('fps', 'Not measured')}.",
        f"- Input SHA-256: {benchmark.get('input_video_sha256', 'Not recorded')}.",
        f"- Sampled JPEG data: {bytes_to_gib(extraction.get('sampled_jpeg_bytes'))} (GiB; use app table for MiB-scale detail).",
        "- Model copies: one model instance per worker process; RAM grows with worker count.",
        "",
        "## 2. Translate workload into requirements",
        "- CPU: multicore CPU; test 1, 2 and 4 worker processes, then test 8 only if memory headroom remains.",
        "- RAM: measure container peak memory because each process holds its own model copy; do not extrapolate from host RAM alone.",
        "- GPU: not required for the CPU-only experiment; GPU comparison is a separate future experiment.",
        "- Storage: source video, sampled JPEG frames, model cache, temporary annotated frames, and exported MP4/CSV files.",
        "- Network: no worker-to-worker network communication; internet is needed initially only to fetch model weights if not cached.",
        "- Correctness: same input frames and inference settings across worker counts; expected output frame count and keypoint records checked.",
        "- Performance target: empirical—identify the fastest worker count without exceeding the configured container memory budget.",
        "",
        "## 3. Select the architecture",
        "- Selected: one shared-memory Docker node using CPU process-level parallelism.",
        "- Reason: the current frame workload is embarrassingly parallel and has low communication demand; one node is sufficient for the course-scale dataset.",
        "- Not selected initially: distributed cluster, because deployment and data-transfer overhead are not justified by the current workload size.",
        "- GPU/hybrid: reserved for a separate controlled comparison after the CPU baseline is established.",
        "",
        "## 4. Programming model and software environment",
        "- Python ProcessPoolExecutor with the spawn start method; one independent model instance per process.",
        "- PyTorch CPU inference; one PyTorch intra-op thread per worker to reduce oversubscription.",
        "- Ultralytics YOLO26n-Pose; OpenCV for frame handling; Streamlit for the UI; Docker Compose for deployment.",
        f"- Python runtime: {runtime.get('python', 'Not available')}.",
        f"- Platform: {runtime.get('platform', 'Not available')}.",
        "",
        "## 5. Benchmark and profile",
        "- Baseline: one worker; comparison: two and four workers (optional eight-worker stress test).",
        "- Controls: same sampled frames, model, image size, confidence, and repeat count.",
        "- Report: median inference seconds, throughput, speedup, and parallel efficiency.",
        "- Timing includes process task dispatch, inference and result collection; excludes video decode, model loading, warm-up and preview drawing.",
        f"- Benchmark results: {'available below' if benchmark.get('metrics') else 'not collected yet; do not claim performance results'}.",
        "",
        "## 6. Operate and improve",
        "- Docker Compose service with health check, restart policy, persistent model-cache volume, localhost-only port mapping, CPU/RAM/pid limits.",
        "- Monitor live resource use using Docker Desktop or `docker stats sprintvision-hpc`.",
        "- Logs: `docker compose logs -f sprintvision`; stop without deleting model cache: `docker compose down`.",
        "- Improvement loop: repeat benchmarks after a meaningful change; preserve the input/settings/worker-count manifest with each result.",
        "",
        "## Runtime resource snapshot",
        f"- Container CPU quota: {runtime.get('container_cpu_quota_cores') or 'Not reported'} cores.",
        f"- Container memory limit: {bytes_to_gib(runtime.get('container_memory_limit_bytes'))}.",
        f"- Container memory current: {bytes_to_gib(runtime.get('container_memory_current_bytes'))}.",
        f"- Streamlit process RSS: {bytes_to_gib(runtime.get('streamlit_process_rss_bytes'))}.",
        f"- Benchmark-sweep sampled RAM high-water mark: {bytes_to_gib(monitoring.get('sampled_memory_current_max_bytes'))}.",
        f"- Average CPU / container quota during sweep: {avg_cpu_text}.",
        f"- Peak CPU / container quota during sweep: {peak_cpu_text}.",
        "",
        "## Evidence status",
        "- Code configuration and system architecture are documented in this report.",
        "- Actual benchmark numbers and deployment verification must be collected on the target Windows/Docker machine.",
        "- No speedup, CPU-use percentage, or peak-memory result is invented in this report.",
        "",
    ]
    if benchmark.get("metrics"):
        lines += ["### Measured benchmark results", "", "| Workers | Median seconds | FPS | Speedup | Efficiency (%) |", "|---:|---:|---:|---:|---:|"]
        for row in benchmark["metrics"]:
            lines.append(
                f"| {row.get('workers')} | {row.get('median_seconds', 0):.3f} | "
                f"{row.get('throughput_fps', 0):.2f} | {row.get('speedup', 0):.2f} | "
                f"{row.get('parallel_efficiency_pct', 0):.1f} |"
            )
    return "\n".join(lines)
