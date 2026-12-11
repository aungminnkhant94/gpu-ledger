"""Zero-dependency Linux cgroup-to-GPU attribution collector.

Derived from a production shared-GPU research cluster monitor (NVIDIA A100 80GB
+ dual RTX A6000). Polls ``nvidia-smi`` and maps compute PIDs to Docker
containers via ``/proc/<pid>/cgroup`` (v1 and v2) with no Docker daemon socket
access, no listening ports, and fail-closed telemetry markers.
"""

from __future__ import annotations

import csv
import errno
import hashlib
import hmac
import os
import re
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, Sequence, TextIO

# Matches both cgroup v1 (/docker/<64hex>) and cgroup v2 (docker-<64hex>.scope),
# plus containerd/cri-containerd scopes for Kubernetes/containerd hosts.
CONTAINER_ID_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"docker[-/]([0-9a-f]{64})"),
    re.compile(r"cri-containerd[-:]([0-9a-f]{64})"),
    re.compile(r"libpod[-/]([0-9a-f]{64})"),
)

CSV_GPU_HEADER = [
    "timestamp",
    "gpu_index",
    "gpu_uuid",
    "gpu_model",
    "util_pct",
    "mem_used_mib",
    "mem_total_mib",
    "temp_c",
    "power_w",
]

CSV_CONTAINER_HEADER = [
    "timestamp",
    "workload_alias",
    "gpu_index",
    "gpu_uuid",
    "gpu_model",
    "vram_mib",
    "process_count",
]

CSV_HEARTBEAT_HEADER = [
    "timestamp",
    "poll_status",
    "gpu_count",
    "active_container_gpu_pairs",
    "active_gpu_processes",
    "error_reason",
]


@dataclass(frozen=True)
class GPUDevice:
    index: str
    uuid: str
    model: str


@dataclass(frozen=True)
class ComputeProcess:
    pid: int
    gpu_uuid: str
    vram_mib: float


@dataclass(frozen=True)
class PollResult:
    timestamp: str
    poll_status: str  # "ok" | "partial_error" | "error"
    gpu_rows: list[list[object]]
    container_rows: list[list[object]]
    heartbeat_row: list[object]
    error_reason: str = ""


def parse_container_id(cgroup_text: str) -> str | None:
    """Extract a 64-hex container ID from Linux /proc/<pid>/cgroup text."""
    for pattern in CONTAINER_ID_PATTERNS:
        match = pattern.search(cgroup_text)
        if match:
            return match.group(1)
    return None


def read_pid_container(pid: int, proc_root: Path = Path("/proc")) -> str | None:
    """Read /proc/<pid>/cgroup and return the full 64-char container ID, or None."""
    cgroup_path = proc_root / str(pid) / "cgroup"
    try:
        return parse_container_id(cgroup_path.read_text(encoding="utf-8", errors="replace"))
    except OSError:
        return None


def pseudonymize_container(container_id: str | None, salt: str, prefix: str = "W") -> str:
    """Map a raw container ID deterministically to a non-reversible alias.

    Preserves continuity across days/months without exposing usernames or raw
    Docker container IDs in shared lab reports.
    """
    if not container_id or container_id == "host":
        return "HOST-PROC"
    digest = hmac.new(
        salt.encode("utf-8"),
        container_id.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()[:6].upper()
    return f"{prefix}-{digest}"


def check_disk_guard(path: Path, min_free_mb: int = 5000) -> bool:
    """Return True if target filesystem has strictly more than min_free_mb free."""
    check_path = path if path.exists() else path.parent
    while not check_path.exists() and check_path != check_path.parent:
        check_path = check_path.parent
    usage = shutil.disk_usage(check_path)
    return usage.free > min_free_mb * 1024 * 1024


def default_run_nvidia_smi(args: Sequence[str], timeout_sec: int = 25) -> str:
    """Execute nvidia-smi read-only query with a hard timeout."""
    proc = subprocess.run(
        ["nvidia-smi", *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout_sec,
        check=False,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip()[:200]
        raise RuntimeError(f"nvidia-smi exited with code {proc.returncode}: {err}")
    return proc.stdout


def parse_gpu_inventory(raw_csv: str) -> list[GPUDevice]:
    devices: list[GPUDevice] = []
    for line in raw_csv.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3 and parts[0]:
            devices.append(GPUDevice(index=parts[0], uuid=parts[1], model=parts[2]))
    return devices


def parse_gpu_status(raw_csv: str, name_by_uuid: dict[str, str], ts: str) -> list[list[object]]:
    rows: list[list[object]] = []
    for line in raw_csv.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 7 and parts[0]:
            idx, uuid = parts[0], parts[1]
            rows.append([
                ts,
                idx,
                uuid,
                name_by_uuid.get(uuid, "Unknown GPU"),
                _safe_float(parts[2]),
                _safe_float(parts[3]),
                _safe_float(parts[4]),
                _safe_float(parts[5]),
                _safe_float(parts[6]),
            ])
    return rows


def parse_compute_apps(raw_csv: str) -> list[ComputeProcess]:
    apps: list[ComputeProcess] = []
    for line in raw_csv.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3 and parts[0].isdigit():
            vram = _safe_float(parts[2])
            apps.append(ComputeProcess(pid=int(parts[0]), gpu_uuid=parts[1], vram_mib=vram if vram is not None else 0.0))
    return apps


def _safe_float(val: str) -> float | None:
    cleaned = val.strip()
    if not cleaned or cleaned.upper() in {"N/A", "[N/A]", "NONE", "[NOT SUPPORTED]"}:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def append_csv_rows(path: Path, header: Sequence[str], rows: Iterable[Sequence[object]]) -> None:
    rows_list = list(rows)
    if not rows_list:
        return
    exists = path.exists() and path.stat().st_size > 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        if not exists:
            writer.writerow(header)
        writer.writerows(rows_list)


def poll_once(
    *,
    salt: str = "gpu-ledger-local-salt",
    smi_runner: Callable[[Sequence[str], int], str] = default_run_nvidia_smi,
    pid_resolver: Callable[[int], str | None] = read_pid_container,
    timeout_sec: int = 25,
    timestamp: str | None = None,
) -> PollResult:
    """Take one fail-closed attribution sample.

    Key evidence invariant: a failing ``nvidia-smi`` query NEVER produces a
    synthetic ``0`` active-process heartbeat. Instead it writes
    ``poll_status="error"`` (or ``"partial_error"``) and ``-1`` counts so
    downstream analytics separate missing telemetry from true idle periods.
    """
    ts = timestamp or datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")

    try:
        inv_out = smi_runner(["--query-gpu=index,uuid,name", "--format=csv,noheader"], timeout_sec)
        devices = parse_gpu_inventory(inv_out)
        if not devices:
            raise RuntimeError("nvidia-smi returned zero GPU devices")
        idx_by_uuid = {d.uuid: d.index for d in devices}
        name_by_uuid = {d.uuid: d.model for d in devices}

        status_cols = "index,uuid,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw"
        status_out = smi_runner([f"--query-gpu={status_cols}", "--format=csv,noheader,nounits"], timeout_sec)
        gpu_rows = parse_gpu_status(status_out, name_by_uuid, ts)
    except Exception as exc:
        reason = f"gpu_query_failed: {exc}"[:240]
        return PollResult(
            timestamp=ts,
            poll_status="error",
            gpu_rows=[],
            container_rows=[],
            heartbeat_row=[ts, "error", 0, -1, -1, reason],
            error_reason=reason,
        )

    try:
        apps_out = smi_runner(
            ["--query-compute-apps=pid,gpu_uuid,used_gpu_memory", "--format=csv,noheader,nounits"],
            timeout_sec,
        )
        apps = parse_compute_apps(apps_out)
    except Exception as exc:
        reason = f"compute_apps_query_failed: {exc}"[:240]
        return PollResult(
            timestamp=ts,
            poll_status="partial_error",
            gpu_rows=gpu_rows,
            container_rows=[],
            heartbeat_row=[ts, "partial_error", len(devices), -1, -1, reason],
            error_reason=reason,
        )

    agg: dict[tuple[str, str], dict[str, float]] = defaultdict(lambda: {"vram": 0.0, "procs": 0})
    for proc in apps:
        raw_cid = pid_resolver(proc.pid)
        alias = pseudonymize_container(raw_cid, salt=salt)
        agg[(alias, proc.gpu_uuid)]["vram"] += proc.vram_mib
        agg[(alias, proc.gpu_uuid)]["procs"] += 1

    container_rows: list[list[object]] = [
        [
            ts,
            alias,
            idx_by_uuid.get(guuid, "?"),
            guuid,
            name_by_uuid.get(guuid, "Unknown GPU"),
            round(stats["vram"], 1),
            int(stats["procs"]),
        ]
        for (alias, guuid), stats in sorted(agg.items())
    ]
    hb_row: list[object] = [ts, "ok", len(devices), len(agg), len(apps), ""]
    return PollResult(
        timestamp=ts,
        poll_status="ok",
        gpu_rows=gpu_rows,
        container_rows=container_rows,
        heartbeat_row=hb_row,
    )


class LowDiskSpaceError(RuntimeError):
    """Raised when the target filesystem falls below the configured free-space guard."""


def write_poll_result(
    result: PollResult,
    out_dir: Path,
    *,
    min_free_mb: int = 5000,
    disk_checker: Callable[[Path, int], bool] = check_disk_guard,
) -> None:
    """Persist one poll result into daily CSVs, enforcing the disk-space guard."""
    if not disk_checker(out_dir, min_free_mb):
        raise LowDiskSpaceError(f"Disk space below {min_free_mb} MiB guard; refusing to write telemetry.")
    day = result.timestamp[:10]
    append_csv_rows(out_dir / f"gpu_status_{day}.csv", CSV_GPU_HEADER, result.gpu_rows)
    append_csv_rows(out_dir / f"container_gpu_{day}.csv", CSV_CONTAINER_HEADER, result.container_rows)
    append_csv_rows(out_dir / f"heartbeat_{day}.csv", CSV_HEARTBEAT_HEADER, [result.heartbeat_row])


def run_daemon(
    out_dir: Path,
    *,
    interval_sec: int = 60,
    timeout_sec: int = 25,
    salt: str = "gpu-ledger-local-salt",
    min_free_mb: int = 5000,
    max_iterations: int | None = None,
    poll_fn: Callable[..., PollResult] = poll_once,
    disk_checker: Callable[[Path, int], bool] = check_disk_guard,
    sleep_fn: Callable[[float], None] = time.sleep,
    err_stream: TextIO | None = None,
) -> None:
    """Run the collector continuously (intended for systemd)."""
    stream = err_stream if err_stream is not None else sys.stderr
    iterations = 0
    while max_iterations is None or iterations < max_iterations:
        started = time.monotonic()
        result = poll_fn(salt=salt, timeout_sec=timeout_sec)
        try:
            write_poll_result(result, out_dir, min_free_mb=min_free_mb, disk_checker=disk_checker)
        except LowDiskSpaceError as exc:
            # Never touch the guarded filesystem when free space is below the threshold.
            stream.write(f"{result.timestamp} write_skipped_low_disk: {exc}\n")
            stream.flush()
        except Exception as exc:
            is_enospc = isinstance(exc, OSError) and exc.errno == errno.ENOSPC
            if is_enospc or not disk_checker(out_dir, min_free_mb):
                stream.write(f"{result.timestamp} write_failed_no_space: {exc}\n")
                stream.flush()
            else:
                try:
                    out_dir.mkdir(parents=True, exist_ok=True)
                    with (out_dir / "errors.log").open("a", encoding="utf-8") as handle:
                        handle.write(f"{result.timestamp} write_failed: {exc}\n")
                except OSError as log_exc:
                    stream.write(f"{result.timestamp} write_failed: {exc} (errors.log unavailable: {log_exc})\n")
                    stream.flush()
        iterations += 1
        if max_iterations is not None and iterations >= max_iterations:
            break
        elapsed = time.monotonic() - started
        sleep_fn(max(1.0, interval_sec - elapsed))
