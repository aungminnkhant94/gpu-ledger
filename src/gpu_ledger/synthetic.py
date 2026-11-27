"""Deterministic 14-day synthetic multi-GPU cluster telemetry generator.

Models a realistic shared research GPU server (1x NVIDIA A100-SXM4-80GB +
2x NVIDIA RTX A6000 48GB) with realistic failure modes deliberately injected so
hiring engineers and platform teams can verify ``gpu-ledger`` without needing
access to private lab telemetry:

1. Legitimate multi-GPU deep-learning training runs (high util + high VRAM).
2. Zombie "idle-parked" Jupyter/interactive containers holding 22-48 GiB VRAM
   for hours at <3% GPU compute utilization.
3. A 6-hour collector outage window (missing heartbeats).
4. 18 intermittent ``nvidia-smi`` timeout/poll failures recorded fail-closed
   (``poll_status="error"`` / ``"partial_error"`` with ``-1`` counts).
"""

from __future__ import annotations

import math
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

from gpu_ledger.collector import (
    CSV_CONTAINER_HEADER,
    CSV_GPU_HEADER,
    CSV_HEARTBEAT_HEADER,
    append_csv_rows,
    pseudonymize_container,
)

DEMO_SALT = "gpu-ledger-demo-cluster-2026"

DEMO_GPUS = [
    ("0", "GPU-a100-0000-demo", "NVIDIA A100-SXM4-80GB", 81920.0, 400.0),
    ("1", "GPU-a6000-0001-demo", "NVIDIA RTX A6000", 49140.0, 300.0),
    ("2", "GPU-a6000-0002-demo", "NVIDIA RTX A6000", 49140.0, 300.0),
]


def generate_demo_dataset(out_dir: Path, *, days: int = 14, step_minutes: int = 5, seed: int = 42) -> dict[str, object]:
    """Write a deterministic multi-day synthetic telemetry dataset to ``out_dir``."""
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    for existing in out_dir.glob("*.csv"):
        existing.unlink()

    tz = timezone(timedelta(hours=8))
    start_dt = datetime(2026, 11, 1, 0, 0, tzinfo=tz)
    total_steps = (days * 24 * 60) // step_minutes

    # Six pseudonymized synthetic workloads (raw hex IDs are synthetic constants).
    workloads = {
        "nnunet_train": pseudonymize_container("a" * 64, DEMO_SALT),
        "llm_finetune": pseudonymize_container("b" * 64, DEMO_SALT),
        "jupyter_zombie_a": pseudonymize_container("c" * 64, DEMO_SALT),
        "jupyter_zombie_b": pseudonymize_container("d" * 64, DEMO_SALT),
        "eval_sweep": pseudonymize_container("e" * 64, DEMO_SALT),
        "inference_dev": pseudonymize_container("f" * 64, DEMO_SALT),
    }

    # Inject a realistic 6-hour outage on Day 5 (02:00 - 07:55) -> steps 1176..1247
    outage_start = start_dt + timedelta(days=4, hours=2)
    outage_end = outage_start + timedelta(hours=6)

    # Inject 18 deterministic nvidia-smi failure steps outside the outage window
    outage_steps = {
        s for s in range(total_steps)
        if outage_start <= (start_dt + timedelta(minutes=s * step_minutes)) < outage_end
    }
    non_outage = [s for s in range(total_steps) if s not in outage_steps]
    error_steps = {non_outage[137 + i * 211] for i in range(12)}
    partial_error_steps = {non_outage[250 + i * 503] for i in range(6) if non_outage[250 + i * 503] not in error_steps}

    gpu_by_day: dict[str, list[list[object]]] = {}
    cont_by_day: dict[str, list[list[object]]] = {}
    hb_by_day: dict[str, list[list[object]]] = {}

    injected_outage_samples = 0
    injected_error_samples = 0
    injected_partial_samples = 0

    for step in range(total_steps):
        dt = start_dt + timedelta(minutes=step * step_minutes)
        if outage_start <= dt < outage_end:
            injected_outage_samples += 1
            continue

        day = dt.strftime("%Y-%m-%d")
        ts = dt.isoformat(timespec="seconds")
        hour = dt.hour
        dow = dt.weekday()

        if step in error_steps:
            injected_error_samples += 1
            hb_by_day.setdefault(day, []).append(
                [ts, "error", 0, -1, -1, "gpu_query_failed: nvidia-smi timed out after 25s"]
            )
            continue

        gpu_rows: list[list[object]] = []
        cont_rows: list[list[object]] = []
        active_pairs = 0
        active_procs = 0

        for idx, uuid, model, cap_mib, max_w in DEMO_GPUS:
            util = 0.0
            vram = 280.0 + rng.uniform(0, 60)
            active_for_gpu: list[tuple[str, float, int]] = []

            if idx == "0":
                # A100: heavy real training Mon-Fri 09:00-22:00 + late-night runs on Tue/Thu
                if (dow < 5 and 9 <= hour < 22) or (dow in (1, 3) and (hour >= 22 or hour < 4)):
                    util = min(99.0, max(58.0, 84.0 + 10.0 * math.sin(step / 9.0) + rng.uniform(-7, 7)))
                    alloc = 62400.0 + rng.uniform(-1200, 1200)
                    vram = alloc
                    active_for_gpu.append((workloads["nnunet_train"], alloc, 2))
                # Zombie idle-parked Jupyter notebook left overnight on Sun/Mon/Wed (00:00-08:30)
                elif dow in (0, 2, 6) and 0 <= hour < 9:
                    util = rng.uniform(0.0, 2.2)
                    alloc = 41200.0
                    vram = alloc
                    active_for_gpu.append((workloads["jupyter_zombie_a"], alloc, 1))
                else:
                    util = rng.uniform(0.0, 1.5)

            elif idx == "1":
                # RTX A6000 #1: bursty LLM finetune daytime + frequent idle-parked notebook after 19:00
                if dow < 5 and 10 <= hour < 18:
                    util = min(98.0, max(45.0, 72.0 + rng.uniform(-12, 14)))
                    alloc = 35800.0 + rng.uniform(-900, 900)
                    vram = alloc
                    active_for_gpu.append((workloads["llm_finetune"], alloc, 1))
                elif dow < 6 and (hour >= 19 or hour < 6):
                    # Classic idle-parked container: 28 GiB pinned, 0-2% compute
                    util = rng.uniform(0.0, 2.5)
                    alloc = 28600.0
                    vram = alloc
                    active_for_gpu.append((workloads["jupyter_zombie_b"], alloc, 1))
                else:
                    util = rng.uniform(0.0, 1.2)

            else:
                # RTX A6000 #2: evaluation sweeps afternoon + lightweight dev server evenings
                if dow in (0, 2, 4, 5) and 13 <= hour < 20:
                    util = min(96.0, max(35.0, 64.0 + rng.uniform(-14, 16)))
                    alloc = 19400.0 + rng.uniform(-600, 600)
                    vram = alloc
                    active_for_gpu.append((workloads["eval_sweep"], alloc, 2))
                elif dow in (1, 3) and 14 <= hour < 23:
                    # Half active, half idle-parked dev inference container
                    if hour < 17:
                        util = rng.uniform(28.0, 52.0)
                    else:
                        util = rng.uniform(0.0, 1.8)
                    alloc = 14800.0
                    vram = alloc
                    active_for_gpu.append((workloads["inference_dev"], alloc, 1))
                else:
                    util = rng.uniform(0.0, 1.0)

            temp = 33.0 + (util / 100.0) * 41.0 + rng.uniform(-1.5, 1.5)
            power = 42.0 + (util / 100.0) * (max_w - 55.0) + (8.0 if vram > 10000 else 0.0)
            gpu_rows.append([
                ts,
                idx,
                uuid,
                model,
                round(util, 1),
                round(min(cap_mib, vram), 1),
                cap_mib,
                round(temp, 1),
                round(power, 1),
            ])

            if step not in partial_error_steps:
                for alias, alloc_mib, n_procs in active_for_gpu:
                    cont_rows.append([ts, alias, idx, uuid, model, round(alloc_mib, 1), n_procs])
                    active_pairs += 1
                    active_procs += n_procs

        gpu_by_day.setdefault(day, []).extend(gpu_rows)
        if step in partial_error_steps:
            injected_partial_samples += 1
            hb_by_day.setdefault(day, []).append(
                [ts, "partial_error", len(DEMO_GPUS), -1, -1, "compute_apps_query_failed: driver busy"]
            )
        else:
            cont_by_day.setdefault(day, []).extend(cont_rows)
            hb_by_day.setdefault(day, []).append([ts, "ok", len(DEMO_GPUS), active_pairs, active_procs, ""])

    for day in sorted(hb_by_day):
        append_csv_rows(out_dir / f"gpu_status_{day}.csv", CSV_GPU_HEADER, gpu_by_day.get(day, []))
        append_csv_rows(out_dir / f"container_gpu_{day}.csv", CSV_CONTAINER_HEADER, cont_by_day.get(day, []))
        append_csv_rows(out_dir / f"heartbeat_{day}.csv", CSV_HEARTBEAT_HEADER, hb_by_day[day])

    return {
        "days": days,
        "step_minutes": step_minutes,
        "expected_samples": total_steps,
        "injected_outage_samples": injected_outage_samples,
        "injected_error_samples": injected_error_samples,
        "injected_partial_samples": injected_partial_samples,
        "workloads": workloads,
    }
