"""Evidence-disciplined telemetry analyzer for gpu-ledger.

Core invariant: every expected time bucket on every GPU is assigned to one of
four mutually exclusive evidence states:

- ``COMPUTE_ACTIVE``: valid sample, compute utilization >= ``active_util_pct``.
- ``IDLE_PARKED``: valid sample, a container holds >= ``parked_vram_mib`` VRAM
  while GPU compute utilization stays below ``active_util_pct``.
- ``OBSERVED_FREE``: valid sample, compute utilization < ``active_util_pct``
  and no container is holding GPU memory above threshold.
- ``MISSING_TELEMETRY``: heartbeat absent, ``poll_status != "ok"``, or GPU
  status row missing. Never coerced to ``0%`` or counted as free capacity.

Also computes a side-by-side comparison against a naive monitor (which treats
missing/errored samples as free and ignores idle-parked VRAM) to prove the
measurement gap quantitatively.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

# Conservative cloud on-demand hourly reference rates (USD/hr) used purely to
# illustrate recoverable idle-parked compute value in reports.
DEFAULT_HOURLY_RATES_USD: dict[str, float] = {
    "A100": 1.89,
    "A6000": 0.79,
    "H100": 3.49,
    "L40": 1.14,
    "DEFAULT": 0.75,
}


@dataclass(frozen=True)
class AnalysisConfig:
    step_minutes: int = 5
    active_util_pct: float = 5.0
    parked_vram_mib: float = 1024.0


def _infer_hourly_rate(model_name: str) -> float:
    upper = model_name.upper()
    for key, rate in DEFAULT_HOURLY_RATES_USD.items():
        if key != "DEFAULT" and key in upper:
            return rate
    return DEFAULT_HOURLY_RATES_USD["DEFAULT"]


def _bucket_epoch(ts: str, step_minutes: int) -> int:
    dt = datetime.fromisoformat(ts)
    step_sec = step_minutes * 60
    return (int(dt.timestamp()) // step_sec) * step_sec


def _percentile(sorted_vals: list[float], pct: float) -> float | None:
    if not sorted_vals:
        return None
    idx = min(len(sorted_vals) - 1, max(0, int(round((len(sorted_vals) - 1) * pct))))
    return sorted_vals[idx]


def analyze_directory(data_dir: Path, config: AnalysisConfig | None = None) -> dict[str, Any]:
    """Analyze daily CSV files produced by ``gpu-ledger`` collector/synthetic."""
    cfg = config or AnalysisConfig()
    step_sec = cfg.step_minutes * 60

    hb_by_bucket: dict[int, tuple[datetime, str, dict[str, str]]] = {}
    hb_tz = None
    for path in sorted(data_dir.glob("heartbeat_*.csv")):
        with path.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                ts = row.get("timestamp", "").strip()
                if not ts:
                    continue
                dt = datetime.fromisoformat(ts)
                if hb_tz is None:
                    hb_tz = dt.tzinfo
                b = _bucket_epoch(ts, cfg.step_minutes)
                prev = hb_by_bucket.get(b)
                if prev is None or dt >= prev[0]:
                    hb_by_bucket[b] = (dt, ts, row)

    if not hb_by_bucket:
        raise ValueError(f"No heartbeat_*.csv telemetry found in {data_dir}")

    # Key GPU and container rows by exact poll timestamp so coarser analysis
    # buckets (e.g., 5-min grid over 60-sec polls) always inspect one coherent
    # snapshot instead of stacking multiple container polls into a single bucket.
    gpu_meta: dict[str, dict[str, Any]] = {}
    gpu_meta_dt: dict[str, datetime] = {}
    gpu_samples: dict[tuple[str, str], dict[str, float]] = {}
    for path in sorted(data_dir.glob("gpu_status_*.csv")):
        with path.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                ts = row.get("timestamp", "").strip()
                gidx = row.get("gpu_index", "").strip()
                if not ts or not gidx:
                    continue
                dt = datetime.fromisoformat(ts)
                cap = float(row.get("mem_total_mib") or 0.0)
                model = row.get("gpu_model", "Unknown GPU").strip()
                if gidx not in gpu_meta_dt or dt >= gpu_meta_dt[gidx]:
                    gpu_meta_dt[gidx] = dt
                    gpu_meta[gidx] = {
                        "gpu_index": gidx,
                        "gpu_uuid": row.get("gpu_uuid", "").strip(),
                        "gpu_model": model,
                        "mem_total_mib": cap,
                        "hourly_rate_usd": _infer_hourly_rate(model),
                    }
                gpu_samples[(gidx, ts)] = {
                    "util_pct": float(row["util_pct"]) if row.get("util_pct") not in ("", None) else -1.0,
                    "mem_used_mib": float(row["mem_used_mib"]) if row.get("mem_used_mib") not in ("", None) else 0.0,
                    "temp_c": float(row["temp_c"]) if row.get("temp_c") not in ("", None) else 0.0,
                    "power_w": float(row["power_w"]) if row.get("power_w") not in ("", None) else 0.0,
                }

    cont_samples: dict[tuple[str, str], dict[str, tuple[float, int]]] = defaultdict(dict)
    for path in sorted(data_dir.glob("container_gpu_*.csv")):
        with path.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                ts = row.get("timestamp", "").strip()
                gidx = row.get("gpu_index", "").strip()
                alias = (row.get("workload_alias") or row.get("container_id_short") or "UNKNOWN").strip()
                if not ts or not gidx:
                    continue
                vram = float(row.get("vram_mib") or 0.0)
                procs = int(float(row.get("process_count") or 0))
                cont_samples[(gidx, ts)][alias] = (vram, procs)

    min_bucket = min(hb_by_bucket)
    max_bucket = max(hb_by_bucket)
    all_buckets = list(range(min_bucket, max_bucket + step_sec, step_sec))
    gpu_ids = sorted(gpu_meta.keys(), key=lambda x: int(x) if x.isdigit() else x)

    total_expected = len(all_buckets)
    ok_heartbeats = 0
    error_heartbeats = 0
    partial_error_heartbeats = 0
    missing_heartbeats = 0

    for b in all_buckets:
        hb_entry = hb_by_bucket.get(b)
        if hb_entry is None:
            missing_heartbeats += 1
        else:
            st = hb_entry[2].get("poll_status", "ok")
            if st == "ok":
                ok_heartbeats += 1
            elif st == "partial_error":
                partial_error_heartbeats += 1
            else:
                error_heartbeats += 1

    hours_per_bucket = cfg.step_minutes / 60.0
    per_gpu_summary: list[dict[str, Any]] = []
    workload_stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "workload_alias": "",
            "compute_active_hours": 0.0,
            "idle_parked_hours": 0.0,
            "peak_vram_gib": 0.0,
            "gpus_touched": set(),
            "estimated_waste_usd": 0.0,
        }
    )

    # Weekly availability calendar: dow (0=Mon..6=Sun) x hour (0..23)
    # Records observed_free vs observed_total (excludes MISSING_TELEMETRY!)
    cal_observed: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])  # [free, total_ok, missing]
    daily_trend: dict[str, dict[str, float]] = defaultdict(
        lambda: {"compute_active_h": 0.0, "idle_parked_h": 0.0, "observed_free_h": 0.0, "missing_h": 0.0}
    )

    # Naive comparison accumulators
    naive_free_buckets = 0
    naive_total_buckets = 0
    ledger_free_buckets = 0
    ledger_observed_buckets = 0
    ledger_missing_buckets = 0
    ledger_idle_parked_buckets = 0
    ledger_active_buckets = 0
    total_waste_usd = 0.0

    for gidx in gpu_ids:
        meta = gpu_meta[gidx]
        cap_mib = meta["mem_total_mib"]
        rate = meta["hourly_rate_usd"]

        counts = {
            "COMPUTE_ACTIVE": 0,
            "IDLE_PARKED": 0,
            "OBSERVED_FREE": 0,
            "MISSING_TELEMETRY": 0,
        }
        vram_used_list: list[float] = []
        util_observed_list: list[float] = []
        power_list: list[float] = []
        temp_list: list[float] = []

        for b in all_buckets:
            dt = datetime.fromtimestamp(b, tz=hb_tz)
            day_str = dt.strftime("%Y-%m-%d")
            cal_key = f"{dt.weekday()}-{dt.hour}"
            hb_entry = hb_by_bucket.get(b)
            hb_ts = hb_entry[1] if hb_entry is not None else None
            hb = hb_entry[2] if hb_entry is not None else None
            sample = gpu_samples.get((gidx, hb_ts)) if hb_ts is not None else None
            proc_map = cont_samples.get((gidx, hb_ts), {}) if hb_ts is not None else {}
            procs = [(alias, vram, nprocs) for alias, (vram, nprocs) in proc_map.items()]

            naive_total_buckets += 1

            # Evidence-disciplined classification: require full "ok" heartbeat + valid GPU sample
            if hb is None or hb.get("poll_status") != "ok" or sample is None or sample["util_pct"] < 0:
                counts["MISSING_TELEMETRY"] += 1
                ledger_missing_buckets += 1
                cal_observed[cal_key][2] += 1
                daily_trend[day_str]["missing_h"] += hours_per_bucket
                # Naive monitor mistakes absent/failed sample for 0% util -> "free"
                naive_free_buckets += 1
                continue

            ledger_observed_buckets += 1
            cal_observed[cal_key][1] += 1
            util = sample["util_pct"]
            used_mib = sample["mem_used_mib"]
            vram_used_list.append(used_mib)
            util_observed_list.append(util)
            power_list.append(sample["power_w"])
            temp_list.append(sample["temp_c"])

            has_parked_container = any(v >= cfg.parked_vram_mib for _, v, _ in procs)

            if util >= cfg.active_util_pct:
                counts["COMPUTE_ACTIVE"] += 1
                ledger_active_buckets += 1
                daily_trend[day_str]["compute_active_h"] += hours_per_bucket
                for alias, vram_mib, _ in procs:
                    ws = workload_stats[alias]
                    ws["workload_alias"] = alias
                    ws["compute_active_hours"] += hours_per_bucket
                    ws["peak_vram_gib"] = max(ws["peak_vram_gib"], round(vram_mib / 1024.0, 1))
                    ws["gpus_touched"].add(gidx)
            elif has_parked_container or used_mib >= cfg.parked_vram_mib:
                counts["IDLE_PARKED"] += 1
                ledger_idle_parked_buckets += 1
                daily_trend[day_str]["idle_parked_h"] += hours_per_bucket
                bucket_waste_usd = hours_per_bucket * rate
                total_waste_usd += bucket_waste_usd
                # Naive util-only monitor sees util < 5% and calls the GPU "free"!
                naive_free_buckets += 1
                parked_procs = [(alias, vram_mib) for alias, vram_mib, _ in procs if vram_mib >= cfg.parked_vram_mib]
                total_parked_vram = sum(vram_mib for _, vram_mib in parked_procs)
                for alias, vram_mib in parked_procs:
                    share = (vram_mib / total_parked_vram) if total_parked_vram > 0 else (1.0 / len(parked_procs))
                    ws = workload_stats[alias]
                    ws["workload_alias"] = alias
                    ws["idle_parked_hours"] += hours_per_bucket
                    ws["peak_vram_gib"] = max(ws["peak_vram_gib"], round(vram_mib / 1024.0, 1))
                    ws["gpus_touched"].add(gidx)
                    # Split the idle GPU's hourly cost by parked VRAM share so co-resident containers are never double-billed.
                    ws["estimated_waste_usd"] += bucket_waste_usd * share
            else:
                counts["OBSERVED_FREE"] += 1
                ledger_free_buckets += 1
                cal_observed[cal_key][0] += 1
                daily_trend[day_str]["observed_free_h"] += hours_per_bucket
                naive_free_buckets += 1

        obs_total = counts["COMPUTE_ACTIVE"] + counts["IDLE_PARKED"] + counts["OBSERVED_FREE"]
        sorted_free = sorted(max(0.0, cap_mib - used) for used in vram_used_list)
        p50_free = _percentile(sorted_free, 0.50)
        p10_free = _percentile(sorted_free, 0.10)

        per_gpu_summary.append({
            "gpu_index": gidx,
            "gpu_model": meta["gpu_model"],
            "cap_gib": round(cap_mib / 1024.0, 1),
            "hourly_rate_usd": rate,
            "coverage_pct": round(100.0 * obs_total / total_expected, 2) if total_expected else None,
            "compute_active_hours": round(counts["COMPUTE_ACTIVE"] * hours_per_bucket, 1),
            "idle_parked_hours": round(counts["IDLE_PARKED"] * hours_per_bucket, 1),
            "observed_free_hours": round(counts["OBSERVED_FREE"] * hours_per_bucket, 1),
            "missing_telemetry_hours": round(counts["MISSING_TELEMETRY"] * hours_per_bucket, 1),
            "true_free_pct_of_observed": round(100.0 * counts["OBSERVED_FREE"] / obs_total, 1) if obs_total else None,
            "idle_parked_pct_of_observed": round(100.0 * counts["IDLE_PARKED"] / obs_total, 1) if obs_total else None,
            "avg_util_pct_observed": round(sum(util_observed_list) / len(util_observed_list), 1) if util_observed_list else None,
            "p50_free_vram_gib": round(p50_free / 1024.0, 1) if p50_free is not None else None,
            "p10_free_vram_gib": round(p10_free / 1024.0, 1) if p10_free is not None else None,
            "peak_temp_c": round(max(temp_list), 1) if temp_list else None,
            "avg_power_w": round(sum(power_list) / len(power_list), 1) if power_list else None,
            "estimated_waste_usd": round(counts["IDLE_PARKED"] * hours_per_bucket * rate, 2),
        })

    workloads_list = []
    for ws in workload_stats.values():
        total_h = ws["compute_active_hours"] + ws["idle_parked_hours"]
        workloads_list.append({
            "workload_alias": ws["workload_alias"],
            "compute_active_hours": round(ws["compute_active_hours"], 1),
            "idle_parked_hours": round(ws["idle_parked_hours"], 1),
            "idle_share_pct": round(100.0 * ws["idle_parked_hours"] / total_h, 1) if total_h > 0 else 0.0,
            "peak_vram_gib": ws["peak_vram_gib"],
            "gpus_touched": sorted(ws["gpus_touched"]),
            "estimated_waste_usd": round(ws["estimated_waste_usd"], 2),
        })
    workloads_list.sort(key=lambda r: (-r["idle_parked_hours"], -r["compute_active_hours"]))

    calendar_pct: dict[str, float | None] = {}
    for dow in range(7):
        for hour in range(24):
            key = f"{dow}-{hour}"
            free_c, obs_c, _ = cal_observed[key]
            calendar_pct[key] = round(100.0 * free_c / obs_c, 1) if obs_c > 0 else None

    naive_free_pct = round(100.0 * naive_free_buckets / naive_total_buckets, 1) if naive_total_buckets else None
    true_free_pct = round(100.0 * ledger_free_buckets / ledger_observed_buckets, 1) if ledger_observed_buckets else None

    return {
        "schema_version": "1.0",
        "period": {
            "start": datetime.fromtimestamp(min_bucket, tz=hb_tz).isoformat(timespec="seconds"),
            "end": datetime.fromtimestamp(max_bucket, tz=hb_tz).isoformat(timespec="seconds"),
            "step_minutes": cfg.step_minutes,
            "expected_poll_slots": total_expected,
            "gpu_count": len(gpu_ids),
        },
        "telemetry_health": {
            "ok_heartbeats": ok_heartbeats,
            "error_heartbeats": error_heartbeats,
            "partial_error_heartbeats": partial_error_heartbeats,
            "missing_heartbeats": missing_heartbeats,
            "coverage_pct": round(100.0 * ok_heartbeats / total_expected, 2) if total_expected else None,
        },
        "cluster_totals": {
            "compute_active_gpu_hours": round(ledger_active_buckets * hours_per_bucket, 1),
            "idle_parked_gpu_hours": round(ledger_idle_parked_buckets * hours_per_bucket, 1),
            "observed_free_gpu_hours": round(ledger_free_buckets * hours_per_bucket, 1),
            "missing_telemetry_gpu_hours": round(ledger_missing_buckets * hours_per_bucket, 1),
            "estimated_idle_waste_usd": round(total_waste_usd, 2),
        },
        "evidence_vs_naive_benchmark": {
            "naive_reported_free_pct": naive_free_pct,
            "ledger_true_free_pct": true_free_pct,
            "false_availability_inflation_pp": round((naive_free_pct or 0.0) - (true_free_pct or 0.0), 1),
            "hidden_idle_parked_gpu_hours": round(ledger_idle_parked_buckets * hours_per_bucket, 1),
            "silently_zeroed_missing_gpu_hours": round(ledger_missing_buckets * hours_per_bucket, 1),
        },
        "per_gpu": per_gpu_summary,
        "workloads": workloads_list,
        "calendar_free_pct": calendar_pct,
        "daily_trend": [
            {
                "date": d,
                "compute_active_h": round(v["compute_active_h"], 1),
                "idle_parked_h": round(v["idle_parked_h"], 1),
                "observed_free_h": round(v["observed_free_h"], 1),
                "missing_h": round(v["missing_h"], 1),
            }
            for d, v in sorted(daily_trend.items())
        ],
    }


def save_analysis(analysis: dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
