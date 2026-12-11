"""Command-line interface for gpu-ledger."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from gpu_ledger.analyzer import AnalysisConfig, analyze_directory, save_analysis
from gpu_ledger.collector import poll_once, run_daemon, write_poll_result
from gpu_ledger.report import write_html_report
from gpu_ledger.synthetic import generate_demo_dataset


def _cmd_collect(args: argparse.Namespace) -> int:
    out_dir = Path(args.out)
    if args.once:
        result = poll_once(salt=args.salt, timeout_sec=args.timeout)
        if not args.dry_run:
            write_poll_result(result, out_dir, min_free_mb=args.min_free_mb)
        print(json.dumps({
            "timestamp": result.timestamp,
            "poll_status": result.poll_status,
            "gpus": len(result.gpu_rows),
            "containers": len(result.container_rows),
            "error_reason": result.error_reason,
        }, indent=2))
        return 0 if result.poll_status == "ok" else 2
    run_daemon(out_dir, interval_sec=args.interval, timeout_sec=args.timeout, salt=args.salt, min_free_mb=args.min_free_mb)
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    out_dir = Path(args.out)
    data_dir = out_dir / "telemetry"
    meta = generate_demo_dataset(data_dir, days=args.days, step_minutes=args.step_minutes, seed=args.seed)
    analysis = analyze_directory(data_dir, AnalysisConfig(step_minutes=args.step_minutes))
    analysis_path = out_dir / "analysis.json"
    report_path = out_dir / "report.html"
    save_analysis(analysis, analysis_path)
    write_html_report(analysis, report_path)

    bench = analysis["evidence_vs_naive_benchmark"]
    totals = analysis["cluster_totals"]
    health = analysis["telemetry_health"]
    print("gpu-ledger demo complete")
    print(f"  Telemetry CSVs : {data_dir}")
    print(f"  Analysis JSON  : {analysis_path}")
    print(f"  HTML Report    : {report_path}")
    print(f"  Coverage       : {health['coverage_pct']}% ({health['ok_heartbeats']}/{analysis['period']['expected_poll_slots']} ok, "
          f"{health['missing_heartbeats']} outage, {health['error_heartbeats'] + health['partial_error_heartbeats']} fail-closed errors)")
    print(f"  Compute Active : {totals['compute_active_gpu_hours']} GPU-h")
    print(f"  Idle-Parked    : {totals['idle_parked_gpu_hours']} GPU-h (~${totals['estimated_idle_waste_usd']:,.0f} equiv. waste)")
    print(f"  Truly Free     : {bench['ledger_true_free_pct']}% vs. Naive Monitor {bench['naive_reported_free_pct']}% "
          f"(+{bench['false_availability_inflation_pp']} pp phantom availability removed)")
    return 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    analysis = analyze_directory(
        Path(args.data_dir),
        AnalysisConfig(
            step_minutes=args.step_minutes,
            active_util_pct=args.active_util,
            parked_vram_mib=args.parked_vram_mib,
        ),
    )
    if args.out:
        save_analysis(analysis, Path(args.out))
    else:
        print(json.dumps(analysis, indent=2))
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    analysis = analyze_directory(
        Path(args.data_dir),
        AnalysisConfig(step_minutes=args.step_minutes),
    )
    out_path = write_html_report(analysis, Path(args.out))
    print(f"Wrote {out_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gpu-ledger",
        description="Zero-dependency Linux cgroup-to-GPU attribution daemon and evidence-disciplined idle-waste ledger.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_col = sub.add_parser("collect", help="Poll nvidia-smi + /proc/<pid>/cgroup and write daily CSVs.")
    p_col.add_argument("--out", default="/opt/gpu-monitoring/container-gpu", help="Output CSV directory.")
    p_col.add_argument("--once", action="store_true", help="Run a single poll and exit.")
    p_col.add_argument("--dry-run", action="store_true", help="Do not write CSVs (with --once).")
    p_col.add_argument("--interval", type=int, default=60, help="Daemon poll interval in seconds.")
    p_col.add_argument("--timeout", type=int, default=25, help="nvidia-smi timeout in seconds.")
    p_col.add_argument("--min-free-mb", type=int, default=5000, help="Disk-space guard in MiB.")
    p_col.add_argument(
        "--salt",
        default=os.environ.get("GPU_LEDGER_SALT", "gpu-ledger-local-salt"),
        help="HMAC salt for container pseudonymization (defaults to $GPU_LEDGER_SALT).",
    )
    p_col.set_defaults(func=_cmd_collect)

    p_demo = sub.add_parser("demo", help="Generate deterministic 14-day A100/A6000 synthetic trace, analyze, and render HTML report.")
    p_demo.add_argument("--out", default="demo_output", help="Directory for demo CSVs, analysis.json, and report.html.")
    p_demo.add_argument("--days", type=int, default=14, help="Number of simulated days.")
    p_demo.add_argument("--step-minutes", type=int, default=5, help="Grid resolution in minutes.")
    p_demo.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    p_demo.set_defaults(func=_cmd_demo)

    p_ana = sub.add_parser("analyze", help="Analyze a telemetry directory into 4-state JSON metrics.")
    p_ana.add_argument("data_dir", help="Directory containing heartbeat_*.csv, gpu_status_*.csv, container_gpu_*.csv.")
    p_ana.add_argument("--out", help="Write JSON output to file instead of stdout.")
    p_ana.add_argument("--step-minutes", type=int, default=5)
    p_ana.add_argument("--active-util", type=float, default=5.0)
    p_ana.add_argument("--parked-vram-mib", type=float, default=1024.0)
    p_ana.set_defaults(func=_cmd_analyze)

    p_rep = sub.add_parser("report", help="Render a standalone interactive HTML report from a telemetry directory.")
    p_rep.add_argument("data_dir", help="Telemetry CSV directory.")
    p_rep.add_argument("--out", default="gpu_report.html", help="Output HTML file path.")
    p_rep.add_argument("--step-minutes", type=int, default=5)
    p_rep.set_defaults(func=_cmd_report)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
