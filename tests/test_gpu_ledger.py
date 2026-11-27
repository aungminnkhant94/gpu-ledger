"""Verification suite for gpu-ledger (runs with stdlib unittest OR pytest)."""

from __future__ import annotations

import csv
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from gpu_ledger.analyzer import AnalysisConfig, analyze_directory
from gpu_ledger.cli import build_parser, main as cli_main
from gpu_ledger.collector import (
    parse_container_id,
    poll_once,
    pseudonymize_container,
    read_pid_container,
    write_poll_result,
)


class TestCgroupAndPseudonymization(unittest.TestCase):
    def test_parse_container_id_cgroup_v1_v2_and_containerd(self) -> None:
        cid = "a" * 64
        self.assertEqual(parse_container_id(f"11:devices:/docker/{cid}\n"), cid)
        self.assertEqual(parse_container_id(f"0::/system.slice/docker-{cid}.scope\n"), cid)
        self.assertEqual(parse_container_id(f"0::/kubepods.slice/cri-containerd-{cid}.scope\n"), cid)
        self.assertIsNone(parse_container_id("0::/user.slice/user-1000.slice/session-3.scope\n"))

    def test_read_pid_container_uses_mock_proc_tree(self) -> None:
        cid = "0123456789abcdef" * 4
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cgroup = root / "4242" / "cgroup"
            cgroup.parent.mkdir(parents=True)
            cgroup.write_text(f"0::/system.slice/docker-{cid}.scope\n", encoding="utf-8")
            self.assertEqual(read_pid_container(4242, proc_root=root), cid)
            self.assertIsNone(read_pid_container(9999, proc_root=root))

    def test_pseudonymization_is_deterministic_and_hides_raw_id(self) -> None:
        cid = "deadbeef" * 8
        a1 = pseudonymize_container(cid, salt="lab-salt-1")
        a2 = pseudonymize_container(cid, salt="lab-salt-1")
        a3 = pseudonymize_container(cid, salt="lab-salt-2")
        self.assertEqual(a1, a2)
        self.assertNotEqual(a1, a3)
        self.assertNotIn("deadbeef", a1.lower())
        self.assertEqual(pseudonymize_container(None, salt="lab-salt-1"), "HOST-PROC")

    def test_cli_collect_reads_gpu_ledger_salt_env(self) -> None:
        with mock.patch.dict(os.environ, {"GPU_LEDGER_SALT": "custom-env-salt"}):
            args = build_parser().parse_args(["collect", "--once"])
            self.assertEqual(args.salt, "custom-env-salt")


class TestFailClosedCollector(unittest.TestCase):
    def test_poll_once_aggregates_multi_process_container_on_same_gpu(self) -> None:
        cid_a = "1" * 64
        cid_b = "2" * 64

        def fake_smi(args, _timeout):
            q = args[0]
            if "index,uuid,name" in q:
                return "0, GPU-AAA, NVIDIA A100-SXM4-80GB\n"
            if "utilization.gpu" in q:
                return "0, GPU-AAA, 82, 42000, 81920, 64, 290.5\n"
            if "compute-apps" in q:
                return "101, GPU-AAA, 15000\n102, GPU-AAA, 17000\n201, GPU-AAA, 10000\n"
            raise AssertionError(f"Unexpected args: {args}")

        pid_map = {101: cid_a, 102: cid_a, 201: cid_b}
        res = poll_once(
            salt="test-salt",
            smi_runner=fake_smi,
            pid_resolver=lambda pid: pid_map.get(pid),
            timestamp="2026-11-10T10:00:00+08:00",
        )
        self.assertEqual(res.poll_status, "ok")
        self.assertEqual(len(res.gpu_rows), 1)
        self.assertEqual(len(res.container_rows), 2)
        self.assertEqual(res.heartbeat_row[1], "ok")
        self.assertEqual(res.heartbeat_row[3], 2)
        self.assertEqual(res.heartbeat_row[4], 3)
        self.assertEqual(sorted(row[5] for row in res.container_rows), [10000.0, 32000.0])

    def test_poll_once_fails_closed_on_nvidia_smi_error(self) -> None:
        def crashing_smi(_args, _timeout):
            raise RuntimeError("NVIDIA-SMI couldn't communicate with the NVIDIA driver.")

        res = poll_once(smi_runner=crashing_smi, timestamp="2026-11-10T10:05:00+08:00")
        self.assertEqual(res.poll_status, "error")
        self.assertEqual(res.gpu_rows, [])
        self.assertEqual(res.container_rows, [])
        self.assertEqual(res.heartbeat_row[1], "error")
        self.assertEqual(res.heartbeat_row[3], -1)
        self.assertEqual(res.heartbeat_row[4], -1)
        self.assertIn("gpu_query_failed", res.error_reason)

    def test_poll_once_fails_closed_on_partial_compute_apps_error(self) -> None:
        def flaky_smi(args, _timeout):
            q = args[0]
            if "index,uuid,name" in q:
                return "0, GPU-AAA, NVIDIA A100-SXM4-80GB\n"
            if "utilization.gpu" in q:
                return "0, GPU-AAA, 1, 28000, 81920, 38, 52.0\n"
            raise TimeoutError("compute-apps query timed out")

        res = poll_once(smi_runner=flaky_smi, timestamp="2026-11-10T10:10:00+08:00")
        self.assertEqual(res.poll_status, "partial_error")
        self.assertEqual(len(res.gpu_rows), 1)
        self.assertEqual(res.container_rows, [])
        self.assertEqual(res.heartbeat_row[1], "partial_error")
        self.assertEqual(res.heartbeat_row[4], -1)

    def test_disk_guard_refuses_write_when_low_space(self) -> None:
        res = poll_once(
            smi_runner=lambda _a, _t: (_ for _ in ()).throw(RuntimeError("boom")),
            timestamp="2026-11-10T10:15:00+08:00",
        )
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            with self.assertRaisesRegex(RuntimeError, "Disk space below"):
                write_poll_result(res, out_dir, min_free_mb=5000, disk_checker=lambda _p, _m: False)
            self.assertEqual(list(out_dir.glob("*.csv")), [])


class TestEvidenceAnalyzerAndDemo(unittest.TestCase):
    def test_analyzer_separates_idle_parked_and_missing_from_true_free(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            day = "2026-11-10"
            with (d / f"heartbeat_{day}.csv").open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["timestamp", "poll_status", "gpu_count", "active_container_gpu_pairs", "active_gpu_processes", "error_reason"])
                w.writerow(["2026-11-10T00:00:00+08:00", "ok", 1, 1, 1, ""])
                w.writerow(["2026-11-10T00:05:00+08:00", "ok", 1, 1, 1, ""])
                w.writerow(["2026-11-10T00:10:00+08:00", "error", 0, -1, -1, "timeout"])
                w.writerow(["2026-11-10T00:15:00+08:00", "ok", 1, 0, 0, ""])

            with (d / f"gpu_status_{day}.csv").open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["timestamp", "gpu_index", "gpu_uuid", "gpu_model", "util_pct", "mem_used_mib", "mem_total_mib", "temp_c", "power_w"])
                w.writerow(["2026-11-10T00:00:00+08:00", "0", "GPU-0", "NVIDIA A100-SXM4-80GB", 80.0, 40960.0, 81920.0, 65.0, 280.0])
                w.writerow(["2026-11-10T00:05:00+08:00", "0", "GPU-0", "NVIDIA A100-SXM4-80GB", 1.0, 32768.0, 81920.0, 36.0, 55.0])
                w.writerow(["2026-11-10T00:15:00+08:00", "0", "GPU-0", "NVIDIA A100-SXM4-80GB", 0.0, 250.0, 81920.0, 32.0, 42.0])

            with (d / f"container_gpu_{day}.csv").open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["timestamp", "workload_alias", "gpu_index", "gpu_uuid", "gpu_model", "vram_mib", "process_count"])
                w.writerow(["2026-11-10T00:00:00+08:00", "W-ACTIVE", "0", "GPU-0", "NVIDIA A100-SXM4-80GB", 40960.0, 1])
                w.writerow(["2026-11-10T00:05:00+08:00", "W-ZOMBIE", "0", "GPU-0", "NVIDIA A100-SXM4-80GB", 32768.0, 1])

            analysis = analyze_directory(d, AnalysisConfig(step_minutes=5))
            self.assertEqual(analysis["telemetry_health"]["coverage_pct"], 75.0)
            self.assertEqual(analysis["telemetry_health"]["error_heartbeats"], 1)

            bench = analysis["evidence_vs_naive_benchmark"]
            self.assertEqual(bench["naive_reported_free_pct"], 75.0)
            self.assertEqual(bench["ledger_true_free_pct"], 33.3)
            self.assertEqual(bench["false_availability_inflation_pp"], 41.7)

    def test_end_to_end_demo_cli_generates_verified_report(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            rc = cli_main(["demo", "--out", str(out), "--days", "14", "--step-minutes", "5", "--seed", "42"])
            self.assertEqual(rc, 0)

            analysis = json.loads((out / "analysis.json").read_text(encoding="utf-8"))
            report_html = (out / "report.html").read_text(encoding="utf-8")

            self.assertEqual(analysis["telemetry_health"]["missing_heartbeats"], 72)
            self.assertEqual(analysis["telemetry_health"]["error_heartbeats"], 12)
            self.assertEqual(analysis["telemetry_health"]["partial_error_heartbeats"], 6)
            self.assertLess(analysis["telemetry_health"]["coverage_pct"], 100.0)

            bench = analysis["evidence_vs_naive_benchmark"]
            self.assertGreater(bench["naive_reported_free_pct"], bench["ledger_true_free_pct"] + 15.0)
            self.assertGreater(analysis["cluster_totals"]["idle_parked_gpu_hours"], 100.0)

            self.assertIn("gpu-ledger — Multi-GPU Evidence Report", report_html)
            self.assertIn("Naive Util-Only Monitor", report_html)
            self.assertNotIn("a" * 64, report_html)
            self.assertNotIn("c" * 64, report_html)


if __name__ == "__main__":
    unittest.main()
