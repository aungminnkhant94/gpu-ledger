# gpu-ledger

**Zero-dependency Linux cgroup-to-GPU attribution daemon, idle-parked waste detector, and evidence-disciplined cluster telemetry ledger.**

Shared GPU servers lie in two silent ways:
1. **Zombie VRAM parking:** A forgotten Jupyter notebook or interactive container pins 28–60 GiB of VRAM at `<5%` GPU compute utilization. Utilization-only dashboards mark the GPU "free," while the next training job crashes with CUDA OOM.
2. **Silent zero-filling on failure:** When `nvidia-smi` times out under driver contention or a collector drops out for 6 hours, naive monitors coerce missing samples into `0` active processes and report fake availability.

`gpu-ledger` solves both with **zero external runtime dependencies** (Python 3.10+ stdlib only), **no Docker daemon socket access**, **no exposed network ports**, and **fail-closed 4-state evidence accounting**.

> **Provenance:** Sanitized, generalized open-source release of the production monitoring pipeline built and operated on shared multi-GPU research servers (NVIDIA A100-SXM4-80GB + dual RTX A6000) supporting ~12 concurrent Dockerized ML workloads. All demo telemetry in this repository is 100% synthetic (zero real lab IPs, usernames, or container IDs).

---

## Reproducible 14-Day Benchmark (Seed 42: 1x A100-80GB + 2x RTX A6000)

Run `python -m gpu_ledger.cli demo --out demo_output` to reproduce these exact numbers on any machine (Windows, macOS, or Linux — no GPU required):

| Metric | Naive Util-Only Monitor | `gpu-ledger` (Fail-Closed 4-State) | Difference |
|---|---:|---:|---:|
| Reported Free Capacity | **70.4%** | **48.9%** | **+21.5 pp phantom availability removed** |
| Idle-Parked GPU Waste | *Hidden (counted as free)* | **205.0 GPU-h** (~$221 equiv. in 14d) | Quantified & attributed by alias |
| Collector Outage + Poll Errors | *Silently zero-filled* | **22.5 GPU-h** (`72` outage + `18` fail-closed errors) | Isolated (`97.77%` coverage) |
| Compute Active GPU-Hours | 298.7 GPU-h | **298.7 GPU-h** | Verified on valid polls only |

---

## Architecture

```text
Linux GPU Host (A100 / A6000 / H100)
  ├── nvidia-smi (read-only subprocess, 25s hard timeout)
  ├── /proc/<pid>/cgroup (read-only v1 / v2 / containerd parser — no Docker socket)
  └── systemd: gpu-ledger collect (Nice=10, IOSchedulingClass=idle, 5 GiB disk guard)
        │
        ├── heartbeat_YYYY-MM-DD.csv      # ok | partial_error | error (-1 on failure, never 0)
        ├── gpu_status_YYYY-MM-DD.csv     # util, VRAM, temp, power per GPU
        └── container_gpu_YYYY-MM-DD.csv  # HMAC-pseudonymized workload alias -> GPU VRAM
              │
              ▼
      gpu-ledger analyze / report
        ├── 4-state partition: COMPUTE_ACTIVE | IDLE_PARKED | OBSERVED_FREE | MISSING_TELEMETRY
        ├── P50 / P10 free VRAM headroom per GPU (median & worst decile)
        └── Self-contained interactive HTML report (zero CDN deps)
```

Optional loopback-only Prometheus + NVIDIA DCGM Exporter + Node Exporter + cAdvisor reference stack lives in [`deploy/`](deploy/).

---

## 60-Second Quickstart (Any Laptop, Zero `pip install`)

```bash
git clone https://github.com/aungminnkhant94/gpu-ledger.git
cd gpu-ledger

# 1. Run the verification suite (14 unit + failure-mode tests, stdlib unittest)
PYTHONPATH=src python -m unittest discover -s tests -p "test_*.py" -v

# 2. Run the deterministic 14-day A100 + dual-A6000 cluster simulation & render HTML report
PYTHONPATH=src python -m gpu_ledger.cli demo --out demo_output --days 14 --step-minutes 5 --seed 42
```

Open `demo_output/report.html` in any browser.

### Running on a Real Linux GPU Server

```bash
pip install -e .
gpu-ledger collect --once --dry-run --salt "$GPU_LEDGER_SALT"
# Analyze 60-second collector output at native resolution with --step-minutes 1
gpu-ledger analyze /opt/gpu-monitoring/container-gpu --step-minutes 1
# For systemd deployment, see deploy/gpu-ledger.service
```

---

## Design Invariants

1. **No Docker API socket or open ports:** Attribution reads `/proc/<pid>/cgroup` directly (supports cgroup v1 `/docker/<id>`, cgroup v2 `docker-<id>.scope`, `cri-containerd`, and `libpod`).
2. **Fail-closed polling:** Any `nvidia-smi` crash or timeout records `poll_status="error"` (or `"partial_error"`) with `-1` counts — never a fake `0`.
3. **Missing denominator ≠ zero:** Coverage (`ok_heartbeats / expected_poll_slots`) is reported separately from utilization; true free % is computed strictly over observed valid polls.
4. **Privacy-preserving attribution:** Raw 64-hex container IDs are mapped via salted HMAC-SHA256 to stable pseudonyms (`W-XXXXXX`), preserving multi-week trend continuity without naming individual lab users.
5. **Disk-space safety guard:** Refuses to write if free space drops below `5,000 MiB` (`--min-free-mb`), preventing telemetry from crashing active training jobs.

---

## Known Limitations (Stated Honestly)

- `nvidia-smi --query-compute-apps` observes allocated VRAM and process presence, **not** per-container SM compute share when multiple containers share one physical GPU concurrently.
- Sub-minute jobs that start and exit between 60-second polls can be missed; pair with `deploy/docker-compose.yml` (15s DCGM Exporter scrapes) for sub-minute device-level telemetry.

## License

MIT
