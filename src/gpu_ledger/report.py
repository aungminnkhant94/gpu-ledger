"""Self-contained interactive HTML report generator for gpu-ledger.

Produces a single zero-CDN HTML document designed to be scanned in under
90 seconds by platform engineers or lab users:
- 4-state telemetry totals (Compute Active, Idle-Parked, Observed Free, Missing)
- Naive Monitor vs. Evidence-Disciplined Ledger comparison
- Per-GPU breakdown with P50/P10 free VRAM headroom (median and worst decile)
- Traffic-light weekly availability heatmap (explicitly marking low-coverage hours)
- Pseudonymized workload idle-waste breakdown (zero usernames or raw container IDs)
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

DOW_LABELS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def _traffic_color(pct: float | None) -> str:
    if pct is None:
        return "#334155"
    if pct >= 60.0:
        return "#10b981"
    if pct >= 35.0:
        return "#f59e0b"
    return "#ef4444"


def _render_calendar(calendar_pct: dict[str, float | None]) -> str:
    rows_html = []
    for d in range(7):
        cells = [f'<td class="cal-day">{DOW_LABELS[d]}</td>']
        for h in range(24):
            pct = calendar_pct.get(f"{d}-{h}")
            if pct is None:
                tip = f"{DOW_LABELS[d]} {h:02d}:00 — no valid telemetry"
            else:
                label = "usually free" if pct >= 60 else "mixed" if pct >= 35 else "usually busy/parked"
                tip = f"{DOW_LABELS[d]} {h:02d}:00 — truly free {pct:.0f}% ({label})"
            color = _traffic_color(pct)
            cells.append(f'<td class="cal-cell" style="background:{color}" title="{html.escape(tip)}"></td>')
        rows_html.append("<tr>" + "".join(cells) + "</tr>")

    ruler = ["<td></td>"] + [f'<td class="cal-hr">{h if h % 3 == 0 else ""}</td>' for h in range(24)]
    rows_html.append("<tr>" + "".join(ruler) + "</tr>")
    return '<table class="cal-table">' + "".join(rows_html) + "</table>"


def _render_daily_svg(daily_trend: list[dict[str, Any]]) -> str:
    if not daily_trend:
        return ""
    width = 680
    height = 175
    pad_l, pad_r, pad_t, pad_b = 38, 12, 14, 28
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    n = len(daily_trend)
    max_total = max(
        (d["compute_active_h"] + d["idle_parked_h"] + d["observed_free_h"] + d["missing_h"])
        for d in daily_trend
    ) or 1.0
    bar_w = max(8.0, (plot_w / n) * 0.68)
    step = plot_w / n

    parts = [
        f'<svg viewBox="0 0 {width} {height}" class="trend-svg" role="img" aria-label="Daily 4-state GPU hours">',
    ]
    for frac in (0.0, 0.5, 1.0):
        y = pad_t + plot_h * (1.0 - frac)
        val = int(round(max_total * frac))
        parts.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{width - pad_r}" y2="{y:.1f}" stroke="#1e293b" stroke-width="1"/>')
        parts.append(f'<text x="{pad_l - 6}" y="{y + 4:.1f}" text-anchor="end" fill="#94a3b8" font-size="10">{val}h</text>')

    series = [
        ("compute_active_h", "#3b82f6", "Compute Active"),
        ("idle_parked_h", "#f59e0b", "Idle-Parked (Waste)"),
        ("observed_free_h", "#10b981", "Observed Free"),
        ("missing_h", "#64748b", "Missing Telemetry"),
    ]
    for i, d in enumerate(daily_trend):
        x = pad_l + i * step + (step - bar_w) / 2.0
        cur_y = pad_t + plot_h
        for key, color, label in series:
            val = float(d[key])
            if val <= 0:
                continue
            seg_h = (val / max_total) * plot_h
            cur_y -= seg_h
            tip = f"{d['date']} — {label}: {val:.1f} GPU-h"
            parts.append(
                f'<rect x="{x:.1f}" y="{cur_y:.1f}" width="{bar_w:.1f}" height="{max(1.0, seg_h):.1f}" '
                f'fill="{color}" rx="1.5"><title>{html.escape(tip)}</title></rect>'
            )
        if i % 2 == 0 or n <= 8:
            lbl = d["date"][5:]
            parts.append(
                f'<text x="{x + bar_w / 2:.1f}" y="{height - 8}" text-anchor="middle" fill="#94a3b8" font-size="10">{lbl}</text>'
            )

    parts.append("</svg>")
    return "".join(parts)


def render_html_report(analysis: dict[str, Any], *, title: str = "gpu-ledger — Multi-GPU Evidence Report") -> str:
    period = analysis["period"]
    health = analysis["telemetry_health"]
    totals = analysis["cluster_totals"]
    bench = analysis["evidence_vs_naive_benchmark"]
    per_gpu = analysis["per_gpu"]
    workloads = analysis["workloads"]

    gpu_rows_html = []
    for g in per_gpu:
        gpu_rows_html.append(
            "<tr>"
            f"<td><strong>GPU {html.escape(str(g['gpu_index']))}</strong><br><span class='muted'>{html.escape(g['gpu_model'])}</span></td>"
            f"<td>{g['coverage_pct']}%</td>"
            f"<td>{g['compute_active_hours']}h</td>"
            f"<td class='warn'>{g['idle_parked_hours']}h ({g['idle_parked_pct_of_observed']}%)</td>"
            f"<td class='ok'>{g['observed_free_hours']}h ({g['true_free_pct_of_observed']}%)</td>"
            f"<td class='muted'>{g['missing_telemetry_hours']}h</td>"
            f"<td>{g['p50_free_vram_gib']} / {g['p10_free_vram_gib']} GiB</td>"
            f"<td class='warn'>${g['estimated_waste_usd']:.0f}</td>"
            "</tr>"
        )

    wl_rows_html = []
    for w in workloads:
        bar_pct = min(100.0, float(w["idle_share_pct"]))
        wl_rows_html.append(
            "<tr>"
            f"<td><code>{html.escape(w['workload_alias'])}</code></td>"
            f"<td>{', '.join(w['gpus_touched'])}</td>"
            f"<td>{w['compute_active_hours']}h</td>"
            f"<td class='warn'>{w['idle_parked_hours']}h</td>"
            f"<td><div class='bar-track'><div class='bar-fill' style='width:{bar_pct:.0f}%'></div></div> {w['idle_share_pct']}%</td>"
            f"<td>{w['peak_vram_gib']} GiB</td>"
            f"<td class='warn'>${w['estimated_waste_usd']:.0f}</td>"
            "</tr>"
        )

    cal_html = _render_calendar(analysis["calendar_free_pct"])
    svg_html = _render_daily_svg(analysis["daily_trend"])
    period_label = f"{period['start'][:10]} → {period['end'][:10]} ({period['gpu_count']} GPUs, {period['step_minutes']}-min grid)"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{html.escape(title)}</title>
<style>
  :root {{
    --bg: #0b1120; --card: #111827; --border: #1e293b; --text: #e2e8f0;
    --muted: #94a3b8; --blue: #3b82f6; --green: #10b981; --amber: #f59e0b; --red: #ef4444;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
         background: var(--bg); color: var(--text); line-height: 1.5; padding: 24px 16px; }}
  .wrap {{ max-width: 960px; margin: 0 auto; }}
  header {{ display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap;
           gap: 8px; border-bottom: 1px solid var(--border); padding-bottom: 14px; margin-bottom: 20px; }}
  h1 {{ margin: 0; font-size: 22px; letter-spacing: -0.02em; }}
  h2 {{ margin: 0 0 12px 0; font-size: 15px; text-transform: uppercase; letter-spacing: 0.05em; color: #cbd5e1; }}
  .badge {{ font-size: 12px; color: var(--muted); font-family: ui-monospace, SFMono-Regular, monospace; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; margin-bottom: 18px; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 16px; margin-bottom: 16px; }}
  .kpi-val {{ font-size: 26px; font-weight: 700; margin-top: 4px; font-variant-numeric: tabular-nums; }}
  .kpi-lbl {{ font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi-sub {{ font-size: 12px; color: var(--muted); margin-top: 4px; }}
  .ok {{ color: var(--green); }} .warn {{ color: var(--amber); }} .bad {{ color: var(--red); }} .muted {{ color: var(--muted); }}
  .diff-box {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }}
  @media (max-width: 680px) {{ .diff-box {{ grid-template-columns: 1fr; }} }}
  .diff-panel {{ background: #0f172a; border: 1px solid var(--border); border-radius: 8px; padding: 14px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); }}
  th {{ color: var(--muted); font-weight: 600; font-size: 11px; text-transform: uppercase; }}
  code {{ font-family: ui-monospace, SFMono-Regular, monospace; font-size: 12px; background: #0f172a; padding: 2px 6px; border-radius: 4px; }}
  .cal-table {{ border-collapse: separate; border-spacing: 2px; width: 100%; table-layout: fixed; }}
  .cal-day {{ width: 38px; font-size: 11px; color: var(--muted); border: 0; padding: 2px 4px; }}
  .cal-cell {{ height: 18px; border-radius: 3px; border: 0; padding: 0; }}
  .cal-hr {{ font-size: 10px; color: var(--muted); text-align: center; border: 0; padding-top: 4px; }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 14px; font-size: 12px; color: var(--muted); margin-top: 10px; }}
  .dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 5px; vertical-align: middle; }}
  .bar-track {{ display: inline-block; width: 72px; height: 8px; background: #1e293b; border-radius: 4px; vertical-align: middle; margin-right: 6px; overflow: hidden; }}
  .bar-fill {{ height: 100%; background: var(--amber); }}
  .trend-svg {{ width: 100%; height: auto; display: block; }}
  footer {{ margin-top: 20px; font-size: 12px; color: var(--muted); text-align: center; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>gpu-ledger — Multi-GPU Evidence Report</h1>
      <div class="badge">{html.escape(period_label)}</div>
    </div>
    <div class="badge">Coverage: {health['coverage_pct']}% ({health['ok_heartbeats']}/{period['expected_poll_slots']} ok polls)</div>
  </header>

  <div class="kpi-grid">
    <div class="card">
      <div class="kpi-lbl">Compute Active</div>
      <div class="kpi-val" style="color:var(--blue)">{totals['compute_active_gpu_hours']}h</div>
      <div class="kpi-sub">Util &ge; 5% on valid samples</div>
    </div>
    <div class="card">
      <div class="kpi-lbl">Idle-Parked Waste</div>
      <div class="kpi-val warn">{totals['idle_parked_gpu_hours']}h</div>
      <div class="kpi-sub">VRAM held at &lt;5% util (~${totals['estimated_idle_waste_usd']:,.0f} equiv.)</div>
    </div>
    <div class="card">
      <div class="kpi-lbl">Truly Free (Observed)</div>
      <div class="kpi-val ok">{totals['observed_free_gpu_hours']}h</div>
      <div class="kpi-sub">{bench['ledger_true_free_pct']}% of observed GPU-hours</div>
    </div>
    <div class="card">
      <div class="kpi-lbl">Missing Telemetry</div>
      <div class="kpi-val muted">{totals['missing_telemetry_gpu_hours']}h</div>
      <div class="kpi-sub">{health['missing_heartbeats']} outage + {health['error_heartbeats'] + health['partial_error_heartbeats']} fail-closed polls</div>
    </div>
  </div>

  <div class="card">
    <h2>Evidence Discipline: Naive Monitor vs. gpu-ledger</h2>
    <div class="diff-box">
      <div class="diff-panel">
        <div class="kpi-lbl">Naive Util-Only Monitor</div>
        <div class="kpi-val bad">{bench['naive_reported_free_pct']}% &ldquo;Free&rdquo;</div>
        <div class="kpi-sub">Conflates <strong>{bench['hidden_idle_parked_gpu_hours']}h</strong> of VRAM-parked zombie containers and <strong>{bench['silently_zeroed_missing_gpu_hours']}h</strong> of missing/errored polls into fake free capacity.</div>
      </div>
      <div class="diff-panel">
        <div class="kpi-lbl">gpu-ledger (Fail-Closed 4-State)</div>
        <div class="kpi-val ok">{bench['ledger_true_free_pct']}% Truly Free</div>
        <div class="kpi-sub">Removes <strong>+{bench['false_availability_inflation_pp']} pp</strong> of phantom availability inflation by isolating idle-parked VRAM and fail-closed poll errors.</div>
      </div>
    </div>
  </div>

  <div class="card">
    <h2>Daily 4-State Breakdown (GPU-Hours)</h2>
    {svg_html}
    <div class="legend">
      <span><span class="dot" style="background:#3b82f6"></span>Compute Active</span>
      <span><span class="dot" style="background:#f59e0b"></span>Idle-Parked (VRAM Held, &lt;5% Util)</span>
      <span><span class="dot" style="background:#10b981"></span>Observed Free</span>
      <span><span class="dot" style="background:#64748b"></span>Missing / Errored Telemetry</span>
    </div>
  </div>

  <div class="card">
    <h2>Per-GPU Health &amp; VRAM Headroom</h2>
    <div style="overflow-x:auto">
      <table>
        <thead>
          <tr><th>GPU</th><th>Coverage</th><th>Active</th><th>Idle-Parked</th><th>Truly Free</th><th>Missing</th><th title="Median (P50) and 10th-percentile low-water-mark (P10, available in 90% of valid polls) free VRAM">Free VRAM (P50/P10)</th><th>Est. Waste</th></tr>
        </thead>
        <tbody>{"".join(gpu_rows_html)}</tbody>
      </table>
    </div>
  </div>

  <div class="card">
    <h2>Weekly True-Free Availability Calendar (Excludes Missing Polls &amp; Parked VRAM)</h2>
    {cal_html}
    <div class="legend">
      <span><span class="dot" style="background:#10b981"></span>&ge;60% truly free</span>
      <span><span class="dot" style="background:#f59e0b"></span>35–59% mixed</span>
      <span><span class="dot" style="background:#ef4444"></span>&lt;35% busy or parked</span>
      <span><span class="dot" style="background:#334155"></span>No valid telemetry</span>
    </div>
  </div>

  <div class="card">
    <h2>Pseudonymized Workload Attribution (Zero Usernames / Raw Container IDs)</h2>
    <div style="overflow-x:auto">
      <table>
        <thead>
          <tr><th>Workload Alias</th><th>GPUs</th><th>Active</th><th>Idle-Parked</th><th>Idle Share</th><th>Peak VRAM</th><th>Est. Waste</th></tr>
        </thead>
        <tbody>{"".join(wl_rows_html)}</tbody>
      </table>
    </div>
  </div>

  <footer>
    Generated by <code>gpu-ledger</code> (stdlib-only telemetry audit). Container aliases are deterministic HMAC pseudonyms; telemetry gaps are never zero-filled. On shared idle GPUs, estimated waste USD is split proportionally by parked VRAM.
  </footer>
</div>
</body>
</html>
"""


def write_html_report(analysis: dict[str, Any], out_path: Path, *, title: str = "gpu-ledger — Multi-GPU Evidence Report") -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(render_html_report(analysis, title=title), encoding="utf-8")
    return out_path
