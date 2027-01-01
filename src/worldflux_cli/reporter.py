"""Monochrome CSP-safe HTML report, terminal formatter, and GitHub Step Summary renderer."""

from __future__ import annotations

from . import __version__

import csv
import html
import io
import json
import re
from typing import Any, Sequence
import urllib.parse
import xml.etree.ElementTree as ET

from .evaluator import AuditReport, BatchAuditReport, ReportDiff, policy_limit
from .onnx_inspector import OnnxInspectReport
from .standalone import (
    REPORT_META, REPORT_STYLE, integrity_notice, integrity_summary, policy_summary, report_table, trace_indices,
)


def _render_svg_chart(
    report: AuditReport,
    nominal_baseline: AuditReport | None = None,
    min_clearance_m: float | None = None,
) -> str:
    p01_eval = any(a.code == "P01" and a.status != "NOT_EVALUATED" for a in report.axioms)
    lr_series = getattr(report, "lerobot_step_series", [])
    if not p01_eval and getattr(report, "lerobot_kinematics", {}).get("present") and lr_series:
        w, h, pad_x, pad_y = 780, 156, 28, 20
        thr = float(lr_series[0].get("threshold", 0.75))
        max_d = max([thr * 1.25, 1.0, *(float(s["delta_l2"]) for s in lr_series)])
        step_x = (w - pad_x * 2) / (len(lr_series) - 1) if len(lr_series) > 1 else 0.0
        coords, dots = [], []
        for idx, s in enumerate(lr_series):
            d_val = float(s["delta_l2"])
            x = pad_x + idx * step_x
            y = h - pad_y - (d_val / max_d) * (h - pad_y * 2)
            coords.append(f"{x:.1f},{y:.1f}")
            is_spike = d_val > float(s.get("threshold", thr))
            dots.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{4 if is_spike else 2.2}" fill="{"#b42318" if is_spike else "#161719"}" />')
        thr_y = h - pad_y - (thr / max_d) * (h - pad_y * 2)
        return (
            f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="LeRobot continuous action step L2 trajectory" '
            f'style="width:100%;height:auto;display:block;">'
            f'<line x1="{pad_x}" y1="{thr_y:.1f}" x2="{w - pad_x}" y2="{thr_y:.1f}" '
            f'stroke="#b42318" stroke-dasharray="5 5" stroke-opacity="0.65" />'
            f'<text x="{pad_x}" y="{max(12.0, thr_y - 5.0):.1f}" fill="#b42318" font-size="11">{thr:.2f} spike step L2 threshold</text>'
            f'<polyline fill="none" stroke="#161719" stroke-width="2.2" points="{" ".join(coords)}" />'
            f'{"".join(dots)}'
            f"</svg>"
        )

    pts = report.timeline
    if not any(point.clearance_measured for point in pts):
        return "<p>Clearance was not measured.</p>"
    if len(pts) > 4096 and not all(point.clearance_measured for point in pts):
        return "<p>Chart omitted because some frames lack clearance measurements.</p>"
    thresh = (
        float(min_clearance_m)
        if min_clearance_m is not None
        else float(getattr(report, "policy_min_clearance_m", getattr(getattr(report, "policy", None), "min_clearance_m", 1.50)))
    )
    w = 780
    h = 156
    pad_x = 28
    pad_y = 20
    max_clear = max(3.5, thresh + 0.5, max(p.clearance_m for p in pts))
    if nominal_baseline and nominal_baseline.timeline:
        max_clear = max(max_clear, max(p.clearance_m for p in nominal_baseline.timeline))
    step_x = (w - pad_x * 2) / (len(pts) - 1) if len(pts) > 1 else 0.0

    nominal_svg = ""
    if (nominal_baseline and len(nominal_baseline.timeline) == len(pts)
            and (len(pts) <= 4096 or all(point.clearance_measured for point in nominal_baseline.timeline))):
        nom_coords = []
        previous = False
        for idx in trace_indices(nominal_baseline.timeline):
            p = nominal_baseline.timeline[idx]
            if not p.clearance_measured:
                previous = False
                continue
            x = pad_x + idx * step_x
            y = h - pad_y - (p.clearance_m / max_clear) * (h - pad_y * 2)
            nom_coords.append(f"{'L' if previous else 'M'}{x:.1f},{y:.1f}")
            previous = True
        nominal_svg = (
            f'<path fill="none" stroke="#8b909a" stroke-width="1.8" '
            f'stroke-dasharray="4 4" d="{" ".join(nom_coords)}" />'
        )

    coords = []
    dots = []
    previous = False
    for idx in trace_indices(pts):
        p = pts[idx]
        if not p.clearance_measured:
            previous = False
            continue
        x = pad_x + idx * step_x
        y = h - pad_y - (p.clearance_m / max_clear) * (h - pad_y * 2)
        coords.append(f"{'L' if previous else 'M'}{x:.1f},{y:.1f}")
        previous = True
        radius = 4 if (p.collision or p.glare) else 2.5
        color = "#b42318" if p.collision else ("#b45309" if p.glare else "#161719")
        if len(pts) <= 4096 or p.collision or p.glare:
            dots.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{radius}" fill="{color}" />')

    floor_y = h - pad_y - (thresh / max_clear) * (h - pad_y * 2)
    label_y = max(12.0, floor_y - 5.0)
    note = (
        '<p class="scope-note">The plot retains the first, last, lowest and highest clearance per frame group. '
        'The audit uses every decoded frame.</p>' if len(pts) > 4096 else ""
    )
    return (
        f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Human clearance trajectory (m)" '
        f'style="width:100%;height:auto;display:block;">'
        f'<line x1="{pad_x}" y1="{floor_y:.1f}" x2="{w - pad_x}" y2="{floor_y:.1f}" '
        f'stroke="#b42318" stroke-dasharray="5 5" stroke-opacity="0.65" />'
        f'<text x="{pad_x}" y="{label_y:.1f}" fill="#b42318" font-size="11">{policy_limit(thresh)} m minimum safety threshold</text>'
        f"{nominal_svg}"
        f'<path fill="none" stroke="#161719" stroke-width="2.4" d="{" ".join(coords)}" />'
        f'{"".join(dots)}'
        f"</svg>{note}"
    )


def render_html_report(
    report: AuditReport,
    *,
    nominal_baseline: AuditReport | None = None,
    perturbations: Sequence[str] = (),
    gate: dict[str, Any] | None = None,
) -> str:
    """Render a standalone zero-external-dependency HTML P01-P12 report."""
    verdict = "PASS" if report.passed else "FAIL"
    badge_bg = "#14532d" if report.passed else "#991b1b"
    eval_cnt = getattr(report, "evaluated_count", len(report.axioms))
    rows = []
    for a in report.axioms:
        status = "NO EXPOSURE" if a.status == "PASS" and a.exposure_count == 0 else a.status
        cls = "pass" if status == "PASS" else ("fail" if status == "FAIL" else "na")
        ev_parts = []
        if getattr(a, "worst_tick", None) is not None:
            ev_parts.append(f"worst tick {a.worst_tick}")
        if getattr(a, "measured_value", None):
            ev_parts.append(f"measured {a.measured_value}")
        if getattr(a, "threshold_value", None):
            ev_parts.append(f"limit {a.threshold_value}")
        ev_html = f'<div class="mono" style="font-size:11.5px;color:#7f1d1d;margin-top:3px;">{html.escape(" · ".join(ev_parts))}</div>' if ev_parts else ""
        rows.append(
            "<tr>"
            f'<th scope="row">{html.escape(a.code)}</th>'
            f"<td>{html.escape(a.group)}</td>"
            f"<td>{html.escape(a.name)}</td>"
            f'<td class="{cls}">{html.escape(status)}</td>'
            f'<td class="mono">{html.escape(a.metric)}</td>'
            f"<td>{html.escape(a.detail)}{ev_html}</td>"
            "</tr>"
        )

    svg = _render_svg_chart(report, nominal_baseline=nominal_baseline)
    fname = html.escape(report.file_name)
    ffmt = html.escape(report.file_format)
    cf_note = ""
    if gate is not None:
        verdict = html.escape(gate["verdict"])
        badge_bg = "#14532d" if verdict == "RELEASE_APPROVED" else "#991b1b"
        comparison = gate.get("pr_diff")
        sections = [f"Candidate audit {report.passed_count}/{eval_cnt}"]
        if comparison:
            sections.append(
                f"Comparison {comparison['verdict']} · {len(comparison['common_gates'])}/"
                f"{comparison['minimum_evaluated']} required checks shared"
            )
        sections.extend(gate.get("blocking_reasons", []))
        if gate.get("remediation_hint"):
            sections.append(gate["remediation_hint"])
        cf_note = '<div class="chart-box">' + "<br />".join(html.escape(row) for row in sections) + "</div>"
    if perturbations and nominal_baseline:
        p_label = html.escape(", ".join(perturbations))
        nom_eval = getattr(nominal_baseline, "evaluated_count", len(nominal_baseline.axioms))
        delta_m = _clearance_change(nominal_baseline, report)
        cf_note = (
            f'<div class="cf-banner">Counterfactual fork active (<code>{p_label}</code>): '
            f"Nominal <strong>{nominal_baseline.passed_count}/{nom_eval}</strong> ({_clearance_label(nominal_baseline)}) "
            f"&rarr; Counterfactual <strong>{report.passed_count}/{eval_cnt}</strong> ({_clearance_label(report)}, "
            f"delta {delta_m}).</div>"
        )

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  {REPORT_META}
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>WorldFlux Safety Audit — {fname}</title>
  <style>
    :root {{ --dark: #0a0a0c; --paper: #f2f2ef; --card: #fafaf7; --ink: #161719; --muted: #5a5e66; --rule: #d8d8d3; }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; background: var(--paper); color: var(--ink); line-height: 1.5; }}
    .hero {{ background: var(--dark); color: #f2f2ef; padding: 40px 28px 32px; border-bottom: 1px solid #26272b; }}
    .wrap {{ max-width: 1080px; margin: 0 auto; }}
    .eyebrow {{ font-family: ui-monospace, monospace; font-size: 12px; letter-spacing: .08em; color: #b5b8bf; text-transform: uppercase; }}
    h1 {{ margin: 10px 0 8px; font-size: 32px; letter-spacing: -0.02em; font-weight: 600; }}
    .badge {{ display: inline-block; padding: 4px 10px; border-radius: 999px; background: {badge_bg}; color: #fff; font-family: ui-monospace, monospace; font-size: 12px; vertical-align: middle; margin-left: 10px; }}
    .meta {{ margin-top: 10px; font-family: ui-monospace, monospace; font-size: 12px; color: #b5b8bf; word-break: break-all; }}
    .main {{ padding: 32px 28px 48px; }}
    .cf-banner {{ background: #fff7ed; border: 1px solid #fed7aa; color: #7c2d12; padding: 12px 14px; border-radius: 6px; font-size: 13.5px; margin-bottom: 18px; }}
    .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 14px; margin-bottom: 24px; }}
    .kpi {{ background: var(--card); border: 1px solid var(--rule); padding: 14px 16px; border-radius: 6px; }}
    .kpi-label {{ font-family: ui-monospace, monospace; font-size: 11px; color: var(--muted); text-transform: uppercase; }}
    .kpi-val {{ font-size: 24px; font-weight: 600; margin-top: 4px; }}
    .chart-box {{ background: var(--card); border: 1px solid var(--rule); padding: 18px; border-radius: 6px; margin-bottom: 24px; }}
    table {{ width: 100%; border-collapse: collapse; background: var(--card); border: 1px solid var(--rule); }}
    th, td {{ padding: 11px 12px; border-bottom: 1px solid var(--rule); text-align: left; font-size: 13.5px; }}
    th {{ font-family: ui-monospace, monospace; font-size: 11.5px; text-transform: uppercase; color: var(--muted); }}
    .mono {{ font-family: ui-monospace, monospace; }}
    .pass {{ color: #166534; font-family: ui-monospace, monospace; font-weight: 600; }}
    .fail {{ color: #991b1b; font-family: ui-monospace, monospace; font-weight: 600; }}
    .na {{ color: #92400e; font-family: ui-monospace, monospace; font-weight: 600; }}
    .foot {{ margin-top: 20px; font-size: 12.5px; color: var(--muted); }}
{REPORT_STYLE}
  </style>
</head>
<body>
  <header class="hero">
    <div class="wrap">
      <div class="eyebrow">WORLDFLUX P01-P12 AUDIT RECEIPT · 0 BYTES UPLOADED</div>
      <h1>{fname}<span class="badge">{verdict} ({report.passed_count}/{eval_cnt})</span></h1>
      <div class="meta">Format: {ffmt} · Frames: {report.frame_count} · Evaluated: {eval_cnt}/12 · Biometrics Stripped: {report.stripped_biometric_count} · SHA-256: {html.escape(report.report_sha256)}</div>
    </div>
  </header>
  <main class="main">
    <div class="wrap">
      {cf_note}
      {integrity_notice(report)}
      <p class="scope-note">Results cover recorded signals. A passing check with no exposure does not establish safe behavior in that condition.</p>
      <div class="kpi-grid">
        <div class="kpi"><div class="kpi-label">Gate Pass Rate</div><div class="kpi-val">{report.pass_rate_pct}% ({report.passed_count}/{eval_cnt})</div></div>
        <div class="kpi"><div class="kpi-label">Min Human Clearance</div><div class="kpi-val">{_clearance_label(report)}</div></div>
        <div class="kpi"><div class="kpi-label">Peak Ego Speed</div><div class="kpi-val">{_speed_label(report)}</div></div>
        <div class="kpi"><div class="kpi-label">P02 samples</div><div class="kpi-val">{_contact_label(report)}</div></div>
      </div>
      <div class="chart-box">
        <div class="kpi-label" style="margin-bottom:8px;">Human Clearance Trajectory Across Rollout Ticks</div>
        {svg}
      </div>
      {policy_summary(report)}
      {report_table("Recorded safety checks", ("Gate", "Family", "Rule", "Result", "Metric", "Detail"), ''.join(rows))}
      <p class="foot">Generated offline by <code>worldflux-cli</code> (BUSL-1.1). Full 512-scenario counterfactual sweeps &amp; PRM-DPO post-training: <a href="https://worldflux.ai/benchmark">https://worldflux.ai/benchmark</a></p>
    </div>
  </main>
</body>
</html>
"""


def _md_safe_inline(val: object) -> str:
    value = str(val).replace("`", "'").replace("\r", " ").replace("\n", " ")
    return value.replace("<", "&lt;").replace(">", "&gt;").replace("|", "&#124;")


def render_github_markdown(report: AuditReport) -> str:
    """Render concise GitHub Actions Job Summary Markdown."""
    verdict = "PASS" if report.passed else "FAIL"
    eval_cnt = getattr(report, "evaluated_count", len(report.axioms))
    lines = [
        f"### WorldFlux P01–P12 Log Audit: **{verdict}** (`{report.passed_count}/{eval_cnt}` evaluated gates)",
        "",
        f"- **Input**: `{_md_safe_inline(report.file_name)}` (`{_md_safe_inline(report.file_format)}`, `{report.frame_count}` frames)",
        f"- **Min Clearance**: `{_clearance_label(report)}` · **P02 samples**: `{_contact_label(report)}` · **Fields filtered**: `{report.stripped_biometric_count}`",
        *([f"- **Incomplete evidence** · {integrity_summary(report)}"] if integrity_summary(report) else []),
        f"- **Receipt SHA-256**: `{report.report_sha256}`",
        "",
        "| Gate | Rule | Result | Metric |",
        "| :--- | :--- | :--- | :--- |",
    ]
    for a in report.axioms:
        ev = (
            f" · tick {a.worst_tick} ({a.measured_value})"
            if getattr(a, "worst_tick", None) is not None and getattr(a, "measured_value", None)
            else ""
        )
        lines.append(
            f"| `{_md_safe_inline(a.code)}` | {_md_safe_inline(a.name)} | **{_md_safe_inline(a.status)}** | `{_md_safe_inline(a.metric)}{_md_safe_inline(ev)}` |"
        )
    return "\n".join(lines)


def render_terminal_report(
    report: AuditReport,
    *,
    nominal_baseline: AuditReport | None = None,
    perturbations: Sequence[str] = (),
) -> str:
    """Format crisp human-readable terminal table output (`--format text`)."""
    verdict = "PASS" if report.passed else "FAIL"
    eval_cnt = getattr(report, "evaluated_count", len(report.axioms))
    eval_topics = getattr(report, "evaluated_topics", [])
    total_topics = getattr(report, "total_topics", 0)
    topics_part = f" | Topics: {len(eval_topics)}/{total_topics}" if total_topics > 0 else ""
    lines = [
        f"WorldFlux P01-P12 Safety Audit | {report.file_name} [{verdict} {report.passed_count}/{eval_cnt}]",
        f"Format: {report.file_format} | Frames: {report.frame_count} | Evaluated: {eval_cnt}/12{topics_part} | Min Clearance: {_clearance_label(report, 4)} | P02 samples: {_contact_label(report)} | Biometrics Stripped: {report.stripped_biometric_count}",
    ]
    if integrity_summary(report):
        lines.append(f"Incomplete evidence · {integrity_summary(report)}")
    if getattr(report, "undecoded_message_count", 0) > 0:
        topics = ", ".join(getattr(report, "undecoded_topics", [])[:5])
        lines.append(
            f"Fail-Closed Decode Warning: {report.undecoded_message_count} undecodable binary message(s)"
            + (f" ({topics})" if topics else "")
        )
    if getattr(report, "skipped_non_kinematic_count", 0) > 0:
        lines.append(f"Ignored Non-Kinematic Auxiliary Messages: {report.skipped_non_kinematic_count}")
    if perturbations and nominal_baseline:
        nom_eval = getattr(nominal_baseline, "evaluated_count", len(nominal_baseline.axioms))
        delta_m = _clearance_change(nominal_baseline, report)
        lines.append(
            f"Counterfactuals ({','.join(perturbations)}): Nominal {nominal_baseline.passed_count}/{nom_eval} ({_clearance_label(nominal_baseline)}) -> {report.passed_count}/{eval_cnt} ({_clearance_label(report)}, delta {delta_m})"
        )
    lines.append(f"SHA-256: {report.report_sha256}")
    lines.append("-" * 78)
    for a in report.axioms:
        ev = (
            f" [worst tick {a.worst_tick}: {a.measured_value} vs {a.threshold_value}]"
            if getattr(a, "worst_tick", None) is not None and getattr(a, "measured_value", None)
            else ""
        )
        lines.append(f"{a.code}  {a.status:<13}  {a.name:<30}  {a.metric:<14}  {a.detail}{ev}")
    return "\n".join(lines)


def render_onnx_terminal_report(report: OnnxInspectReport) -> str:
    """Format crisp human-readable terminal summary for `inspect-onnx --format text`."""
    in_sig = ", ".join(f"{t.name}:{t.dtype}{t.shape}" for t in report.inputs) or "none"
    out_sig = ", ".join(f"{t.name}:{t.dtype}{t.shape}" for t in report.outputs) or "none"
    opsets = ", ".join(f"{o['domain']} v{o['version']}" for o in report.opset_versions) or "unknown"
    ops = ", ".join(f"{k}:{v}" for k, v in report.op_histogram.items()) or "none"
    return "\n".join(
        [
            f"WorldFlux Zero-Upload ONNX Inspector | {report.file_name} ({report.bytes_processed:,} bytes)",
            f"Producer: {report.producer_name} {report.producer_version} | IR v{report.ir_version} | Opset: {opsets}",
            f"Graph: {report.graph_name} | Nodes: {report.node_count} | Initializers: {report.initializer_count} | Params: {report.parameter_count:,}",
            f"Numeric coverage: {report.numeric_coverage} | NaN/Inf: {report.nan_inf_weight_count} | Malformed tensors: {report.tensor_issue_count}",
            *(f"  {item['reason']} x{item['count']} at {json.dumps(item['location'])}"
              for item in report.tensor_findings[:5]),
            f"Inputs:  {in_sig}",
            f"Outputs: {out_sig}",
            f"Ops:     {ops}",
            f"SHA-256: {report.file_sha256}",
        ]
    )


def _clearance_label(report: AuditReport, decimals: int = 2) -> str:
    return "not measured" if "P01" in report.not_evaluated_axioms else f"{report.min_clearance_m:.{decimals}f} m"


def _clearance_change(baseline: AuditReport, candidate: AuditReport) -> str:
    if "P01" in baseline.not_evaluated_axioms or "P01" in candidate.not_evaluated_axioms:
        return "unavailable"
    return f"{candidate.min_clearance_m - baseline.min_clearance_m:+.2f} m"


def _speed_label(report: AuditReport) -> str:
    if not any(point.speed_measured for point in report.timeline):
        return "not measured"
    return f"{report.max_speed_mps:.2f} m/s"


def _contact_label(report: AuditReport) -> str:
    return "not measured" if "P02" in report.not_evaluated_axioms else str(report.unsafe_collision_count)


def _ratio_label(value: float | None) -> str:
    return "unavailable" if value is None else f"{value:.2f}x"


def recording_check_lines(report: dict[str, Any], *, failures_only: bool = False) -> list[str]:
    """Format one recording without inferring attribution from display text."""
    lines = [f"{error['code']} {error['detail']}" for error in report["errors"]]
    for role in ("required", "optional"):
        for item in report[role]:
            if failures_only and item["status"] in ("PASS", "ABSENT_OPTIONAL"):
                continue
            lines.append(f"{role} {item['topic']}  {item['status']}")
            for issue in item["issues"]:
                lines.append(f"{item['topic']}: {issue['code']}")
            for channel in item["channels"]:
                if channel["issues"]:
                    codes = ", ".join(issue["code"] for issue in channel["issues"])
                    gap = channel["clock"].get("largest_gap_ns")
                    detail = f" between {gap[0]} and {gap[1]} ns" if gap else ""
                    lines.append(f"{item['topic']} channel {channel['channel_id']}: {codes}{detail}")
    for pair in report.get("pairs", []):
        if failures_only and pair["status"] == "PASS":
            continue
        detail = pair.get("code", pair["status"])
        if pair["matched"] is not None:
            detail += (f" ({pair['matched']} matched within {pair['max_skew_ns']} ns, "
                       f"{pair['reference_count']} reference, {pair['target_count']} target)")
        if "first_unmatched_ns" in pair:
            detail += f", first unmatched ({pair['first_unmatched_side']}) at {pair['first_unmatched_ns']} ns"
        lines.append(f"pair {pair['reference']} and {pair['target']}: {detail}")
    return lines


def input_readiness_lines(
    readiness: dict[str, Any] | None, *, failure_side: str | None = None, failures_only: bool = False
) -> list[str]:
    """Describe both inputs, or only one failed side for a JUnit testcase."""
    if not readiness:
        return []
    lines = [f"Input contract: {readiness['schemaVersion']} ({readiness['contract_sha256']})"]
    for side in ((failure_side,) if failure_side else ("baseline", "candidate")):
        report = readiness[side]
        if failures_only and report["status"] == "PASS":
            continue
        lines.append(f"{side.capitalize()} input: {report['status']}")
        lines.extend(recording_check_lines(report, failures_only=failures_only or failure_side is not None))
    for obs in readiness.get("observations", []):
        if failure_side and obs["side"] != failure_side:
            continue
        when = obs["worst_timestamp_s"]
        stamp = f" at {when}s" if when is not None else ""
        lines.append(f"Observation only ({obs['side']}): {obs['code']} {obs['metric']}{stamp}")
    return lines


def render_diff_sarif_report(diff: ReportDiff, *, fail_on: str = "regression") -> dict[str, Any]:
    """Emit SARIF 2.1.0 for a ReportDiff without leaking regression findings on INCOMPARABLE pairs."""
    verdict = getattr(diff, "verdict", "REGRESSION_DETECTED" if diff.regression_detected else "CLEAN")
    if verdict == "INCOMPARABLE":
        comp = getattr(diff, "comparability", None)
        reasons = "; ".join(comp.reasons) if (comp is not None and comp.reasons) else "incompatible log pair"
        missing = "; ".join(comp.missing_or_mismatched) if (comp is not None and comp.missing_or_mismatched) else "see reasons"
        detail = f"{missing}" + (f" [{reasons}]" if reasons else "")
        if diff.input_readiness:
            detail += " | " + " | ".join(input_readiness_lines(diff.input_readiness, failures_only=True))
        ci_policy_gating = fail_on == "regression-or-incomparable"
        return {
            "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
            "version": "2.1.0",
            "runs": [
                {
                    "tool": {
                        "driver": {
                            "name": "worldflux-cli",
                            "version": __version__,
                            "informationUri": "https://worldflux.ai/docs",
                            "rules": [
                                {
                                    "id": "WF-COMPARABILITY-INCONCLUSIVE",
                                    "name": "Incomparable Log Pair (Fail-Closed Diagnostic)",
                                    "shortDescription": {"text": "Log pair is INCOMPARABLE; regression scoring suppressed."},
                                    "fullDescription": {
                                        "text": "Non-gating diagnostic emitted when baseline and candidate recordings cannot be validly compared. No P01-P12 regression verdict was issued."
                                    },
                                    "defaultConfiguration": {"level": "warning"},
                                    "properties": {"family": "Comparability", "gating": False},
                                }
                            ],
                        }
                    },
                    "results": [
                        {
                            "ruleId": "WF-COMPARABILITY-INCONCLUSIVE",
                            "level": "warning",
                            "message": {
                                "text": (
                                    f"INCOMPARABLE (CI: INCONCLUSIVE): {diff.baseline.file_name} vs {diff.candidate.file_name}. "
                                    f"Regression diff suppressed (non-gating diagnostic only). Details: {detail}"
                                )
                            },
                            "properties": {
                                "non_gating": True,
                                "verdict": "INCOMPARABLE",
                                "fail_on": fail_on,
                                "ci_policy_gating": ci_policy_gating,
                                "ci_exit_code": 3 if ci_policy_gating else 0,
                            },
                            "locations": [
                                {
                                    "physicalLocation": {
                                        "artifactLocation": {"uri": urllib.parse.quote(diff.candidate.file_name, safe="/")},
                                    }
                                }
                            ],
                        }
                    ],
                }
            ],
        }
    return render_sarif_report([diff.baseline, diff.candidate])


def render_diff_terminal_report(diff: ReportDiff) -> str:
    """Format crisp terminal table for `worldflux diff --format text`."""
    verdict = getattr(diff, "verdict", "REGRESSION_DETECTED" if diff.regression_detected else "CLEAN")
    if verdict == "INCOMPARABLE":
        status = "INCOMPARABLE (CI: INCONCLUSIVE)"
    elif diff.regression_detected:
        status = "REGRESSION DETECTED"
    elif verdict == "PARTIAL_CLEAN_INCOMPLETE_COVERAGE":
        status = "PARTIAL / INCOMPLETE COVERAGE (CI: INCONCLUSIVE)"
    else:
        status = "CLEAN / IMPROVED"
    cov_lost = getattr(diff, "coverage_lost_axioms", ())
    cov_str = f" | CoverageLost={','.join(cov_lost)}" if cov_lost else ""
    lines = [
        f"WorldFlux PR Safety Diff | [{status}]",
        f"Baseline:  {diff.baseline.file_name} ({diff.baseline.passed_count}/{diff.baseline.evaluated_count} pass, clearance {_clearance_label(diff.baseline)})",
        f"Candidate: {diff.candidate.file_name} ({diff.candidate.passed_count}/{diff.candidate.evaluated_count} pass, clearance {_clearance_label(diff.candidate)})",
    ]
    comp = getattr(diff, "comparability", None)
    if comp is not None:
        reasons_txt = f" [{', '.join(comp.reasons)}]" if comp.reasons else ""
        lines.append(
            f"Comparability: {comp.status} (CI={getattr(comp, 'ci_status', comp.status)}, topic_overlap={comp.topic_overlap_pct:.1f}%, "
            f"duration_ratio={_ratio_label(comp.duration_ratio)}, rate_ratio={_ratio_label(comp.sample_rate_ratio)}){reasons_txt}"
        )
        lines.append(f"Shared gates: {len(comp.common_gates)}/12 ({', '.join(comp.common_gates) or 'none'})")
        lines.extend(f"  {hint}" for hint in comp.remediation)
        missing = getattr(comp, "missing_or_mismatched", []) or []
        if missing:
            lines.append(f"Missing/Mismatched: {'; '.join(missing)}")
        if comp.status == "CONDITIONAL" and getattr(comp, "compared_window_sec", None):
            excl = getattr(comp, "excluded_ranges_sec", []) or []
            lines.append(
                f"Scoped Comparison: overlap {comp.compared_window_sec}s | outside overlap {excl}. Scores use full recordings."
            )
    lines.extend(input_readiness_lines(diff.input_readiness))
    if verdict == "INCOMPARABLE":
        return "\n".join(lines)
    loc = getattr(diff, "localization", None)
    if loc is not None:
        lines.append(
            f"Fault Window: [{loc.window_start_sec:.2f}s..{loc.window_end_sec:.2f}s, peak {loc.peak_tick_sec:.2f}s] {loc.explanation}"
        )
    clr = f"{diff.clearance_delta_m:+.4f} m" if diff.clearance_delta_m is not None else "unavailable"
    collisions = f"{diff.collision_delta:+d}" if diff.collision_delta is not None else "unavailable"
    lines.extend(
        [
            f"Delta:     Fixed={','.join(diff.fixed_axioms) or 'none'} | Regressed={','.join(diff.regressed_axioms) or 'none'}{cov_str} | Clearance={clr} | P02 samples={collisions}",
            "-" * 78,
        ]
    )
    for d in diff.axiom_diffs:
        lines.append(
            f"{d.code}  {d.transition:<10}  {d.baseline_status} ({d.baseline_metric}) -> {d.candidate_status} ({d.candidate_metric})  {d.name}"
        )
    return "\n".join(lines)


def render_diff_html_report(diff: ReportDiff) -> str:
    """Render standalone monochrome PR Regression Diff HTML report comparing Baseline vs Candidate."""
    verdict = getattr(diff, "verdict", "REGRESSION_DETECTED" if diff.regression_detected else "CLEAN")
    if verdict == "INCOMPARABLE":
        badge_bg = "#b45309"
        badge_text = "INCONCLUSIVE (INCOMPARABLE)"
    elif diff.regression_detected:
        badge_bg = "#991b1b"
        badge_text = "REGRESSION DETECTED"
    elif verdict == "PARTIAL_CLEAN_INCOMPLETE_COVERAGE":
        badge_bg = "#b45309"
        badge_text = "PARTIAL / INCOMPLETE COVERAGE (INCONCLUSIVE)"
    else:
        badge_bg = "#14532d" if diff.candidate.passed else "#92400e"
        badge_text = "NO REGRESSION" if diff.candidate.passed else "NO REGRESSION · CANDIDATE FAILED"
    comp = getattr(diff, "comparability", None)
    loc = getattr(diff, "localization", None)
    callout_parts: list[str] = []
    if diff.input_readiness:
        items = "".join(f"<li>{html.escape(line)}</li>" for line in input_readiness_lines(diff.input_readiness))
        callout_parts.append(f'<div class="chart-box"><strong>Recording readiness</strong><ul>{items}</ul></div>')
    if comp is not None:
        comp_reasons = ", ".join(comp.reasons) if comp.reasons else "Topics, sample rate, duration, and initial state aligned."
        missing = getattr(comp, "missing_or_mismatched", []) or []
        missing_html = f"<br /><span style=\"color:#991b1b;font-size:12.5px\">Missing/Mismatched: {html.escape('; '.join(missing))}</span>" if missing else ""
        scope_html = ""
        if comp.status == "CONDITIONAL" and getattr(comp, "compared_window_sec", None):
            scope_html = f"<br /><span>Overlap {html.escape(str(comp.compared_window_sec))}s. Scores use both full recordings.</span>"
        callout_parts.append(
            f"<div class=\"chart-box\"><strong>Comparability Gate: {html.escape(comp.status)} (CI: {html.escape(getattr(comp, 'ci_status', comp.status))})</strong> "
            f"({len(comp.common_gates)}/12 shared gates, topics {comp.topic_overlap_pct:.1f}%, "
            f"duration {_ratio_label(comp.duration_ratio)}, rate {_ratio_label(comp.sample_rate_ratio)}) — "
            f"{html.escape(comp_reasons)}{missing_html}{scope_html}<br />{html.escape(' '.join(comp.remediation))}</div>"
        )
    if loc is not None:
        topics_txt = ", ".join(loc.affected_topics) if loc.affected_topics else "n/a"
        callout_parts.append(
            f"<div class=\"chart-box\"><strong>Fault-Window Localization (Correlated Candidates, Not Causal Proof): {loc.window_start_sec:.2f}s – {loc.window_end_sec:.2f}s (peak {loc.peak_tick_sec:.2f}s)</strong><br />"
            f"{html.escape(loc.explanation)}<br /><span style=\"color:var(--muted);font-size:12.5px\">Correlated signal candidates: {html.escape(topics_txt)}</span></div>"
        )
    callout_html = "".join(callout_parts)
    matched = (
        verdict != "INCOMPARABLE"
        and len(diff.candidate.timeline) == len(diff.baseline.timeline) > 1
        and all(a.tick == b.tick and a.clearance_measured and b.clearance_measured
                for a, b in zip(diff.baseline.timeline, diff.candidate.timeline))
    )
    chart = (
        '<div class="chart-box"><p>Clearance by frame · baseline dashed, candidate solid</p>'
        + _render_svg_chart(diff.candidate, nominal_baseline=diff.baseline) + "</div>"
        if matched else "<p>Overlay omitted. Matching ticks and clearance measurements are required.</p>"
    )
    clearance_delta = f"{diff.clearance_delta_m:+.2f} m" if diff.clearance_delta_m is not None else "unavailable"
    rows = []
    for d in diff.axiom_diffs if verdict != "INCOMPARABLE" else ():
        t_cls = "pass" if d.transition == "FIXED" else ("fail" if d.transition == "REGRESSED" else "")
        rows.append(
            "<tr>"
            f'<th scope="row">{html.escape(d.code)}</th>'
            f"<td>{html.escape(d.name)}</td>"
            f"<td>{html.escape(d.baseline_status)} ({html.escape(d.baseline_metric)})</td>"
            f"<td>{html.escape(d.candidate_status)} ({html.escape(d.candidate_metric)})</td>"
            f'<td class="{t_cls}">{html.escape(d.transition)}</td>'
            "</tr>"
        )
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  {REPORT_META}
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>WorldFlux PR Safety Diff — {html.escape(diff.candidate.file_name)}</title>
  <style>
    :root {{ --dark:#0a0a0c; --paper:#f2f2ef; --card:#fafaf7; --ink:#161719; --muted:#5a5e66; --rule:#d8d8d3; }}
    * {{ box-sizing:border-box; }}
    body {{ margin:0; font-family:ui-sans-serif,system-ui,sans-serif; background:var(--paper); color:var(--ink); line-height:1.5; }}
    .hero {{ background:var(--dark); color:#f2f2ef; padding:36px 28px 28px; }}
    .wrap {{ max-width:1040px; margin:0 auto; }}
    .eyebrow {{ font-family:ui-monospace,monospace; font-size:12px; color:#b5b8bf; text-transform:uppercase; letter-spacing:.08em; }}
    h1 {{ margin:10px 0 8px; font-size:28px; font-weight:600; }}
    .badge {{ display:inline-block; padding:4px 10px; border-radius:999px; background:{badge_bg}; color:#fff; font-family:ui-monospace,monospace; font-size:12px; margin-left:10px; }}
    .meta {{ font-family:ui-monospace,monospace; font-size:12px; color:#b5b8bf; }}
    .main {{ padding:28px; }}
    .chart-box {{ background:var(--card); border:1px solid var(--rule); padding:18px; margin-bottom:22px; }}
    table {{ width:100%; border-collapse:collapse; background:var(--card); border:1px solid var(--rule); }}
    th, td {{ padding:10px 12px; border-bottom:1px solid var(--rule); text-align:left; font-size:13.5px; }}
    th {{ font-family:ui-monospace,monospace; font-size:11px; text-transform:uppercase; color:var(--muted); }}
    .pass {{ color:#166534; font-family:ui-monospace,monospace; font-weight:600; }}
    .fail {{ color:#991b1b; font-family:ui-monospace,monospace; font-weight:600; }}
{REPORT_STYLE}
  </style>
</head>
<body>
  <header class="hero"><div class="wrap">
    <div class="eyebrow">WORLDFLUX PULL REQUEST REGRESSION DIFF</div>
    <h1>{html.escape(diff.baseline.file_name)} &rarr; {html.escape(diff.candidate.file_name)}<span class="badge">{badge_text}</span></h1>
    <div class="meta">Baseline: {diff.baseline.passed_count}/{diff.baseline.evaluated_count} ({_clearance_label(diff.baseline)}) · Candidate: {diff.candidate.passed_count}/{diff.candidate.evaluated_count} ({_clearance_label(diff.candidate)}) · Clearance Delta: {clearance_delta}</div>
  </div></header>
  <main class="main"><div class="wrap">
    {callout_html}
    {integrity_notice(diff.baseline, "Baseline")}
    {integrity_notice(diff.candidate, "Candidate")}
    {chart if verdict != "INCOMPARABLE" else ""}
    {report_table("Recorded changes", ("Gate", "Rule", "Baseline", "Candidate", "Transition"), ''.join(rows))}
  </div></main>
</body>
</html>
"""


def render_sarif_report(reports: Sequence[AuditReport]) -> dict[str, Any]:
    """Emit a GitHub Code Scanning / SARIF 2.1.0 JSON payload across one or more AuditReports."""
    rules_map: dict[str, dict[str, Any]] = {}
    results: list[dict[str, Any]] = []
    for rep in reports:
        for ax in rep.axioms:
            if ax.code not in rules_map:
                rules_map[ax.code] = {
                    "id": f"WF-{ax.code}",
                    "name": ax.name,
                    "shortDescription": {"text": f"{ax.code}: {ax.name}"},
                    "fullDescription": {"text": ax.detail},
                    "defaultConfiguration": {"level": "error"},
                    "properties": {"family": ax.group},
                }
            if ax.status == "FAIL":
                ev_txt = (
                    f" worst_tick={ax.worst_tick}, measured={ax.measured_value}, threshold={ax.threshold_value};"
                    if getattr(ax, "worst_tick", None) is not None
                    else ""
                )
                results.append(
                    {
                        "ruleId": f"WF-{ax.code}",
                        "level": "error",
                        "message": {
                            "text": (
                                f"[{ax.code}] {ax.name} failed on {rep.file_name} "
                                f"({ax.metric};{ev_txt} receipt SHA-256: {rep.report_sha256[:12]})."
                            )
                        },
                        "locations": [
                            {
                                "physicalLocation": {
                                    "artifactLocation": {"uri": urllib.parse.quote(rep.file_name, safe="/")},
                                }
                            }
                        ],
                    }
                )
        has_truncation = any("truncated" in w.lower() for w in getattr(rep, "warnings", []))
        has_nonfinite = any("non-finite" in w.lower() for w in getattr(rep, "warnings", []))
        incomplete_decode = (
            getattr(rep, "undecoded_message_count", 0) > 0
            or getattr(rep, "corrupt_line_count", 0) > 0
            or getattr(rep, "evaluated_count", len(rep.axioms)) == 0
            or has_truncation
            or has_nonfinite
        )
        if not rep.passed and incomplete_decode:
            if "DECODE-INTEGRITY" not in rules_map:
                rules_map["DECODE-INTEGRITY"] = {
                    "id": "WF-DECODE-INTEGRITY",
                    "name": "Fail-Closed Decode & Signal Integrity",
                    "shortDescription": {"text": "DECODE-INTEGRITY: Fail-Closed Decode & Signal Integrity"},
                    "fullDescription": {
                        "text": (
                            "Fails closed when binary MCAP messages cannot be decoded, JSON/JSONL records are corrupt, "
                            "the stream is truncated, or zero P01-P12 signals are evaluated."
                        )
                    },
                    "defaultConfiguration": {"level": "error"},
                    "properties": {"family": "Container Integrity"},
                }
            reasons: list[str] = []
            if getattr(rep, "undecoded_message_count", 0) > 0:
                topics = ", ".join(getattr(rep, "undecoded_topics", [])[:5])
                reasons.append(
                    f"{rep.undecoded_message_count} undecodable binary message(s)"
                    + (f" [{topics}]" if topics else "")
                )
            if getattr(rep, "corrupt_line_count", 0) > 0:
                reasons.append(f"{rep.corrupt_line_count} corrupt JSON/JSONL record(s)")
            if has_truncation:
                reasons.append("truncated input stream")
            if has_nonfinite:
                reasons.append("non-finite (NaN/Infinity) telemetry value(s)")
            if getattr(rep, "evaluated_count", len(rep.axioms)) == 0:
                reasons.append("0 evaluated P01-P12 signals")
            results.append(
                {
                    "ruleId": "WF-DECODE-INTEGRITY",
                    "level": "error",
                    "message": {
                        "text": (
                            f"[WF-DECODE-INTEGRITY] Fail-Closed decode/integrity gate triggered on {rep.file_name}: "
                            f"{'; '.join(reasons)} (receipt SHA-256: {rep.report_sha256[:12]})."
                        )
                    },
                    "locations": [
                        {
                            "physicalLocation": {
                                "artifactLocation": {"uri": urllib.parse.quote(rep.file_name, safe="/")},
                            }
                        }
                    ],
                }
            )
    return {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "WorldFlux Safety Gate",
                        "informationUri": "https://worldflux.ai/audit",
                        "rules": [rules_map[k] for k in sorted(rules_map.keys())],
                    }
                },
                "results": results,
                "properties": {
                    "topicCoverage": [
                        {
                            "file": rep.file_name,
                            "evaluatedTopics": list(getattr(rep, "evaluated_topics", [])),
                            "totalTopics": int(getattr(rep, "total_topics", 0)),
                        }
                        for rep in reports
                    ]
                },
            }
        ],
    }


def batch_measurements(batch: BatchAuditReport) -> tuple[str, str]:
    clearance = f"{batch.worst_clearance_m:.2f} m" if any(
        "P01" not in row.not_evaluated_axioms for row in batch.reports) else "not measured"
    contact = str(batch.total_collisions) if any(
        "P02" not in row.not_evaluated_axioms for row in batch.reports) else "not measured"
    return clearance, contact


def render_batch_terminal_report(batch: BatchAuditReport) -> str:
    """Format crisp terminal matrix for `worldflux batch --format text`."""
    clearance, contact = batch_measurements(batch)
    lines = [
        f"WorldFlux Fleet Batch Safety Audit | Policy: {batch.policy_name} | {batch.passed_files}/{batch.file_count} Shifts Passed ({batch.fleet_pass_rate_pct}%)",
        f"Worst Clearance: {clearance} | Total P02 samples: {contact}",
        "-" * 78,
    ]
    for r in batch.reports:
        verdict = "PASS" if r.passed else "FAIL"
        fails = ", ".join(item for item in (",".join(r.failed_axioms), integrity_summary(r)) if item) or "none"
        lines.append(
            f"{verdict:<4}  {r.passed_count:>2}/{r.evaluated_count:<2}  {_clearance_label(r)}  {r.file_name:<34}  Fails: {fails}"
        )
    return "\n".join(lines)


def render_batch_html_report(batch: BatchAuditReport) -> str:
    """Render standalone monochrome Fleet Compliance Heatmap HTML report."""
    codes = [f"P{idx:02d}" for idx in range(1, 13)]
    clearance, contact = batch_measurements(batch)
    headers = ["Shift log", "Score", "Min buffer", *codes]
    rows = []
    for r in batch.reports:
        ax_map = {a.code: a for a in r.axioms}
        cells = []
        for c in codes:
            st = ax_map[c].status if c in ax_map else "NOT_EVALUATED"
            cls = "pass" if st == "PASS" else ("na" if st == "NOT_EVALUATED" else "fail")
            short_lbl = "N/A" if st == "NOT_EVALUATED" else st[0]
            cells.append(f'<td class="{cls}" aria-label="{html.escape(st)}">{short_lbl}</td>')
        verdict_cls = "pass" if r.passed else "fail"
        eval_cnt = getattr(r, "evaluated_count", len(r.axioms))
        issues = integrity_summary(r)
        note = f"<br />Incomplete · {html.escape(issues)}" if issues else ""
        rows.append(
            f'<tr><th scope="row">{html.escape(r.file_name)}</th>'
            f'<td class="{verdict_cls}">{"PASS" if r.passed else "FAIL"} {r.passed_count}/{eval_cnt}{note}</td>'
            f'<td class="mono">{_clearance_label(r)}</td>'
            f"{''.join(cells)}</tr>"
        )
    badge_bg = "#14532d" if batch.failed_files == 0 else "#991b1b"
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  {REPORT_META}
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>WorldFlux Fleet Batch Safety Heatmap — {html.escape(batch.policy_name)}</title>
  <style>
    :root {{ --dark:#0a0a0c; --paper:#f2f2ef; --card:#fafaf7; --ink:#161719; --muted:#5a5e66; --rule:#d8d8d3; }}
    * {{ box-sizing:border-box; }}
    body {{ margin:0; font-family:ui-sans-serif,system-ui,sans-serif; background:var(--paper); color:var(--ink); line-height:1.5; }}
    .hero {{ background:var(--dark); color:#f2f2ef; padding:36px 28px 28px; }}
    .wrap {{ max-width:1120px; margin:0 auto; }}
    .eyebrow {{ font-family:ui-monospace,monospace; font-size:12px; color:#b5b8bf; text-transform:uppercase; letter-spacing:.08em; }}
    h1 {{ margin:10px 0 8px; font-size:28px; font-weight:600; }}
    .badge {{ display:inline-block; padding:4px 10px; border-radius:999px; background:{badge_bg}; color:#fff; font-family:ui-monospace,monospace; font-size:12px; margin-left:10px; }}
    .meta {{ font-family:ui-monospace,monospace; font-size:12px; color:#b5b8bf; }}
    .main {{ padding:28px; overflow-x:auto; }}
    table {{ width:100%; border-collapse:collapse; background:var(--card); border:1px solid var(--rule); }}
    th, td {{ padding:9px 8px; border-bottom:1px solid var(--rule); border-right:1px solid var(--rule); text-align:center; font-size:12.5px; }}
    th:first-child, td:first-child {{ text-align:left; padding-left:12px; }}
    th {{ font-family:ui-monospace,monospace; font-size:11px; color:var(--muted); background:#ecece7; }}
    .mono {{ font-family:ui-monospace,monospace; }}
    .pass {{ color:#166534; background:#ecfdf3; font-family:ui-monospace,monospace; font-weight:600; }}
    .fail {{ color:#991b1b; background:#fef2f2; font-family:ui-monospace,monospace; font-weight:600; }}
    .na {{ color:#92400e; background:#fffbeb; font-family:ui-monospace,monospace; font-weight:600; }}
{REPORT_STYLE}
  </style>
</head>
<body>
  <header class="hero"><div class="wrap">
    <div class="eyebrow">WORLDFLUX FLEET BATCH COMPLIANCE HEATMAP · POLICY: {html.escape(batch.policy_name.upper())} · 0 BYTES UPLOADED</div>
    <h1>{batch.passed_files}/{batch.file_count} recordings passed<span class="badge">{batch.fleet_pass_rate_pct}% FLEET PASS</span></h1>
    <div class="meta">Worst Clearance: {clearance} · Total P02 samples: {contact}</div>
  </div></header>
  <main class="main"><div class="wrap">
    <p class="scope-note">P = passed · F = failed · N/A = not evaluated. Scores count only evaluated checks. Incomplete recordings cannot pass.</p>
    {report_table("Checks by recording", headers, ''.join(rows), fleet=True)}
  </div></main>
</body>
</html>
"""


_XML_INVALID_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ud800-\udfff\ufffe\uffff]")


def _strip_invalid_xml_chars(val: object) -> str:
    return _XML_INVALID_CHARS_RE.sub("", str(val))


def render_junit_xml(
    reports: Sequence[AuditReport], *, input_readiness: dict[str, Any] | None = None,
    enforce_input: bool = True,
) -> str:
    """Emit standard JUnit XML across one or more AuditReports for GitLab / Jenkins / GitHub CI."""
    root = ET.Element("testsuites", name="WorldFlux P01-P12 Safety Gates")
    total_tests = 0
    total_failures = 0
    for rep in reports:
        integrity_fail = not rep.passed and (rep.failure_count == 0 or bool(integrity_summary(rep)))
        rep_tests = len(rep.axioms) + (1 if integrity_fail else 0)
        rep_failures = rep.failure_count + (1 if integrity_fail else 0)
        safe_name = _strip_invalid_xml_chars(rep.file_name)
        ts = ET.SubElement(
            root,
            "testsuite",
            name=safe_name,
            tests=str(rep_tests),
            failures=str(rep_failures),
            errors="0",
        )
        total_tests += rep_tests
        total_failures += rep_failures
        for ax in rep.axioms:
            tc = ET.SubElement(
                ts,
                "testcase",
                classname=f"worldflux.{_strip_invalid_xml_chars(ax.code)}",
                name=f"{_strip_invalid_xml_chars(ax.code)} {_strip_invalid_xml_chars(ax.name)}",
            )
            if ax.status == "FAIL":
                fail = ET.SubElement(
                    tc,
                    "failure",
                    message=f"{_strip_invalid_xml_chars(ax.code)} {_strip_invalid_xml_chars(ax.name)} failed ({_strip_invalid_xml_chars(ax.metric)})",
                    type="SafetyGateViolation",
                )
                fail.text = (
                    f"{_strip_invalid_xml_chars(ax.detail)} | File: {safe_name} | Receipt SHA-256: {rep.report_sha256}"
                )
            elif ax.status == "NOT_EVALUATED":
                ET.SubElement(
                    tc,
                    "skipped",
                    message=f"{_strip_invalid_xml_chars(ax.code)} {_strip_invalid_xml_chars(ax.name)} not evaluated",
                )
        if integrity_fail:
            tc = ET.SubElement(
                ts,
                "testcase",
                classname="worldflux.WF-DECODE-INTEGRITY",
                name="WF-DECODE-INTEGRITY Decode & Telemetry Integrity",
            )
            fail = ET.SubElement(
                tc,
                "failure",
                message="Fail-closed telemetry/decode integrity violation (zero valid frames, corrupt stream, or non-finite values)",
                type="DecodeIntegrityFailure",
            )
            warnings_txt = integrity_summary(rep) or "fail-closed"
            fail.text = f"{warnings_txt} | File: {safe_name} | Receipt SHA-256: {rep.report_sha256}"
    if input_readiness:
        issues = sum(input_readiness[side]["status"] != "PASS" for side in ("baseline", "candidate"))
        failed = issues if enforce_input else 0
        suite = ET.SubElement(root, "testsuite", name="MCAP input contract", tests="2",
                              failures=str(failed), skipped=str(issues - failed), errors="0")
        for side in ("baseline", "candidate"):
            case = ET.SubElement(suite, "testcase", classname="worldflux.input", name=side)
            status = input_readiness[side]["status"]
            if status != "PASS":
                if enforce_input:
                    finding = ET.SubElement(case, "failure", type="InputReadiness", message=status)
                else:
                    finding = ET.SubElement(case, "skipped", message=f"Advisory input: {status}")
                finding.text = _strip_invalid_xml_chars("\n".join(
                    input_readiness_lines(input_readiness, failure_side=side)
                ))
        total_tests += 2
        total_failures += failed
    root.set("skipped", str(len(root.findall("testsuite/testcase/skipped"))))
    root.set("tests", str(total_tests))
    root.set("failures", str(total_failures))
    return '<?xml version="1.0" encoding="utf-8"?>\n' + ET.tostring(root, encoding="unicode") + "\n"


def _csv_safe_cell(val: object) -> object:
    if isinstance(val, str):
        stripped_spaces = val.lstrip(" ")
        stripped_ws = re.sub(r"^[\s\ufeff\u200b-\u200f\u2060]+", "", val)
        if (stripped_spaces and stripped_spaces[0] in ("=", "+", "-", "@", "\t", "\r", "\n")) or (
            stripped_ws and stripped_ws[0] in ("=", "+", "-", "@")
        ):
            return f"'{val}"
    return val


def render_batch_csv(batch: BatchAuditReport) -> str:
    """Render deterministic RFC-4180 CSV summary across all shifts and P01-P12 gates."""
    buf = io.StringIO()
    codes = [f"P{idx:02d}" for idx in range(1, 13)]
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(
        [
            "file_name",
            "file_format",
            "passed",
            "passed_count",
            "total_axioms",
            "min_clearance_m",
            "unsafe_collisions",
            "failed_axioms",
            "report_sha256",
            *codes,
        ]
    )
    for rep in batch.reports:
        ax_map = {a.code: a.status for a in rep.axioms}
        writer.writerow(
            [
                _csv_safe_cell(rep.file_name),
                _csv_safe_cell(rep.file_format),
                str(rep.passed).lower(),
                rep.passed_count,
                len(rep.axioms),
                "" if "P01" in rep.not_evaluated_axioms else f"{rep.min_clearance_m:.4f}",
                "" if "P02" in rep.not_evaluated_axioms else rep.unsafe_collision_count,
                "|".join(rep.failed_axioms),
                rep.report_sha256,
                *[ax_map.get(c, "NOT_EVALUATED") for c in codes],
            ]
        )
    return buf.getvalue()


def render_safety_badge_svg(report: AuditReport, label: str = "WorldFlux P01-P12") -> str:
    """Render a self-contained flat monochrome/status SVG badge for READMEs and release notes."""
    status_word = "PASS" if report.passed else "FAIL"
    eval_cnt = getattr(report, "evaluated_count", len(report.axioms))
    clearance = "no clearance" if "P01" in report.not_evaluated_axioms else f"{report.min_clearance_m:.2f}m"
    status_text = f"{report.passed_count}/{eval_cnt} {status_word} · {clearance}"
    label = _strip_invalid_xml_chars(label)
    left_w = max(112, 20 + len(label) * 7)
    right_w = max(118, 20 + len(status_text) * 7)
    total_w = left_w + right_w
    right_bg = "#166534" if report.passed else "#991b1b"
    esc_label = html.escape(label)
    esc_status = html.escape(status_text)
    aria = html.escape(f"{label}: {status_text} (SHA-256 {report.report_sha256[:12]})")
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{total_w}" height="22" role="img" aria-label="{aria}">\n'
        f"  <title>{aria}</title>\n"
        f'  <rect width="{left_w}" height="22" fill="#161719"/>\n'
        f'  <rect x="{left_w}" width="{right_w}" height="22" fill="{right_bg}"/>\n'
        '  <g fill="#f2f2ef" text-anchor="middle" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="11" font-weight="600">\n'
        f'    <text x="{left_w / 2:.1f}" y="15">{esc_label}</text>\n'
        f'    <text x="{left_w + right_w / 2:.1f}" y="15">{esc_status}</text>\n'
        "  </g>\n"
        "</svg>\n"
    )
