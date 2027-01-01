"""Offline-only report markup. Rows are assembled from escaped cells by the caller."""

from __future__ import annotations

from contextlib import ExitStack, suppress
import html
import os
from pathlib import Path
import shutil
import stat
import tempfile
from typing import Iterator, Sequence

from .evaluator import AuditReport, TimelineSample


REPORT_META = """<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'" />
<meta name="referrer" content="no-referrer" />"""
REPORT_STYLE = """
  html { color-scheme: light; }
  body { overflow-wrap:anywhere; font-variant-numeric:tabular-nums; }
  .wrap, .main, .chart-box, .kpi, .meta, h1 { min-width:0; max-width:100%; }
  .wrap { max-width:1120px; }
  .main { overflow-x:visible; }
  .hero, .main { padding-inline:clamp(12px,3.2vw,32px); }
  h1 { line-height:1.25; font-size:clamp(22px,3vw,30px); }
  h2 { font-size:18px; line-height:1.35; margin:0 0 8px; }
  .badge { max-width:100%; margin:8px 0 0 8px; }
  .main svg { display:block; width:100%; max-width:100%; height:auto; }
  .meta, .mono, code { overflow-wrap:anywhere; }
  .scope-note { font-size:14px; color:#41454e; margin:0 0 20px; }
  .integrity { background:#fff4e5; border:1px solid #d9af7b; border-inline-start:4px solid #8d3e05;
    color:#733106; padding:12px 16px; margin:0 0 20px; font-size:14px; }
  .audit-policy { margin:0 0 22px; border-block:1px solid var(--rule); padding-block:14px; }
  .audit-policy dl { display:grid; grid-template-columns:repeat(auto-fit,minmax(min(200px,100%),1fr));
    gap:10px 18px; margin:0; }
  .audit-policy dt { font-size:13px; color:#42464e; }
  .audit-policy dd { margin:0; font:600 14px/1.5 ui-monospace, monospace; }
  .grid-region { width:100%; max-width:100%; overflow:auto; overscroll-behavior-inline:contain;
    border:1px solid var(--rule); background:var(--card); }
  .grid-region:focus-visible, a:focus-visible { outline:3px solid #0c56a1; outline-offset:3px; }
  .grid-region table { min-width:760px; border:none; }
  .grid-region.fleet table { min-width:1010px; }
  .grid-region caption { padding:14px 12px; text-align:left; font-size:16px; font-weight:700; }
  .grid-region thead th { color:#353940; background:#ecece7; }
  .grid-region th[scope="row"] { text-transform:none; color:#161719; font-size:13px; background:#fafaf7; }
  .grid-region tr > :first-child { position:sticky; left:0; box-shadow:1px 0 var(--rule); }
  .grid-region.fleet tr > :first-child { width:165px; max-width:165px; }
  .grid-region td { vertical-align:top; }
  .grid-region tr:nth-child(even) > :not(.pass):not(.fail):not(.na) { background:#f2f3ef; }
  .grid-note { margin:10px 0 0; font-size:13px; color:#474b51; }
  @media (min-width:1150px) { .grid-note { display:none; } }
  @media (max-width:680px) {
    .hero, .main { padding-block:18px; }
    .badge { display:table; margin:10px 0 0; }
    .kpi-grid { grid-template-columns:repeat(2,minmax(0,1fr)); gap:8px; }
    .kpi, .chart-box { padding:12px; }
    .kpi-val { font-size:18px; }
    .grid-region.fleet tr > :first-child { width:112px; max-width:112px; }
  }
  @media print {
    @page { size:auto; margin:12mm; }
    body, .hero, .badge, .wrap, .main, .meta, .eyebrow, .grid-region, .integrity {
      color:#111; background:white; overflow:visible; }
    .badge { border:1px solid; }
    .hero, .main { padding:10px 0; }
    h1 { font-size:16pt; }
    .grid-region table, .grid-region.fleet table { width:100%; min-width:0; table-layout:fixed; }
    .grid-region tr > :first-child { position:static; width:11%; box-shadow:none; }
    .grid-region.fleet tr > :first-child { width:17%; }
    .grid-region th, .grid-region td, .grid-region th[scope="row"] { font-size:8pt; padding:4px; color:#111; }
    .grid-region.fleet th, .grid-region.fleet td { padding:2px; font-size:7pt; }
    tr, .kpi, .chart-box, .integrity { break-inside:avoid; }
    .grid-note { display:none; }
  }
"""


def trace_indices(points: Sequence[TimelineSample]) -> Iterator[int]:
    """Bound static SVG size while retaining both extrema and boundaries of each frame bin."""
    if len(points) <= 4096:
        yield from range(len(points))
        return
    step = (len(points) + 767) // 768
    for start in range(0, len(points), step):
        end = min(start + step, len(points))
        lo = hi = start
        for index in range(start + 1, end):
            value = points[index].clearance_m
            if value < points[lo].clearance_m:
                lo = index
            if value > points[hi].clearance_m:
                hi = index
        yield from sorted({start, lo, hi, end - 1})


def report_table(caption: str, headers: Sequence[str], body: str, *, fleet: bool = False) -> str:
    if not body:
        return ""
    layout = "grid-region fleet" if fleet else "grid-region"
    names = "".join(f'<th scope="col">{html.escape(name)}</th>' for name in headers)
    return (
        f'<div class="{layout}" role="region" aria-labelledby="table-title" tabindex="0">'
        f'<table><caption id="table-title">{html.escape(caption)}</caption>'
        f"<thead><tr>{names}</tr></thead><tbody>{body}</tbody></table></div>"
        '<p class="grid-note">Scroll the table sideways or focus it and use the arrow keys.</p>'
    )


def integrity_summary(report: AuditReport) -> str:
    """Summarize scan conditions without copying raw warnings or topic names."""
    reasons = []
    if report.corrupt_line_count:
        reasons.append(f"{report.corrupt_line_count} invalid record(s)")
    if report.undecoded_message_count:
        reasons.append(f"{report.undecoded_message_count} undecoded message(s)")
    if report.non_finite_value_count:
        reasons.append(f"{report.non_finite_value_count} non-finite value(s)")
    if any("truncated" in w.lower() for w in report.warnings):
        reasons.append("row limit reached")
    if not report.evaluated_count:
        reasons.append("no supported measurements")
    return " · ".join(reasons)


def integrity_notice(report: AuditReport, label: str = "Recording") -> str:
    reasons = integrity_summary(report)
    if not reasons:
        return ""
    return (
        f'<section class="integrity"><h2>{html.escape(label)} · Incomplete evidence</h2>'
        f"{html.escape(reasons)}. Check decoding, missing fields and input limits before relying on this report.</section>"
    )


def policy_summary(report: AuditReport) -> str:
    policy = report.scoring_policy
    if policy is None:
        return ""
    settings = (
        ("Minimum clearance", policy.min_clearance_m, "m"),
        ("Blind-corner clearance", policy.blind_corner_clearance_m, "m"),
        ("Blind-corner speed", policy.blind_corner_speed_mps, "m/s"),
        ("Corridor speed", policy.corridor_speed_mps, "m/s"),
        ("Glare speed", policy.glare_speed_mps, "m/s"),
        ("Maximum jerk", policy.max_jerk_mps3, "m/s³"),
    )
    values = "".join(
        f"<div><dt>{label}</dt><dd>{html.escape(str(value))} {unit}</dd></div>"
        for label, value, unit in settings
    )
    return (
        f'<section class="audit-policy"><h2>Applied policy · {html.escape(policy.name)}</h2>'
        f"<dl>{values}</dl></section>"
    )


def publish_reports(report, output, markup, receipt, write):
    """Stage both outputs, publishing JSON last. Roll back an HTML replacement on error."""
    with ExitStack() as staging:
        ready = []
        for dest in (report, output):
            if dest is None:
                continue
            if dest.is_symlink() or (dest.exists() and not dest.is_file()):
                raise ValueError("Expected a regular report destination.")
            dest.parent.mkdir(parents=True, exist_ok=True)
            directory = staging.enter_context(tempfile.TemporaryDirectory(dir=dest.parent))
            stage = Path(directory) / "artifact"
            write(stage, receipt if dest == output else markup, newline="\n")
            if dest.exists():
                stage.chmod(stat.S_IMODE(dest.stat().st_mode))
            ready.append((stage, dest))

        if not ready:
            return
        first, dest = ready[0]
        backup = None
        if len(ready) == 2 and dest.exists():
            # A private hard link keeps the old bytes without buffering an unbounded file.
            backup = first.with_name("previous")
            try:
                os.link(dest, backup)
            except OSError:
                # Portable fallback for volumes without hard links.
                shutil.copy2(dest, backup)
        os.replace(first, dest)
        if len(ready) == 2:
            try:
                os.replace(*ready[1])
            except OSError:
                # Preserve the publication error even if best-effort recovery fails.
                with suppress(OSError):
                    if backup is None:
                        dest.unlink()
                    else:
                        os.replace(backup, dest)
                raise
