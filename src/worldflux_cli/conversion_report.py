"""Present conversion deltas without publishing source vectors or pictures."""

from __future__ import annotations
from html import escape
from typing import Any

from .standalone import REPORT_META, REPORT_STYLE, report_table

GUIDANCE = {
    "MATCH": "All declared signals agree within tolerance. Check the scope before using the result.",
    "MISMATCH": "Hold this conversion. Inspect the indicated samples and rerun the converter.",
    "INCOMPLETE": "Do not accept this conversion. Resolve coverage or decoding issues first.",
}
SCOPE = (
    "Compares keyed numeric signals and explicitly mapped decoded video only. "
    "It does not verify labels, loader metadata, joint semantics, safety or authorship."
)


def conversion_summary(r: dict[str, Any]) -> list[str]:
    """For CI, report only fixed labels and aggregate numbers."""
    summary = r["summary"]
    lines = [GUIDANCE[r["verdict"]]]
    for side in ("source", "target"):
        stats = r["datasets"].get(side)
        label = (
            f"{stats['frames']:,} frames in {stats['file_count']:,} file{'s' if stats['file_count'] != 1 else ''}"
            if stats
            else "scan incomplete"
        )
        lines.append(f"{side.title()}: {label}")
    lines.append(
        f"{summary['matched_keys']:,} shared keys · {summary['compared_pictures']:,} picture pairs · {len(r['scope']['cameras'])} declared cameras"
    )
    if r["counts"]:
        lines.append(" · ".join(f"{code} ({n})" for code, n in r["counts"].items()))
    return lines + [SCOPE]


def _cells(issue):
    address = " · ".join(
        f"{k} {issue[k]}" for k in ("side", "episode", "frame", "camera", "axis") if k in issue
    )
    evidence = " · ".join(
        f"{k}={v}"
        for k, v in issue.items()
        if k not in {"code", "side", "episode", "frame", "camera", "axis"}
    )
    return issue["code"], address or "Dataset", evidence or "—"


def conversion_text(r):
    lines = [f"WorldFlux conversion · {r['delivery_id']} [{r['verdict']}]", *conversion_summary(r)]
    lines.extend(" | ".join(_cells(item)) for item in r["findings"])
    if r["finding_count"] > len(r["findings"]):
        lines.append(f"Showing {len(r['findings'])} of {r['finding_count']} findings.")
    lines.append(f"Receipt SHA-256: {r['report_sha256']}")
    return "\n".join(lines)


def conversion_html(r):
    status = r["verdict"]
    accent = {"MATCH": "#086555", "MISMATCH": "#aa3619", "INCOMPLETE": "#76468d"}[status]
    info = conversion_summary(r)
    tiles = "".join(f"<li>{escape(x)}</li>" for x in info[1:-1])
    rows = "".join(
        "<tr>" + "".join(f"<td>{escape(v)}</td>" for v in _cells(i)) + "</tr>"
        for i in r["findings"]
    )
    table = report_table(
        f"First {len(r['findings'])} of {r['finding_count']} findings",
        ("Check", "Position", "Evidence"),
        rows,
    )
    scope = r["scope"]
    error = r["summary"].get("max_abs_error", {})

    def measured(k):
        return escape(str(error.get(k) if error.get(k) is not None else "Not measured"))

    metrics = "".join(
        f"<li><b>{label}</b> {measured(key)} · limit {escape(str(scope[limit]))}</li>"
        for label, key, limit in [
            ("Time (ns)", "time_ns", "time_atol_ns"),
            ("Action", "action", "action_atol"),
            ("State", "state", "state_atol"),
        ]
    )
    hashes = [
        ("Source inventory", r["datasets"].get("source", {}).get("inventory_sha256")),
        ("Target inventory", r["datasets"].get("target", {}).get("inventory_sha256")),
        ("Contract", r["contract_sha256"]),
        ("Target acceptance", r["target_acceptance_sha256"]),
        ("Conversion receipt", r["report_sha256"]),
    ]
    evidence = "".join(f"<dt>{k}</dt><dd>{escape(v or '—')}</dd>" for k, v in hashes)
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">{REPORT_META}
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>WorldFlux conversion · {status}</title>
<style>{REPORT_STYLE}
body{{--rule:#d1dad9;--card:#fff;margin:0;background:#f4f6f5;color:#15333b;font:16px/1.6 system-ui,sans-serif}}
main{{max-width:1080px;margin:30px auto;padding:0 5%}}
header{{padding:24px;border-top:6px solid {accent};background:white}}
h1{{font-size:2.35rem;margin:8px 0;color:{accent}}}
h2{{font-size:1.2rem;margin:24px 0 8px}}small{{font-weight:bold;letter-spacing:.06em}}
li{{margin:5px 0}}ul{{padding-left:22px}}section{{display:grid;gap:18px;grid-template-columns:repeat(auto-fit,minmax(min(300px,100%),1fr))}}
table{{width:100%;border-collapse:collapse;table-layout:fixed}}th,td{{padding:10px 12px;text-align:left;vertical-align:top;overflow-wrap:anywhere}}
th{{background:#123944;color:white}}th:first-child{{width:23%}}th:nth-child(2){{width:27%}}
dd,td:last-child{{font:14px/1.65 monospace;overflow-wrap:anywhere}}dd{{margin:0 0 12px}}dt{{font-weight:600}}
</style></head><body><main>
<header><small>WORLDFLUX / CONVERSION · {escape(r["tool_version"])}</small>
<h1>{status}</h1><b>{escape(r["delivery_id"])}</b><p>{escape(info[0])}</p></header>
<section><div><h2>Coverage</h2><ul>{tiles}</ul></div>
<div><h2>Maximum absolute differences</h2><ul>{metrics}</ul></div></section>
<p>Clock · {escape(scope["clock"])} &nbsp; Cameras · {escape(", ".join(scope["cameras"]) or "None checked")}</p>
{table}<p>{SCOPE}</p>
<h2>Evidence · SHA-256</h2><dl>{evidence}</dl>
<p>File paths and timing evidence may be sensitive. Digests do not authenticate a publisher.</p>
</main></body></html>"""
