"""Portable offline delivery reports; all paths are relative to the delivery."""

from __future__ import annotations

from html import escape
import json
from typing import Any

from .standalone import REPORT_META, REPORT_STYLE, report_table

_ACTIONS = {
    "ACCEPT": "All declared automatic checks passed. Confirm the untested scope separately.",
    "REJECT": "Return the listed discrepancies to the supplier. Reinspect the corrected lot.",
    "INCOMPLETE": "Resolve missing codecs, unreadable data or scan limits before accepting.",
    "REVIEW": "Review the flagged trajectories with the data owner before use.",
}


def _inspection_scope(r: dict[str, Any]) -> list[str]:
    lines = [f"{r['passed_files']} of {r['telemetry_files']} eligible files passed individual checks"]
    inventory_only_count = sum(
        check["status"] == "INVENTORY_ONLY" for check in r.get("file_checks", {}).values()
    )
    if inventory_only_count:
        lines.append(
            f"Not content-inspected (INVENTORY_ONLY): {inventory_only_count} files "
            "(bytes hashed only; content not verified)"
        )
    return lines


def _metrics(r: dict[str, Any]) -> list[str]:
    """Aggregate only. No filenames, supplier labels or untrusted free text in CI."""
    lines = [
        f"{r['received_files']} files received / {r['expected_files']} expected · {r['received_bytes']:,} bytes",
        *_inspection_scope(r),
        "Findings: "
        + ", ".join(f"{k} {r['counts'].get(k, 0)}" for k in ("REJECT", "INCOMPLETE", "REVIEW")),
    ]
    summary = r["summary"]
    if "recordings" in summary:
        lines.append(
            f"{summary['recordings']} valid recordings / {summary['min_recordings']} required"
            f" · {summary['unverified']} unverified"
        )
    if "frames" in summary:
        lines.append(f"{summary['episodes']} episodes · {summary['frames']:,} frames")
    if "redelivery" in r:
        lines.append(
            "Since prior receipt: "
            + ", ".join(f"{len(r['redelivery'][s])} {s}" for s in ("added", "changed", "removed"))
        )
    return lines


def delivery_summary(r: dict[str, Any]) -> list[str]:
    return _metrics(r) + [_ACTIONS[r["verdict"]], r["scope"]]


def _measurement(v: dict[str, Any]) -> str:
    """Summarize an observed violation. The evaluator decides before rounding."""
    code = v["code"]
    if "reference" in v:
        link = f"{v['reference']} ↔ {v['target']}"
        if v.get("matched") is None:
            return f"{link} · timing unavailable"
        return (
            f"{link} · {v['matched']} matched within {v['max_skew_ns']} ns "
            f"({v['reference_count']} reference, {v['target_count']} target). "
            f"First unmatched {v['first_unmatched_side']} at {v['first_unmatched_ns']} ns"
        )
    topic = v["topic"]
    clock, rule = v.get("clock", {}), v.get("criteria", {})
    if code == "GAP_ABOVE_MAXIMUM":
        start, stop = clock["largest_gap_ns"]
        return (
            f"{topic} · {clock['max_gap_ms']} ms gap (limit {rule['max_gap_ms']} ms). "
            f"Inspect {clock['basis']} from {start} to {stop} ns"
        )
    if code == "RATE_BELOW_MINIMUM":
        return f"{topic} · {clock['mean_rate_hz']} Hz (minimum {rule['min_rate_hz']} Hz)"
    if code == "TOO_FEW_MESSAGES":
        return f"{topic} · {v['messages']} messages (minimum {rule['min_messages']})"
    return f"{topic} · {code.replace('_', ' ').lower()}"


def _details(issue: dict[str, Any]) -> str:
    if "violations" in issue:
        return " | ".join(_measurement(v) for v in issue["violations"])
    return " · ".join(
        f"{key}={json.dumps(value, ensure_ascii=False, sort_keys=True)}"
        for key, value in issue.items()
        if key not in ("file", "severity", "code")
    )


def delivery_text(r: dict[str, Any]) -> str:
    lines = [f"WorldFlux delivery · {r['delivery_id']} [{r['verdict']}]", *delivery_summary(r)]
    for item in r["findings"][:30]:
        lines.append(
            f"{item['severity']} {item.get('file', 'lot')} {item['code']} {_details(item)}".rstrip()
        )
    if len(r["findings"]) > 30:
        lines.append("First 30 findings shown. See the JSON receipt for all findings.")
    return "\n".join([*lines, f"Receipt SHA-256: {r['report_sha256']}"])


def delivery_html(r: dict[str, Any]) -> str:
    status = r["verdict"]
    color = {
        "ACCEPT": "#0b6651",
        "REJECT": "#a42a1a",
        "INCOMPLETE": "#704284",
        "REVIEW": "#855900",
    }[status]

    def row(*values: Any) -> str:
        return "<tr>" + "".join(f"<td>{escape(str(v))}</td>" for v in values) + "</tr>"

    inventory = "".join(
        row(
            name,
            check["status"],
            r["inventory"].get(name, {}).get("bytes", "—"),
            r["inventory"].get(name, {}).get("sha256", "—"),
        )
        for name, check in list(r["file_checks"].items())[:100]
    )
    criteria = " · ".join(f"{k.replace('_', ' ')} {v}" for k, v in r["criteria"].items())
    rows = ""
    for item in r["findings"][:100]:
        if "violations" in item:
            for violation in item["violations"]:
                rows += row(
                    item["severity"], item["file"], violation["code"], _measurement(violation)
                )
            hidden = item["violation_count"] - len(item["violations"])
            if hidden:
                rows += row(
                    item["severity"], item["file"], "More checks", f"{hidden} additional violations"
                )
        else:
            rows += row(item["severity"], item.get("file", "Lot"), item["code"], _details(item))
    problems = report_table("Inspection findings", ("Decision", "File", "Reason", "Evidence"), rows)
    if len(r["findings"]) > 100:
        problems += "<p>First 100 findings shown. See the JSON receipt for the complete list.</p>"
    episodes = r["summary"].get("flagged_episodes", [])
    if episodes:
        problems += (
            "<h2>Episode review</h2><p>First 100 flagged episodes at most.</p><ul>"
            + "".join(
                f"<li>Episode {escape(str(e['episode']))}: {escape(', '.join(e['reasons']))}</li>"
                for e in episodes[:100]
            )
            + "</ul>"
        )
    delta = r.get("redelivery")
    updates = ""
    if delta:
        updates = (
            "<h2>Resubmission</h2><p>Previous receipt: " + escape(delta["previous_sha256"]) + "</p>"
        )
        for k in ("added", "changed", "removed"):
            updates += (
                f"<p><b>{k.title()} ({len(delta[k])})</b> "
                + escape(", ".join(delta[k][:50]))
                + "</p>"
            )
        updates += (
            "<p>Up to 50 paths per change type. History never changes the current decision.</p>"
        )
    hashes = "".join(
        f"<dt>{key.title()} SHA-256</dt><dd>{escape(r[key + '_sha256'])}</dd>"
        for key in ("manifest", "requirements", "report")
    )
    metrics = "".join(f"<li>{escape(line)}</li>" for line in _metrics(r))
    inspection = _inspection_scope(r)
    notice = ""
    if len(inspection) > 1:
        notice = (
            '<p style="background:#fff4d6;color:#603e00;padding:12px">'
            f"{escape(inspection[0])}<br><strong>{escape(inspection[1])}</strong></p>"
        )
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">{REPORT_META}
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Delivery {escape(r["delivery_id"])} · {status}</title>
<style>{REPORT_STYLE}
body{{--card:white;--rule:#d2deda;margin:0;background:#f4f6f4;color:#1a3038;font:16px/1.6 system-ui,sans-serif}}
main{{max-width:1060px;margin:30px auto;padding:0 5%}}
header{{border-top:6px solid {color};background:white;padding:24px}}
h1{{color:{color};font-size:2.4rem;margin:8px 0}}
h2,caption{{font-size:1.25rem;margin-top:1.5em;text-align:left}}
small,dt{{letter-spacing:.06em;font-weight:600}}
ul{{padding-left:22px}}li{{margin:.35em 0}}td,th{{padding:10px;text-align:left;vertical-align:top;border-bottom:1px solid #bfcac8}}
th:first-child{{width:13%}}th:nth-child(2){{width:18%}}th:nth-child(3){{width:23%}}
table{{table-layout:fixed;border-collapse:collapse;width:100%;background:white}}th{{background:#183f45;color:white}}
td:last-child{{font:13px/1.65 monospace;overflow-wrap:anywhere}} details{{margin:24px 0}}summary{{cursor:pointer;font-weight:600}}dd{{margin:0 0 1em;font:14px/1.5 monospace;overflow-wrap:anywhere}}
</style></head><body><main>
<header><small>WORLDFLUX · DELIVERY INSPECTION / {escape(r["tool_version"])}</small>
<h1>{status}</h1>{notice}<b>{escape(r["delivery_id"])} · {escape(r["kind"])}</b>
<p>{escape(_ACTIONS[status])}</p></header>
<h2>Coverage</h2><ul>{metrics}</ul><p>{escape(r["scope"])}</p>
<p>Buyer requirements · {escape(criteria)}</p>
{problems}{updates}
<details><summary>File inventory and individual checks (first 100 paths)</summary>
<div class="grid-region" tabindex="0"><table><thead><tr><th>Relative path</th><th>Check</th><th>Bytes</th><th>Received SHA-256</th></tr></thead><tbody>{inventory}</tbody></table></div>
<p>Inventory only means byte verification. A file pass does not override a lot-level decision.</p></details>
<h2>Evidence</h2><dl>{hashes}</dl>
<p>Hashes identify the supplied bytes. They do not authenticate the supplier. Keep this report local if paths are sensitive.</p>
</main></body></html>"""
