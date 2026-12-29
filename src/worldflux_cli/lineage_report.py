"""Human-readable lineage views. Never render raw paths, vectors or receipt payloads."""

from __future__ import annotations

from contextlib import ExitStack, suppress
from html import escape
import os
from pathlib import Path
import shutil
import tempfile

from .standalone import REPORT_META

GUIDANCE = {
    "RECORDED": "Candidate only. Review the receipts independently and store the lineage digest in a trusted location.",
    "VERIFIED": "The checked files and ordered receipts agree with the supplied pin.",
    "BROKEN": "Hold this lot. Investigate the first conflicting receipt, file inventory or pin.",
    "INCOMPLETE": "Hold this lot. Provide the missing evidence or retry with a complete immutable snapshot.",
}
SCOPE = "Only the listed endpoints were read. Historical checks were not rerun. No signature, supplier identity or physical safety claim."


def lineage_summary(result):
    checked = ", ".join(result["observed_inventory_sha256"]) or "none"
    lines = [
        GUIDANCE[result["verdict"]],
        f"Validated receipts: {len(result['events'])} · Endpoints read: {checked}",
    ]
    problem = result["finding"]
    if problem:
        location = problem["type"]
        if "stage" in problem:
            location = f"stage {problem['stage']:03} {location}"
        lines.append(f"{location} · {problem['code']}")
    return [*lines, SCOPE]


def _details(event):
    target = event["target"]
    yield "Receipt", event["report_sha256"]
    if event["type"] == "conversion":
        yield "From", event["source"]["inventory_sha256"]
        yield "Contract", event["contract_sha256"]
        yield "Scope", f"{event['clock']} · {event['camera_count']} cameras"
        for key, value in event["limits"].items():
            yield key, str(value)
        yield (
            "Bound acceptance",
            event["target_acceptance_sha256"] or "Not referenced by this conversion",
        )
    else:
        yield "Manifest", event["manifest_sha256"]
        yield "Requirements", event["requirements_sha256"]
        if "external_previous_sha256" in event:
            yield "Earlier delivery (outside this chain)", event["external_previous_sha256"]
    yield "Inventory", target["inventory_sha256"]


def _title(event):
    target = event["target"]
    rows = f" · {target['frames']} frames" if target["frames"] else ""
    return f"{event['stage']:03} · {event['type']} · v{event['tool_version']} · {target['file_count']} files{rows}"


def lineage_text(r):
    lines = [f"WorldFlux lineage [{r['verdict']}]", *lineage_summary(r)]
    for event in r["events"]:
        lines.append(_title(event))
        lines.extend(f"  {label}: {value}" for label, value in _details(event))
    for k in ("expected_sha256", "lineage_sha256", "report_sha256"):
        if r[k]:
            lines.append(f"{k}: {r[k]}")
    return "\n".join(lines)


def lineage_html(r):
    verdict = r["verdict"]
    accent = {
        "VERIFIED": "#076857",
        "RECORDED": "#12547d",
        "BROKEN": "#a23018",
        "INCOMPLETE": "#784995",
    }[verdict]

    def details(items):
        return (
            "<dl>"
            + "".join(f"<dt>{escape(key)}</dt><dd>{escape(value)}</dd>" for key, value in items)
            + "</dl>"
        )

    status = "".join(f"<p>{escape(x)}</p>" for x in lineage_summary(r))
    proofs = details(
        [(key, r[key]) for key in ("lineage_sha256", "expected_sha256", "report_sha256") if r[key]]
    )
    nodes = "".join(
        f"<article><h2>{escape(_title(e))}</h2>{details(_details(e))}</article>"
        for e in r["events"]
    )
    lot = escape(r["events"][0]["delivery_id"]) if r["events"] else "No validated lot"
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">{REPORT_META}
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>WorldFlux lineage · {verdict}</title><style>
body{{font:16px/1.55 system-ui,sans-serif;color:#17353b;background:#f3f7f6;margin:0;overflow-wrap:anywhere}}
main{{max-width:960px;margin:32px auto;padding:0 5%}}header,article{{background:white;padding:22px}}
header{{border-top:6px solid {accent}}}article{{border-left:4px solid #97b6b2;margin:18px 0}}
h1{{font-size:clamp(1.6rem,6vw,2.4rem);margin:8px 0;color:{accent}}}h2{{font-size:1.15rem;margin:0}}
dt{{font-weight:bold}}dd{{font:14px/1.6 monospace;margin:3px 0 10px}}
@media(min-width:760px){{dl{{display:grid;grid-template-columns:190px minmax(0,1fr);gap:5px}}}}
</style></head><body><main><header>WORLDFLUX / LINEAGE · {escape(r["tool_version"])}
<h1>{verdict}</h1><b>{lot}</b>{status}{proofs}</header>{nodes}</main></body></html>"""


def write_reports(report, output, result, receipt, write):
    """Stage both outputs, publishing JSON last. Roll back an HTML replacement on error."""
    with ExitStack() as staging:
        ready = []
        for dest in (report, output):
            if dest is None:
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            directory = staging.enter_context(tempfile.TemporaryDirectory(dir=dest.parent))
            stage = Path(directory) / "artifact"
            write(stage, receipt if dest == output else lineage_html(result), newline="\n")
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
