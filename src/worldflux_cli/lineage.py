"""Verify a linear, content-addressed history of WorldFlux inspections offline."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from decimal import Decimal
import json
import os
from pathlib import Path
import re

from . import __version__
from .conversion import REPORT as CONVERSION, MAX_CAMERAS, _directory, _files, _label, _number
from .delivery import (
    MANIFEST,
    MAX_DOCUMENT,
    MAX_FILES,
    MAX_BATCH,
    MAX_ROWS,
    RECEIPT,
    Record,
    _digest,
    _expected,
    _identifier,
    _inventory,
    _snapshot,
)
from .input_contract import _records

MAX_HOPS = 32
MAX_EVIDENCE = 64 * 1024**2
SCHEMA = "wf-lineage-v1"
EXITS = {"VERIFIED": 0, "RECORDED": 0, "BROKEN": 1, "INCOMPLETE": 3}
SLOT = re.compile(r"([0-9]{3})-(accept|conversion)\.json")


class _Issue(Exception):
    def __init__(self, code: str, *, incomplete: bool = False):
        self.code = code
        self.verdict = "INCOMPLETE" if incomplete else "BROKEN"


def _require(valid, code="INVALID_RECEIPT"):
    if not valid:
        raise _Issue(code)


def _sha(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _count(value, maximum=MAX_ROWS, minimum=1):
    _require(type(value) is int and minimum <= value <= maximum)
    return value


@dataclass(frozen=True)
class _Node:
    inventory_sha256: str
    file_count: int
    kind: str
    frames: int | None = None
    episodes: int | None = None


def _dataset(doc: Record, role: str, kind: str, episodes: int) -> _Node:
    fields = doc["datasets"][role]
    _require(_sha(fields["inventory_sha256"]))
    count = _count(fields["file_count"], MAX_FILES)
    frames = _count(fields["frames"])
    _require(frames == _count(doc["summary"]["matched_keys"]) and episodes <= frames)
    if kind == "mcap":
        _require(count == episodes == 1)
    return _Node(fields["inventory_sha256"], count, kind, frames, episodes)


def _conversion(doc: Record) -> tuple[_Node, _Node, Record]:
    summary, scope = doc["summary"], doc["scope"]
    _require(_sha(doc["contract_sha256"]) and _count(doc["finding_count"], 0, 0) == 0)
    _require(doc["target_acceptance_sha256"] is None or _sha(doc["target_acceptance_sha256"]))
    _require(
        type(scope["mcap_source"]) is bool and scope["clock"] in ("absolute", "episode_relative")
    )
    _count(scope["time_atol_ns"], 2**63 - 1, 0)
    episodes = _count(summary["source_episodes"])
    _require(episodes == _count(summary["target_episodes"]))
    a = _dataset(doc, "source", "mcap" if scope["mcap_source"] else "trajectory", episodes)
    b = _dataset(doc, "target", "trajectory", episodes)
    cameras = scope["cameras"]
    _require(
        isinstance(cameras, list) and len(cameras) <= MAX_CAMERAS and all(map(_label, cameras))
    )
    _require(cameras == sorted(set(cameras)) and not (cameras and scope["mcap_source"]))
    # VideoBudget is shared by all cameras on each side of a v1 conversion.
    _require(_count(summary["compared_pictures"], MAX_ROWS, 0) == len(cameras) * b.frames)
    _require(summary.get("camera_check") == ("CHECKED" if cameras else None))
    for key, field in (
        ("time_ns", "time_atol_ns"),
        ("action", "action_atol"),
        ("state", "state_atol"),
    ):
        peak = summary["max_abs_error"][key]
        limit = scope[field]
        _require(isinstance(peak, str) and len(peak) <= 128)
        if key != "time_ns":
            _require(isinstance(limit, str) and len(limit) <= 128)
            limit = _number(Decimal(limit))
        value = Decimal(peak)
        _require(value.is_finite())
        _require(0 <= value <= limit, "OUTSIDE_TOLERANCE")
    return (
        a,
        b,
        {
            "contract_sha256": doc["contract_sha256"],
            "target_acceptance_sha256": doc["target_acceptance_sha256"],
            "clock": scope["clock"],
            "camera_count": len(cameras),
            "limits": {k: scope[k] for k in ("time_atol_ns", "action_atol", "state_atol")},
        },
    )


def _accept(doc: Record) -> tuple[_Node, Record]:
    inventory = _expected(
        {"schemaVersion": MANIFEST, "delivery_id": doc["delivery_id"], "files": doc["inventory"]}
    )
    checks, summary, kind = doc["file_checks"], doc["summary"], doc["kind"]
    _require(
        isinstance(checks, dict)
        and kind in ("trajectory", "mcap")
        and checks.keys() == inventory.keys()
    )
    for k in ("received_files", "expected_files"):
        _require(_count(doc[k], MAX_FILES) == len(inventory))
    size = sum(v["bytes"] for v in inventory.values())
    _require(_count(doc["received_bytes"], MAX_BATCH) == size)
    rows = passed = 0
    for name, check in checks.items():
        if kind == "trajectory" and name.startswith(("meta/", "videos/")):
            _require(check == {"status": "INVENTORY_ONLY"})
            continue
        _require(check["status"] == "PASS" and "code" not in check)
        passed += 1
        if kind == "trajectory":
            _require(name.endswith((".parquet", ".jsonl")))
            rows += _count(check["rows"])
        else:
            _require(name.endswith(".mcap"))
    for k in ("passed_files", "telemetry_files"):
        _require(_count(doc[k], MAX_FILES) == passed)
    criteria = doc["criteria"]
    frames = episodes = None
    if kind == "trajectory":
        _require(summary["status"] == "CHECKED" and summary["flagged_episodes"] == [])
        _count(summary["flagged_count"], 0, 0)
        frames = _count(summary["frames"])
        episodes = _count(summary["episodes"], frames)
        _require(
            frames == rows
            and frames >= _count(criteria["min_frames"])
            and episodes >= _count(criteria["min_episodes"])
        )
        for k in ("state_dim", "action_dim"):
            _count(criteria[k], 2**63 - 1)
    else:
        minimum = _count(criteria["min_recordings"], MAX_FILES)
        _require(_count(summary["min_recordings"], MAX_FILES) == minimum)
        _require(
            _count(summary["recordings"], MAX_FILES)
            == passed
            >= minimum
        )
        _count(summary["unverified"], 0, 0)
    details = {k: doc[k] for k in ("manifest_sha256", "requirements_sha256")}
    if "redelivery" in doc:
        details["external_previous_sha256"] = doc["redelivery"]["previous_sha256"]
    _require(all(map(_sha, details.values())))
    return _Node(_digest(inventory), len(inventory), kind, frames, episodes), details


def _receipt(raw: bytes, role: str) -> Record:
    doc = json.loads(raw.decode(), object_pairs_hook=_records)
    _require(isinstance(doc, dict))
    _require(isinstance(doc.get("tool_version"), str))
    stamp = doc.pop("report_sha256")
    _require(_sha(stamp) and _digest(doc) == stamp, "RECEIPT_DIGEST")
    doc["report_sha256"] = stamp
    _identifier(doc["delivery_id"])
    _require(doc["schemaVersion"] == (RECEIPT if role == "accept" else CONVERSION), "WRONG_SCHEMA")
    _require(
        re.fullmatch(r"3\.(?:9|10|11)\.[0-9]{1,6}", doc["tool_version"]) is not None,
        "UNSUPPORTED_VERSION",
    )
    if role == "conversion":
        _require(not doc["tool_version"].startswith("3.9."), "UNSUPPORTED_VERSION")
    if doc["verdict"] == "INCOMPLETE":
        raise _Issue("INCOMPLETE_INSPECTION", incomplete=True)
    _require(doc["verdict"] == ("ACCEPT" if role == "accept" else "MATCH"), "INSPECTION_NOT_PASSED")
    _count(doc["exit_code"], 0, 0)
    _require(doc["counts"] == {} and doc["findings"] == [])
    fields = (
        ("summary", "scope", "datasets")
        if role == "conversion"
        else ("summary", "criteria", "inventory", "file_checks")
    )
    _require(all(isinstance(doc.get(k), dict) for k in fields))
    if role == "conversion":
        _require(all(isinstance(doc["datasets"].get(k), dict) for k in ("source", "target")))
        _require(isinstance(doc["summary"].get("max_abs_error"), dict))
    else:
        _require(all(isinstance(c, dict) for c in doc["file_checks"].values()))
        _require("redelivery" not in doc or isinstance(doc["redelivery"], dict))
    return doc


def _bundle(root: Path):
    slots = {}
    with os.scandir(root) as entries:
        for entry in entries:
            match = SLOT.fullmatch(entry.name)
            if not match or int(match[1]) > MAX_HOPS or not entry.is_file(follow_symlinks=False):
                raise _Issue("UNEXPECTED_ENTRY")
            slots[int(match[1]), match[2]] = entry.name
    if not slots:
        raise _Issue("NO_RECEIPTS", incomplete=True)
    last = max(i for i, _ in slots)
    _require((0, "conversion") not in slots, "INVALID_SLOT")
    if (last, "accept") not in slots:
        raise _Issue("FINAL_ACCEPTANCE_REQUIRED", incomplete=True)
    order = []
    for i in range(last + 1):
        if i:
            if (i, "conversion") not in slots:
                raise _Issue("MISSING_CONVERSION", incomplete=True)
            order.append((i, "conversion"))
        if (i, "accept") in slots:
            order.append((i, "accept"))
    inventory = _inventory(root)
    _require(set(inventory) == set(slots.values()), "BUNDLE_CHANGED")
    if (
        any(x[0] > MAX_DOCUMENT for x in inventory.values())
        or sum(x[0] for x in inventory.values()) > MAX_EVIDENCE
    ):
        raise _Issue("BUNDLE_LIMIT", incomplete=True)
    ordered = {slots[key]: inventory[slots[key]] for key in order}
    return order, _snapshot(root, ordered)


def _anchor(events: list[Record], source_checked: bool) -> str:
    """Canonical v1 identity excludes local paths, output formats and verifier version."""
    return _digest(
        {
            "schemaVersion": SCHEMA,
            "delivery_id": events[0]["delivery_id"],
            "source_checked": source_checked,
            "receipts": [[e["stage"], e["type"], e["report_sha256"]] for e in events],
            "target_inventory_sha256": events[-1]["target"]["inventory_sha256"],
        }
    )


def _link(events: list[Record], index: int, role: str, doc: Record):
    stamp = doc["report_sha256"]
    _require(not any(e["report_sha256"] == stamp for e in events), "DUPLICATE_RECEIPT")
    prev = events[-1] if events else None
    if prev:
        _require(prev["delivery_id"] == doc["delivery_id"], "DIFFERENT_LOT")
        if prev.get("target_acceptance_sha256") is not None:
            _require(
                role == "accept" and stamp == prev["target_acceptance_sha256"],
                "ACCEPTANCE_REFERENCE",
            )
    if role == "conversion":
        source, target, details = _conversion(doc)
        if prev:
            previous = prev["target"]
            if previous["kind"] == "mcap":
                _require(
                    source.kind == "mcap"
                    and source.inventory_sha256 == previous["inventory_sha256"]
                    and source.file_count == previous["file_count"],
                    "DISCONNECTED_SOURCE",
                )
            else:
                _require(asdict(source) == previous, "DISCONNECTED_SOURCE")
        details["source"] = asdict(source)
    else:
        target, details = _accept(doc)
        if prev:
            _require(prev["target"] == asdict(target), "ACCEPTANCE_INVENTORY")
    events.append(
        {
            "stage": index,
            "type": role,
            "delivery_id": doc["delivery_id"],
            "tool_version": doc["tool_version"],
            "report_sha256": stamp,
            "target": asdict(target),
            **details,
        }
    )


def guard_paths(target: Path, evidence: Path, source: Path | None, outputs=()):
    """Evidence is a separate, immutable directory, never an output destination."""
    paths = [target, evidence] + ([source] if source else [])
    if not _directory(evidence, "lineage evidence"):
        raise ValueError("Expected an evidence directory.")
    _directory(target, "lineage target")
    if source:
        _directory(source, "lineage source")
    for out in outputs:
        if out:
            path = Path(out)
            # lstat also catches dangling junctions where exists() can be false.
            if os.path.lexists(path) and _directory(path, "lineage output"):
                raise ValueError("Unsafe lineage output.")
            parent = path.parent
            while not os.path.lexists(parent) and parent != parent.parent:
                parent = parent.parent
            if not _directory(parent, "lineage output parent"):
                raise ValueError("Unsafe lineage output parent.")
            paths.append(path)
    resolved = []
    for path in paths:
        item = path.resolve()
        if any(
            item.is_relative_to(other)
            or other.is_relative_to(item)
            or (item.exists() and other.exists() and item.samefile(other))
            for other in resolved
        ):
            raise ValueError("Keep original, target, evidence and reports separate.")
        resolved.append(item)


def verify_lineage(
    target: Path,
    evidence: Path,
    *,
    source: Path | None = None,
    expect: str | None = None,
    record: bool = False,
    outputs=(),
) -> Record:
    if record == (expect is not None) or (expect is not None and not _sha(expect)):
        raise ValueError("Choose --record or --expect with a trusted lowercase SHA-256.")
    guard_paths(target, evidence, source, outputs)
    events: list[Record] = []
    observed = {}
    anchor = None
    finding = None
    location = {"type": "bundle"}
    try:
        order, files = _bundle(evidence)
        _require(not source or order[-1][0] > 0, "SOURCE_WITHOUT_CONVERSION")
        if order[0][0] == 0 and order[-1][0] > 0 and source is None:
            raise _Issue("ORIGINAL_REQUIRED", incomplete=True)
        for (stage, role), (_, _, raw) in zip(order, files, strict=True):
            location = {"stage": stage, "type": role}
            try:
                _link(events, stage, role, _receipt(raw, role))
            except (
                KeyError,
                TypeError,
                ValueError,
                ArithmeticError,
                RecursionError,
            ) as exc:
                raise _Issue("INVALID_RECEIPT") from exc
        for side, path in (("source", source), ("target", target)):
            if path is None:
                continue
            location = {"type": side}
            node = (
                events[0].get("source", events[0]["target"])
                if side == "source"
                else events[-1]["target"]
            )
            actual = {name: info for name, info, _ in _files(path)}
            observed[side] = _digest(actual)
            _require(
                observed[side] == node["inventory_sha256"] and len(actual) == node["file_count"],
                "DATASET_CHANGED",
            )
        anchor = _anchor(events, source is not None)
        location = {"type": "anchor"}
        _require(record or expect == anchor, "PIN_MISMATCH")
        verdict = "RECORDED" if record else "VERIFIED"
    except _Issue as issue:
        verdict = issue.verdict
        finding = {"code": issue.code, **location}
    except (OSError, ValueError, RecursionError):
        verdict = "INCOMPLETE"
        finding = {"code": "UNREADABLE_OR_CHANGED", **location}
    result = {
        "schemaVersion": "wf-lineage-receipt-v1",
        "tool_version": __version__,
        "verdict": verdict,
        "exit_code": EXITS[verdict],
        "lineage_sha256": anchor,
        "expected_sha256": expect,
        "observed_inventory_sha256": observed,
        "events": events,
        "finding": finding,
    }
    result["report_sha256"] = _digest(result)
    return result
