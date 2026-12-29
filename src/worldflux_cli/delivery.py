"""Local delivery inventory, buyer requirements and deterministic inspection receipts."""

from __future__ import annotations

from collections import Counter
from decimal import Decimal
import io
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
from typing import Any
import unicodedata

from . import __version__
from .curation import curate_frames
from .input_contract import (
    MAX_CONTRACT_BYTES,
    MAX_INPUT_BYTES,
    validate_input_contract,
    _records,
    check_mcap_bytes,
)
from .mcap_parser import (
    DecodeLimitError,
    UnsupportedCompressionError,
    read_bounded_file_nofollow,
    read_bounded_input_bytes,
)

MANIFEST = "wf-delivery-manifest-v1"
REQUIREMENTS = "wf-delivery-requirements-v1"
RECEIPT = "wf-delivery-receipt-v1"
MAX_FILES = 2048
MAX_ROWS = 250_000
MAX_LINE = 4 * 1024**2
MAX_MAGNITUDE = 1e30
MAX_VIOLATIONS = 8
MAX_BATCH = 8 * 1024**3
MAX_DOCUMENT = 16 * 1024**2
EXIT = {"ACCEPT": 0, "REVIEW": 4, "REJECT": 1, "INCOMPLETE": 3}
Record = dict[str, Any]


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _digest(obj: Record) -> str:
    return _sha(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


def _identifier(value: Any) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}", value):
        raise ValueError(
            "Use an opaque 1-80 character delivery ID (letters, digits, dot, dash, underscore)."
        )
    return value


def _name(name: str) -> str:
    if (
        not name
        or not name.isprintable()
        or len(name.encode("utf-8")) > 512
        or "\\" in name
        or ":" in name
        or any(part in ("", ".", "..") or part.endswith((".", " ")) for part in name.split("/"))
    ):
        raise ValueError("Expected a portable relative file path.")
    return unicodedata.normalize("NFC", name).casefold()


def _inventory(root: Path) -> dict[str, tuple[int, ...]]:
    """Walk the actual tree, never a supplied manifest path. Reject aliases and links."""
    seen: set[str] = set()
    files = {}
    total = 0
    todo = [root]
    while todo:
        path = todo.pop()
        st = path.lstat()
        if (
            stat.S_ISLNK(st.st_mode)
            or getattr(st, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        ):
            raise ValueError("Delivery cannot contain symbolic links or reparse points.")
        if path != root:
            key = _name(path.relative_to(root).as_posix())
            if key in seen:
                raise ValueError("Ambiguous case or Unicode aliases in delivery.")
            seen.add(key)
        if stat.S_ISDIR(st.st_mode):
            with os.scandir(path) as entries:
                for entry in entries:
                    if len(seen) + len(todo) >= 2 * MAX_FILES:
                        raise ValueError("Too many entries in delivery.")
                    todo.append(Path(entry.path))
        elif stat.S_ISREG(st.st_mode) and path != root and st.st_nlink == 1:
            total += st.st_size
            if len(files) >= MAX_FILES or total > MAX_BATCH or st.st_size > MAX_INPUT_BYTES:
                raise ValueError(
                    "Delivery exceeds 2048 files, 8 GiB total or 256 MiB per file. Split the lot."
                )
            files[path.relative_to(root).as_posix()] = (
                st.st_size,
                st.st_mtime_ns,
                st.st_ctime_ns,
                st.st_dev,
                st.st_ino,
            )
        else:
            raise ValueError("Expected a directory of regular single-link files.")
    return dict(sorted(files.items()))


def _snapshot(root: Path, inventory: dict[str, tuple[int, ...]]):
    for name, info in inventory.items():
        path = root / name
        data, _ = read_bounded_file_nofollow(
            path.parent, path.name, max_bytes=info[0], allowed_root=root
        )
        if len(data) != info[0]:
            raise ValueError("Input changed while reading. Re-run against an immutable delivery.")
        yield name, {"bytes": len(data), "sha256": _sha(data)}, data
    if _inventory(root) != inventory:
        raise ValueError("Inventory changed during inspection. Retry with an immutable directory.")


def make_manifest(root: Path, delivery_id: str) -> Record:
    ident = _identifier(delivery_id)
    files = {name: info for name, info, _ in _snapshot(root, _inventory(root))}
    if not files:
        raise ValueError("Cannot create an empty delivery manifest.")
    return {"schemaVersion": MANIFEST, "delivery_id": ident, "files": files}


def _doc(path: Path, schema: str, limit: int = MAX_DOCUMENT) -> tuple[Record, str]:
    if not path.is_file():
        raise ValueError(f"Missing regular {schema} file.")
    raw = read_bounded_input_bytes(path, max_bytes=limit)
    data = json.loads(
        raw.decode(),
        object_pairs_hook=_records,
        parse_float=Decimal if schema == REQUIREMENTS else float,
    )
    if not isinstance(data, dict) or data.get("schemaVersion") != schema:
        raise ValueError(f"Expected {schema}.")
    _identifier(data.get("delivery_id"))
    return data, _sha(raw)


def _expected(doc: Record) -> dict[str, Record]:
    files = doc.get("files")
    if (
        set(doc) != {"schemaVersion", "delivery_id", "files"}
        or not isinstance(files, dict)
        or not 1 <= len(files) <= MAX_FILES
    ):
        raise ValueError("Invalid or empty delivery manifest.")
    if len({_name(n) for n in files}) != len(files):
        raise ValueError("Ambiguous manifest paths.")
    for item in files.values():
        if (
            not isinstance(item, dict)
            or set(item) != {"bytes", "sha256"}
            or type(item["bytes"]) is not int
            or not 0 <= item["bytes"] <= MAX_INPUT_BYTES
            or not isinstance(item["sha256"], str)
            or not re.fullmatch("[0-9a-f]{64}", item["sha256"])
        ):
            raise ValueError("Invalid file size or digest in manifest.")
    return files


def _requirements(doc: Record) -> Record | None:
    kind = doc.get("kind")
    if kind not in ("mcap", "trajectory"):
        raise ValueError("Expected delivery kind mcap or trajectory.")
    keys = {"schemaVersion", "delivery_id", "kind"}
    if kind == "mcap":
        numbers = {"min_recordings"}
        keys.add("input_contract")
    else:
        numbers = {"min_episodes", "min_frames", "action_dim", "state_dim"}
    if set(doc) != keys | numbers or any(type(doc[k]) is not int or doc[k] < 1 for k in numbers):
        raise ValueError(
            f"Invalid {kind} requirements. Expected positive integers for {sorted(numbers)}."
        )
    if kind == "mcap":
        return validate_input_contract(doc["input_contract"])
    return None


def _finite(n: Any) -> bool:
    return type(n) in (int, float) and abs(n) < MAX_MAGNITUDE and math.isfinite(n)


def _rows(raw: bytes, path: str, remaining: int, *, exact: bool = False):
    if path.endswith(".parquet"):
        from .mcap_parser import MAX_PARQUET_ROWS, _parse_parquet_bytes, parquet_total_rows

        try:
            import pyarrow as pa
        except ImportError as exc:
            raise UnsupportedCompressionError("Install worldflux-cli[parquet].") from exc
        try:
            count = parquet_total_rows(raw)
            if count > min(remaining, MAX_PARQUET_ROWS):
                raise DecodeLimitError("Trajectory row budget exhausted.")
            warnings: list[str] = []
            frames = _parse_parquet_bytes(raw, warnings)
        except pa.ArrowNotImplementedError as exc:
            raise UnsupportedCompressionError("Unsupported Parquet data.") from exc
        except pa.ArrowMemoryError as exc:
            raise DecodeLimitError("Parquet allocation failed.") from exc
        except pa.ArrowException as exc:
            raise ValueError("Malformed Parquet.") from exc
        if len(frames) > remaining:
            raise DecodeLimitError("Trajectory row budget exhausted.")
        if warnings or len(frames) != count:
            raise ValueError("Inconsistent Parquet rows.")
        yield from frames
    else:
        stream = io.BytesIO(raw)
        while line := stream.readline(MAX_LINE + 1):
            if len(line) > MAX_LINE:
                raise DecodeLimitError("JSONL line limit.")
            if not line.strip():
                continue
            if remaining <= 0:
                raise DecodeLimitError("Trajectory row budget exhausted.")
            remaining -= 1
            yield json.loads(line.decode(), object_pairs_hook=_records, parse_float=Decimal if exact else float)


def _trajectory(raw: bytes, path: str, rules: Record, frames: list[Record]) -> Record:
    # Per-file structural checks; episode order is checked across shards below.
    shard = []
    for pos, row in enumerate(_rows(raw, path, MAX_ROWS - len(frames))):
        if not isinstance(row, dict) or any(
            type(row.get(k)) is not int or not 0 <= row[k] < 2**63
            for k in ("episode_index", "frame_index")
        ):
            return {"code": "INVALID_INDEX", "row": pos}
        info = {"episode": row["episode_index"], "frame": row["frame_index"], "row": pos}
        if not _finite(row.get("timestamp")):
            return {**info, "code": "INVALID_TIMESTAMP"}
        for key, dim in (("action", "action_dim"), ("observation.state", "state_dim")):
            vector = row.get(key)
            if not isinstance(vector, list) or len(vector) != rules[dim]:
                return {
                    **info,
                    "code": "DIMENSION_MISMATCH",
                    "field": key,
                    "expected": rules[dim],
                    "actual": len(vector) if isinstance(vector, list) else None,
                }
            if not all(_finite(x) for x in vector):
                return {**info, "code": "INVALID_VECTOR", "field": key}
        shard.append(
            {
                k: row[k]
                for k in (
                    "episode_index",
                    "frame_index",
                    "timestamp",
                    "action",
                    "observation.state",
                )
            }
        )
    frames.extend(shard)
    return {"rows": len(shard)} if shard else {"code": "EMPTY_SHARD"}


def _quality(frames: list[Record], rules: Record, findings: list[Record]) -> Record:
    frames.sort(key=lambda f: (f["episode_index"], f["frame_index"]))
    counts: Counter[int] = Counter()
    last = None
    for row in frames:
        ep, idx = row["episode_index"], row["frame_index"]
        if idx != counts[ep] or (idx and row["timestamp"] <= last):
            findings.append(
                {
                    "severity": "REJECT",
                    "code": "FRAME_SEQUENCE" if idx != counts[ep] else "CLOCK_ORDER",
                    "episode": ep,
                    "frame": idx,
                }
            )
            return {"status": "INVALID"}
        last = row["timestamp"]
        counts[ep] += 1
    for key, value in [("min_frames", len(frames)), ("min_episodes", len(counts))]:
        if value < rules[key]:
            findings.append(
                {"severity": "REJECT", "code": key.upper(), "expected": rules[key], "actual": value}
            )
    summary = {"frames": len(frames), "episodes": len(counts)}
    if not frames:
        return {**summary, "status": "EMPTY"}
    audit = curate_frames(frames, file_name="delivery", check_video=False)
    # Heuristics are review prompts. They alone cannot establish a contractual breach.
    codes = {
        str(item["code"])
        for item in audit["dataset_checks"]["findings"]
        if item["severity"] in ("ERROR", "WARN", "WARNING")
    }
    if audit["dataset_checks"].get("incomplete"):
        findings.append({"severity": "INCOMPLETE", "code": "CURATION_INCOMPLETE"})
    if audit["zero_variance_action_dims"] or audit["zero_variance_state_dims"]:
        codes.add("CONSTANT_AXES")
    if audit["saturated_action_dims"]:
        codes.add("POSSIBLE_CLIPPING")
    flagged = [
        dict(episode=e["episode_index"], reasons=sorted(set(e["reasons"] + e["review_reasons"])))
        for e in audit["episodes"]
        if e["quarantined"] or e["review_reasons"]
    ]
    if codes or flagged:
        findings.append(
            {
                "severity": "REVIEW",
                "code": "TRAJECTORY_REVIEW",
                "episodes": len(flagged),
                "checks": sorted(codes),
            }
        )
    return {
        **summary,
        "status": "CHECKED",
        "flagged_episodes": flagged[:100],
        "flagged_count": len(flagged),
    }


def _recording(raw: bytes, contract: Record) -> Record:
    from .mcap_parser import MCAP_MAGIC

    if not raw.startswith(MCAP_MAGIC) or not raw.endswith(MCAP_MAGIC):
        return {"code": "INVALID_MCAP"}
    check = check_mcap_bytes(raw, contract)
    violations = []
    for item in check["required"] + check["optional"]:
        for issue in item["issues"]:
            violations.append({"topic": item["topic"], "code": issue["code"]})
        for ch in item["channels"]:
            for issue in ch["issues"]:
                violations.append(
                    {
                        "topic": item["topic"],
                        "channel": ch["channel_id"],
                        "code": issue["code"],
                        "messages": ch["message_count"],
                        "criteria": item["criteria"],
                        "clock": ch["clock"],
                    }
                )
    violations.extend(p for p in check.get("pairs", []) if p["status"] != "PASS")
    detail = {
        "checked_topics": len(check["required"])
        + sum(t["status"] != "ABSENT_OPTIONAL" for t in check["optional"]),
        "undeclared_channels": len(check["undeclared"]),
    }
    if check["status"] == "PASS":
        return detail
    return {
        **detail,
        "code": "INPUT_" + check["status"],
        "violations": violations[:MAX_VIOLATIONS],
        "violation_count": len(violations),
    }


def _redelivery(old_path: Path, receipt: Record) -> Record:
    prior, _ = _doc(old_path, RECEIPT)
    identity = prior.pop("report_sha256", None)
    if identity != _digest(prior) or any(
        prior.get(k) != receipt[k] for k in ("delivery_id", "requirements_sha256", "tool_version")
    ):
        raise ValueError(
            "Previous receipt failed verification or uses different delivery, rules or CLI version."
        )
    old = prior.get("inventory")
    if not isinstance(old, dict) or len(old) > MAX_FILES:
        raise ValueError("Invalid previous inventory.")
    for name in old:
        _name(name)
    current = receipt["inventory"]
    return {
        "previous_sha256": identity,
        "added": sorted(current.keys() - old.keys()),
        "removed": sorted(old.keys() - current.keys()),
        "changed": sorted(k for k in current.keys() & old.keys() if old[k] != current[k]),
    }


def _inspect_file(
    raw: bytes, name: str, rules: Record, contract: Record | None, frames: list[Record]
) -> Record:
    try:
        if contract is not None:
            return _recording(raw, contract)
        return _trajectory(raw, name, rules, frames)
    except (DecodeLimitError, RecursionError):
        return {"code": "CHECK_UNAVAILABLE", "reason": "DECODE_BUDGET"}
    except UnsupportedCompressionError:
        return {"code": "CHECK_UNAVAILABLE", "reason": "UNSUPPORTED_CODEC"}
    except (ValueError, ArithmeticError):
        return {"code": "UNREADABLE_DATA", "reason": "INVALID_FORMAT"}


def inspect_delivery(
    root: Path, manifest: Path, requirements: Path, previous: Path | None = None
) -> Record:
    """Inspect actual files once. Inventory integrity and buyer checks are independent."""
    doc, manifest_hash = _doc(manifest, MANIFEST)
    expected = _expected(doc)
    rules, policy_hash = _doc(requirements, REQUIREMENTS, MAX_CONTRACT_BYTES)
    contract = _requirements(rules)
    files = _inventory(root)
    actual: dict[str, Record] = {}
    findings: list[Record] = []
    checks: dict[str, Record] = {}
    frames: list[Record] = []
    seen: set[str] = set()
    inspected = 0
    telemetry_files = 0
    if doc["delivery_id"] != rules["delivery_id"]:
        findings.append({"severity": "REJECT", "code": "DELIVERY_ID_MISMATCH"})
    for name in sorted(expected.keys() - files.keys()):
        findings.append({"severity": "REJECT", "code": "MISSING", "file": name})
    for name, info, raw in _snapshot(root, files):
        actual[name] = info
        if name not in expected or info != expected[name]:
            findings.append(
                {
                    "severity": "REJECT",
                    "code": "UNDECLARED" if name not in expected else "MISMATCH",
                    "file": name,
                    "expected": expected.get(name),
                }
            )
            continue
        if contract is not None:
            if not name.endswith(".mcap"):
                findings.append({"severity": "REJECT", "code": "UNSUPPORTED_FILE", "file": name})
                continue
            if info["sha256"] in seen:
                findings.append({"severity": "REJECT", "code": "DUPLICATE_RECORDING", "file": name})
                continue
            seen.add(info["sha256"])
        else:
            if name.startswith(("meta/", "videos/")):
                checks[name] = {"status": "INVENTORY_ONLY"}
                continue
            if not name.endswith((".parquet", ".jsonl")):
                findings.append({"severity": "REJECT", "code": "UNSUPPORTED_FILE", "file": name})
                continue
        telemetry_files += 1
        detail = _inspect_file(raw, name, rules, contract, frames)
        code = detail.get("code")
        if code:
            incomplete = code in ("CHECK_UNAVAILABLE", "INPUT_INDETERMINATE")
            findings.append(
                {"severity": "INCOMPLETE" if incomplete else "REJECT", "file": name, **detail}
            )
        else:
            inspected += 1
            checks[name] = {"status": "PASS", **detail}
    for finding in findings:
        if "file" in finding:
            checks[finding["file"]] = {"status": finding["severity"], "code": finding["code"]}
    if contract is not None:
        unknown = sum(x["severity"] == "INCOMPLETE" for x in findings)
        summary = {
            "recordings": inspected,
            "unverified": unknown,
            "min_recordings": rules["min_recordings"],
        }
        if inspected + unknown < rules["min_recordings"]:
            findings.append(
                {
                    "severity": "REJECT",
                    "code": "MIN_RECORDINGS",
                    "expected": rules["min_recordings"],
                    "actual": inspected,
                }
            )
    elif telemetry_files != inspected or findings:
        summary = {"status": "NOT_SCORED"}
    else:
        summary = _quality(frames, rules, findings)
    levels = Counter(issue["severity"] for issue in findings)
    verdict = next((s for s in ("REJECT", "INCOMPLETE", "REVIEW") if levels[s]), "ACCEPT")
    result = {
        "schemaVersion": RECEIPT,
        "tool_version": __version__,
        "delivery_id": rules["delivery_id"],
        "kind": rules["kind"],
        "manifest_sha256": manifest_hash,
        "requirements_sha256": policy_hash,
        "verdict": verdict,
        "exit_code": EXIT[verdict],
        "findings": findings,
        "counts": dict(levels),
        "inventory": actual,
        "file_checks": dict(sorted(checks.items())),
        "expected_files": len(expected),
        "received_files": len(actual),
        "received_bytes": sum(v["bytes"] for v in actual.values()),
        "telemetry_files": telemetry_files,
        "passed_files": inspected,
        "summary": summary,
        "criteria": {
            k: v
            for k, v in rules.items()
            if k not in ("input_contract", "delivery_id", "kind", "schemaVersion")
        },
        "limits": {
            "files": MAX_FILES,
            "total_bytes": MAX_BATCH,
            "file_bytes": MAX_INPUT_BYTES,
            "frames": MAX_ROWS,
            "jsonl_line_bytes": MAX_LINE,
        },
        "scope": (
            "MCAP inventory and declared channel rules only. No physical safety or identity certification."
            if contract is not None
            else "Numeric trajectories only. meta/ and videos/ are inventory-only. "
            "Task success, rights, camera alignment and labels require independent review."
        ),
    }
    if previous:
        result["redelivery"] = _redelivery(previous, result)
    result["report_sha256"] = _digest(result)
    return result
