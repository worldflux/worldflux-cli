"""Opt-in local MCAP input readiness checks, separate from safety audit receipts."""

from __future__ import annotations

from collections import defaultdict
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re
from typing import Any

from .mcap_parser import McapChannelTiming, inspect_mcap_channels, read_bounded_input_bytes

CONTRACT_SCHEMA = "wf-mcap-input-contract-v1"
PAIRED_SCHEMA = "wf-mcap-input-contract-v2"
REPORT_SCHEMA = "wf-mcap-input-readiness-v1"
PAIRED_REPORT_SCHEMA = "wf-mcap-input-readiness-v2"
INPUT_ERRORS = (OSError, ValueError, ArithmeticError, RecursionError)
MAX_CONTRACT_BYTES = 256 * 1024
MAX_INPUT_BYTES = 256 * 1024 * 1024
_ROLES = ("required", "optional")
_REQUIRED_FIELDS = {"schema", "encoding", "clock", "min_messages"}
_OPTIONAL_FIELDS = {"min_rate_hz", "max_gap_ms"}
_ROS_MESSAGE = re.compile(r"([A-Za-z_][A-Za-z_0-9]*)/(?:msg/)?([A-Za-z_][A-Za-z_0-9]*)\Z")
_ENCODING = re.compile(r"[a-z0-9][a-z0-9.+_-]*\Z")
_EXIT_CODES = {"PASS": 0, "FAIL": 1, "INDETERMINATE": 2}


def _records(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    records: dict[str, Any] = {}
    for key, value in pairs:
        if key in records:
            raise ValueError(f"Duplicate contract key: {key!r}.")
        records[key] = value
    return records


def _valid_text(value: Any) -> bool:
    return isinstance(value, str) and bool(value) and value == value.strip() and value.isprintable()


def _parse_contract(raw: bytes) -> dict[str, Any]:
    document = json.loads(raw.decode("utf-8"), parse_float=Decimal, object_pairs_hook=_records)
    return validate_input_contract(document)


def validate_input_contract(document: Any) -> dict[str, Any]:
    """Validate decoded channel rules, preserving exact JSON decimals."""
    paired = isinstance(document, dict) and document.get("schemaVersion") == PAIRED_SCHEMA
    keys = {"schemaVersion", *_ROLES}
    if paired:
        keys.add("pairs")
    if not isinstance(document, dict) or set(document) != keys:
        raise ValueError("Contract requires schemaVersion, required/optional topics and pairs for v2.")
    if not paired and document["schemaVersion"] != CONTRACT_SCHEMA:
        raise ValueError(f"Expected contract schemaVersion {CONTRACT_SCHEMA} or {PAIRED_SCHEMA}.")
    if any(not isinstance(document[role], dict) for role in _ROLES) or not document["required"]:
        raise ValueError(
            "Contract requires at least one required topic and an optional topic object."
        )
    if document["required"].keys() & document["optional"].keys():
        raise ValueError("A topic cannot be both required and optional.")

    for role in _ROLES:
        for topic, spec in document[role].items():
            if not _valid_text(topic):
                raise ValueError("Contract topic names must be nonempty printable strings.")
            if not isinstance(spec, dict) or not _REQUIRED_FIELDS <= spec.keys() <= (
                _REQUIRED_FIELDS | _OPTIONAL_FIELDS
            ):
                raise ValueError(f"Invalid check fields for topic {topic!r}.")
            if not _valid_text(spec["schema"]):
                raise ValueError(f"Expected a nonempty schema name for {topic!r}.")
            if not isinstance(spec["encoding"], str) or not _ENCODING.fullmatch(spec["encoding"]):
                raise ValueError(f"Expected a lowercase encoding name for {topic!r}.")
            if spec["clock"] not in ("log_time", "publish_time"):
                raise ValueError(f"Expected log_time or publish_time for {topic!r}.")
            if type(spec["min_messages"]) is not int or spec["min_messages"] < 1:
                raise ValueError(f"min_messages for {topic!r} must be a positive integer.")
            for key in _OPTIONAL_FIELDS & spec.keys():
                value = spec[key]
                if type(value) is int:
                    value = Decimal(value)
                if type(value) is not Decimal or not value.is_finite() or value <= 0:
                    raise ValueError(f"{key} for {topic!r} must be a positive finite number.")
                if len(value.as_tuple().digits) > 30 or not -30 <= value.adjusted() <= 20:
                    raise ValueError(f"{key} for {topic!r} exceeds the supported decimal range.")
                spec[key] = value
    if paired:
        pairs = document["pairs"]
        if not isinstance(pairs, list) or not 1 <= len(pairs) <= 16:
            raise ValueError("Expected 1 to 16 explicit time pairs.")
        seen: set[frozenset[str]] = set()
        for pair in pairs:
            if not isinstance(pair, dict) or set(pair) != {"reference", "target", "max_skew_ns"}:
                raise ValueError("Time pairs require reference, target and max_skew_ns.")
            a, b = pair["reference"], pair["target"]
            required = document["required"]
            if not all(_valid_text(t) and t in required for t in (a, b)) or a == b:
                raise ValueError("Time pairs require two distinct required topics.")
            key = frozenset((a, b))
            if key in seen:
                raise ValueError("Duplicate time pair (including reversed topics).")
            seen.add(key)
            if required[a]["clock"] != required[b]["clock"]:
                raise ValueError("Time pairs require the same clock.")
            if type(pair["max_skew_ns"]) is not int or not 0 <= pair["max_skew_ns"] < 2**64:
                raise ValueError("max_skew_ns must be a nonnegative integer in uint64 range.")
    return document


def _same_schema(actual: str, expected: str, encoding: str) -> bool:
    if actual == expected:
        return True
    if encoding != "cdr":
        return False
    left, right = _ROS_MESSAGE.fullmatch(actual), _ROS_MESSAGE.fullmatch(expected)
    return bool(left and right and left.groups() == right.groups())


def _result_status(issues: list[dict[str, str]]) -> str:
    if any(issue["status"] == "FAIL" for issue in issues):
        return "FAIL"
    return "INDETERMINATE" if issues else "PASS"


def _issue(code: str, *, status: str = "FAIL") -> dict[str, str]:
    return {"code": code, "status": status}


def _check_clock(
    channel: McapChannelTiming, spec: dict[str, Any]
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    published = spec["clock"] == "publish_time"
    stamps = channel.publish_time_ns if published else channel.log_time_ns
    clock = {
        "basis": spec["clock"],
        "header_count": len(stamps),
        "mean_rate_hz": None,
        "max_gap_ms": None,
        "nonincreasing_intervals": None,
    }
    if (not stamps or len(stamps) != channel.total_messages
            or (published and len(channel.log_time_ns) != len(stamps))):
        return clock, [_issue("CLOCK_COVERAGE_INCOMPLETE", status="INDETERMINATE")]
    if published:
        matches = sum(a == b for a, b in zip(stamps, channel.log_time_ns, strict=True))
        clock["publish_equals_log_count"] = matches
        if matches == len(stamps):
            return clock, [_issue("PUBLISH_CLOCK_UNVERIFIED", status="INDETERMINATE")]
    if len(stamps) < 2:
        issues = []
        if _OPTIONAL_FIELDS & spec.keys():
            issues.append(_issue("TOO_FEW_CLOCK_SAMPLES", status="INDETERMINATE"))
        return clock, issues

    largest_gap = 0
    gap_index = 0
    nonincreasing = 0
    previous = stamps[0]
    for index in range(1, len(stamps)):
        stamp = stamps[index]
        delta = stamp - previous
        if delta > largest_gap:
            largest_gap, gap_index = delta, index
        nonincreasing += delta <= 0
        previous = stamp
    clock["nonincreasing_intervals"] = nonincreasing
    if nonincreasing:
        return clock, [_issue("CLOCK_NOT_INCREASING")]
    span_ns = stamps[-1] - stamps[0]
    rate_numerator = (len(stamps) - 1) * 1_000_000_000
    clock["mean_rate_hz"] = round(rate_numerator / span_ns, 6)
    clock["max_gap_ms"] = round(largest_gap / 1_000_000, 6)
    issues = []
    if "min_rate_hz" in spec:
        numerator, denominator = spec["min_rate_hz"].as_integer_ratio()
        if rate_numerator * denominator < span_ns * numerator:
            issues.append(_issue("RATE_BELOW_MINIMUM"))
    if "max_gap_ms" in spec:
        numerator, denominator = spec["max_gap_ms"].as_integer_ratio()
        if largest_gap * denominator > numerator * 1_000_000:
            clock["largest_gap_ns"] = [stamps[gap_index - 1], stamps[gap_index]]
            issues.append(_issue("GAP_ABOVE_MAXIMUM"))
    return clock, issues


def _channel_info(channel_id: int, timing: McapChannelTiming) -> dict[str, Any]:
    return {
        "channel_id": channel_id,
        "topic": timing.topic,
        "schema": timing.schema,
        "encoding": timing.encoding,
        "message_count": timing.total_messages,
        "decoded_message_count": timing.decoded_messages,
    }


def _check_channel(
    channel_info: dict[str, Any], timing: McapChannelTiming, spec: dict[str, Any]
) -> dict[str, Any]:
    issues = []
    if timing.encoding != spec["encoding"]:
        issues.append(_issue("ENCODING_MISMATCH"))
    if not _same_schema(timing.schema, spec["schema"], spec["encoding"]):
        issues.append(_issue("SCHEMA_MISMATCH"))
    if timing.total_messages < spec["min_messages"]:
        issues.append(_issue("TOO_FEW_MESSAGES"))
    if timing.decoded_messages < timing.total_messages:
        issues.append(_issue("PAYLOAD_DECODE_INCOMPLETE", status="INDETERMINATE"))
    clock, clock_issues = _check_clock(timing, spec)
    issues.extend(clock_issues)
    return {**channel_info, "status": _result_status(issues), "issues": issues, "clock": clock}


def _empty_result(input_name: str, contract_name: str) -> dict[str, Any]:
    return {
        "schemaVersion": REPORT_SCHEMA,
        "input_name": input_name,
        "contract_name": contract_name,
        "status": "INDETERMINATE",
        "exit_code": 2,
        "required": [],
        "optional": [],
        "undeclared": [],
        "errors": [],
    }


def _read_bounded(path: Path, limit: int) -> bytes:
    if not path.is_file():
        raise ValueError(f"Expected a regular local file: {path.name}")
    return read_bounded_input_bytes(path, max_bytes=limit)


def load_input_contract(path: Path) -> tuple[dict[str, Any], str]:
    """Read the exact same rules once for both recordings."""
    raw = _read_bounded(path, MAX_CONTRACT_BYTES)
    return _parse_contract(raw), hashlib.sha256(raw).hexdigest()


def _pair_check(
    pair: dict[str, Any], by_topic: dict[str, list[tuple[int, McapChannelTiming]]], clock: str,
    unavailable_clocks: set[int],
) -> dict[str, Any]:
    """Match monotone time streams once, in order, without dropping either boundary."""
    left, right = (by_topic.get(pair[key], ()) for key in ("reference", "target"))
    result = {**pair, "clock": clock, "status": "INDETERMINATE", "matched": None}
    if not left or not right:
        return {**result, "code": "PAIR_CHANNEL_MISSING"}
    if len(left) != 1 or len(right) != 1:
        return {**result, "code": "PAIR_CHANNEL_NOT_UNIQUE"}
    a, b = left[0][1], right[0][1]
    if left[0][0] in unavailable_clocks or right[0][0] in unavailable_clocks:
        return {**result, "code": "PAIR_CLOCK_UNAVAILABLE"}
    x, y = (c.log_time_ns if clock == "log_time" else c.publish_time_ns for c in (a, b))

    def unmatched(side: str, stamp: int) -> None:
        if "first_unmatched_ns" not in result:
            result.update(first_unmatched_ns=stamp, first_unmatched_side=side)

    i = j = matched = 0
    limit = pair["max_skew_ns"]
    # Matching the first feasible pair leaves the longest possible suffix.
    while i < len(x) and j < len(y):
        if x[i] + limit < y[j]:
            unmatched("reference", x[i])
            i += 1
        elif y[j] + limit < x[i]:
            unmatched("target", y[j])
            j += 1
        else:
            matched += 1
            i += 1
            j += 1
    if i < len(x):
        unmatched("reference", x[i])
    if j < len(y):
        unmatched("target", y[j])
    result.update(matched=matched, reference_count=len(x), target_count=len(y))
    if matched == len(x) == len(y):
        return {**result, "status": "PASS"}
    return {**result, "status": "FAIL", "code": "PAIR_UNMATCHED"}


def read_checked_mcap(path: Path, contract: dict[str, Any], contract_path: Path) -> tuple[bytes, dict[str, Any]]:
    raw = _read_bounded(path, MAX_INPUT_BYTES)
    report = _empty_result(path.name, contract_path.name)
    return raw, _evaluate_channels(inspect_mcap_channels(raw), contract, report)


def check_mcap_bytes(raw: bytes, contract: dict[str, Any]) -> dict[str, Any]:
    """Apply validated rules to the same immutable bytes used for delivery identity."""
    if len(raw) > MAX_INPUT_BYTES:
        raise ValueError("MCAP exceeds input contract byte limit.")
    return _evaluate_channels(inspect_mcap_channels(raw), contract, _empty_result("", ""))


def check_mcap_input(input_path: Path, contract_path: Path) -> dict[str, Any]:
    """Check a local MCAP against an explicit topic and recording contract."""
    report = _empty_result(input_path.name, contract_path.name)
    try:
        contract, _ = load_input_contract(contract_path)
        if "pairs" in contract:
            report.update(schemaVersion=PAIRED_REPORT_SCHEMA, pairs=[])
    except INPUT_ERRORS as exc:
        report["errors"] = [{"code": "CONTRACT_UNREADABLE", "detail": str(exc)}]
        return report

    try:
        return read_checked_mcap(input_path, contract, contract_path)[1]
    except INPUT_ERRORS as exc:
        report["errors"] = [{"code": "MCAP_UNREADABLE", "detail": str(exc)}]
        return report


def _evaluate_channels(
    channels: dict[int, McapChannelTiming], contract: dict[str, Any], report: dict[str, Any]
) -> dict[str, Any]:
    by_topic: dict[str, list[tuple[int, McapChannelTiming]]] = defaultdict(list)
    for channel_id, timing in sorted(channels.items()):
        by_topic[timing.topic].append((channel_id, timing))
    declared = contract["required"].keys() | contract["optional"].keys()
    for role in _ROLES:
        for topic, spec in sorted(contract[role].items()):
            instances = [
                _check_channel(_channel_info(channel_id, timing), timing, spec)
                for channel_id, timing in by_topic.get(topic, ())
            ]
            issues = [issue for channel in instances for issue in channel["issues"]]
            if not instances and role == "required":
                issues.append(_issue("REQUIRED_TOPIC_MISSING"))
            status = (
                "ABSENT_OPTIONAL"
                if not instances and role == "optional"
                else _result_status(issues)
            )
            report[role].append(
                {
                    "topic": topic,
                    "status": status,
                    "channels": instances,
                    "issues": issues if not instances else [],
                    "criteria": {
                        k: str(v) if k in _OPTIONAL_FIELDS else v for k, v in spec.items()
                    },
                }
            )
    report["undeclared"] = [
        {**_channel_info(channel_id, timing), "status": "UNDECLARED"}
        for channel_id, timing in sorted(channels.items())
        if timing.topic not in declared
    ]
    statuses = {item["status"] for role in _ROLES for item in report[role]}
    if "pairs" in contract:
        report["schemaVersion"] = PAIRED_REPORT_SCHEMA
        # Preserve channel identity. A rate/gap violation does not invalidate the timestamps.
        unavailable_clocks = {
            ch["channel_id"] for item in report["required"] for ch in item["channels"]
            if any(issue["code"] in {
                "CLOCK_NOT_INCREASING", "CLOCK_COVERAGE_INCOMPLETE",
                "PUBLISH_CLOCK_UNVERIFIED", "TOO_FEW_CLOCK_SAMPLES",
            } for issue in ch["issues"])
        }
        report["pairs"] = [
            _pair_check(pair, by_topic, contract["required"][pair["reference"]]["clock"], unavailable_clocks)
            for pair in contract["pairs"]
        ]
        statuses.update(pair["status"] for pair in report["pairs"])
    status = next((value for value in ("FAIL", "INDETERMINATE") if value in statuses), "PASS")
    report.update({"status": status, "exit_code": _EXIT_CODES[status]})
    return report
