"""Opt-in local MCAP input readiness checks, separate from safety audit receipts."""

from __future__ import annotations

from collections import defaultdict
from decimal import Decimal
import json
from pathlib import Path
import re
from typing import Any

from .mcap_parser import McapChannelTiming, inspect_mcap_channels

CONTRACT_SCHEMA = "wf-mcap-input-contract-v1"
REPORT_SCHEMA = "wf-mcap-input-readiness-v1"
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


def _parse_contract(raw: bytes) -> dict[str, dict[str, Any]]:
    document = json.loads(raw.decode("utf-8"), parse_float=Decimal, object_pairs_hook=_records)
    if not isinstance(document, dict) or set(document) != {"schemaVersion", *_ROLES}:
        raise ValueError("Contract requires schemaVersion and required/optional topic objects.")
    if document["schemaVersion"] != CONTRACT_SCHEMA:
        raise ValueError(f"Expected contract schemaVersion {CONTRACT_SCHEMA}.")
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
    return {role: document[role] for role in _ROLES}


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
    if not stamps or len(stamps) < channel.total_messages:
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
    nonincreasing = 0
    previous = stamps[0]
    for index in range(1, len(stamps)):
        stamp = stamps[index]
        delta = stamp - previous
        largest_gap = max(largest_gap, delta)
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
        raise ValueError("Expected a regular local file.")
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError(f"Input exceeds {limit} bytes.")
    return raw


def check_mcap_input(input_path: Path, contract_path: Path) -> dict[str, Any]:
    """Check a local MCAP against an explicit topic and recording contract."""
    report = _empty_result(input_path.name, contract_path.name)
    try:
        contract = _parse_contract(_read_bounded(contract_path, MAX_CONTRACT_BYTES))
    except (OSError, ValueError, ArithmeticError, RecursionError) as exc:
        report["errors"] = [{"code": "CONTRACT_UNREADABLE", "detail": str(exc)}]
        return report

    try:
        channels = inspect_mcap_channels(_read_bounded(input_path, MAX_INPUT_BYTES))
    except (OSError, ValueError, ArithmeticError, RecursionError) as exc:
        report["errors"] = [{"code": "MCAP_UNREADABLE", "detail": str(exc)}]
        return report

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
    status = next((value for value in ("FAIL", "INDETERMINATE") if value in statuses), "PASS")
    report.update({"status": status, "exit_code": _EXIT_CODES[status]})
    return report
