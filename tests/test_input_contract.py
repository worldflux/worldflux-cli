from __future__ import annotations

import base64
import json
from pathlib import Path

import pytest

from worldflux_cli.cli import run_cli
from worldflux_cli.input_contract import _same_schema
from worldflux_cli.mcap_parser import parse_container_bytes

_VECTORS = json.loads(
    (Path(__file__).resolve().parents[1] / "examples" / "input-contract-vectors.json").read_text(
        encoding="utf-8"
    )
)


def _inputs(tmp_path, case):
    path = tmp_path / "run.mcap"
    path.write_bytes(base64.b64decode(case["mcap_base64"], validate=True))
    contract = tmp_path / "contract.json"
    contract.write_text(json.dumps(case.get("contract", _VECTORS["contract"])), encoding="utf-8")
    return path, contract


def _run(path, contract, capsys):
    code = run_cli(["check-input", str(path), "--contract", str(contract), "--json"])
    captured = capsys.readouterr()
    assert not captured.err
    return code, json.loads(captured.out)


@pytest.mark.parametrize("case", _VECTORS["cases"], ids=[case["id"] for case in _VECTORS["cases"]])
def test_shared_cli_and_browser_ready_vectors(tmp_path, capsys, case):
    path, contract = _inputs(tmp_path, case)
    code, report = _run(path, contract, capsys)
    expected = case["expected"]
    assert report["schemaVersion"] == "wf-mcap-input-readiness-v1"
    assert code == report["exit_code"] == expected["exit_code"]
    assert report["status"] == expected["status"]
    issue_codes = [x["code"] for x in report["errors"]]
    for role in ("required", "optional"):
        items = report[role]
        assert (items[0]["status"] if items else None) == expected[role + "_status"]
        for item in items:
            issue_codes.extend(x["code"] for x in item["issues"])
            for channel in item["channels"]:
                issue_codes.extend(x["code"] for x in channel["issues"])
    assert issue_codes == expected["issue_codes"]
    assert [channel["topic"] for channel in report["undeclared"]] == expected["undeclared_topics"]

    if case["id"] == "pass_cdr_alias_and_unknown":
        clock = report["required"][0]["channels"][0]["clock"]
        assert clock["mean_rate_hz"] == 20 and clock["max_gap_ms"] == 50
        assert report["undeclared"][0]["decoded_message_count"] == 0
    elif case["id"] == "one_channel_cannot_mask_another":
        first, second = report["required"][0]["channels"]
        assert first["status"] == "PASS" and second["status"] == "FAIL"


def test_crc_error_is_machine_readable_and_does_not_pass(tmp_path, capsys):
    path, contract = _inputs(tmp_path, _VECTORS["cases"][0])
    raw = path.read_bytes()
    path.write_bytes(raw.replace(b"worldflux synthetic", b"worldflux Synthetic", 1))
    code, report = _run(path, contract, capsys)
    assert code == 2 and report["status"] == "INDETERMINATE"
    assert report["errors"][0]["code"] == "MCAP_UNREADABLE"
    assert "CRC32" in report["errors"][0]["detail"]


@pytest.mark.parametrize(
    "alteration",
    [
        "duplicate",
        "invalid_clock",
        "no_required",
        "unknown_key",
        "decimal_expansion",
        "numeric_string",
    ],
)
def test_malformed_contract_cannot_pass(tmp_path, capsys, alteration):
    path, contract = _inputs(tmp_path, _VECTORS["cases"][0])
    text = contract.read_text(encoding="utf-8")
    alterations = {
        "duplicate": lambda s: s.replace(
            '"clock": "log_time"', '"clock": "log_time", "clock": "publish_time"', 1
        ),
        "invalid_clock": lambda s: s.replace('"log_time"', '"message_header"', 1),
        "no_required": lambda s: json.dumps({**json.loads(s), "required": {}}),
        "unknown_key": lambda s: s.replace(
            '"min_messages": 4', '"min_messages": 4, "units": "m/s"'
        ),
        "decimal_expansion": lambda s: s.replace('"min_rate_hz": 20', '"min_rate_hz": 1e10000000'),
        "numeric_string": lambda s: s.replace('"min_rate_hz": 20', '"min_rate_hz": "20"'),
    }
    contract.write_text(alterations[alteration](text), encoding="utf-8")
    code, report = _run(path, contract, capsys)
    assert code == 2 and report["errors"][0]["code"] == "CONTRACT_UNREADABLE"


def test_no_schema_alias_outside_ros2_message_names():
    assert _same_schema("nav_msgs/Odometry", "nav_msgs/msg/Odometry", "cdr")
    assert not _same_schema("nav_msgs/Odometry", "nav_msgs/msg/Odometry", "json")
    assert not _same_schema("nav_msgs/msg/odometry", "nav_msgs/msg/Odometry", "cdr")
    assert not _same_schema("std_srvs/srv/SetBool", "std_srvs/msg/SetBool", "cdr")


def test_preflight_does_not_change_normal_parser_or_runtime_capture(tmp_path, capsys):
    path, contract = _inputs(tmp_path, _VECTORS["cases"][0])
    raw = path.read_bytes()
    before = parse_container_bytes(raw)
    timing = parse_container_bytes(raw, capture_mcap_timing=True)
    code, _ = _run(path, contract, capsys)
    assert code == 0
    assert before == parse_container_bytes(raw)
    assert timing == parse_container_bytes(raw, capture_mcap_timing=True)
