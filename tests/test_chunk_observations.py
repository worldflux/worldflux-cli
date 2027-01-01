"""Action timing, boundary localization and cross-format parity regressions."""

from __future__ import annotations

import base64
import csv
import json
from pathlib import Path
import shutil
import subprocess

import pytest

from worldflux_cli.chunk_audit import audit_action_chunks
from worldflux_cli.cli import run_cli
from worldflux_cli.mcap_parser import parse_container_bytes
from worldflux_cli.mcp_server import handle_mcp_message


def _frames(n=34, episode=0):
    return [
        {
            "episode_index": episode,
            "frame_index": i,
            "timestamp": i / 30,
            "action": [0.01 * i, 0.2],
            "observation.state": [0.01 * i, 0.2],
            "chunk_id": i // 16,
            "inference_ms": 10.0,
        }
        for i in range(n)
    ]


def _audit(rows, **options):
    return audit_action_chunks(rows, file_name="rollout.jsonl", **options)


def _write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf8")


def _late_rows():
    rows = _frames() + _frames(episode=9)
    for row in rows[50:]:
        row["action"][0] += 0.9
        row["timestamp"] += 0.15
    rows[50]["inference_ms"] = 70.0
    return rows


@pytest.mark.parametrize(
    "latency,limit,stalls", [(49.0, 60.0, 0), (15.01, 15.0, 1), (50.0, None, 0), (50.0001, None, 1)]
)
def test_configured_inference_threshold_is_used(latency, limit, stalls):
    rows = _frames()
    rows[8]["inference_ms"] = latency
    result = _audit(rows, max_inference_ms=limit)
    assert result["stall_count"] == result["inference_overrun_count"] == stalls
    assert result["explicit_inference_count"] == 34
    assert result["frame_gap_count"] == 0 and result["passed"] is (stalls == 0)
    assert result["max_inference_ms"] == (limit if limit is not None else 50.0)
    assert result["chunk_audit_sha256"] != _audit(rows, max_inference_ms=30.0)["chunk_audit_sha256"]


def test_inference_and_gap_are_independent_but_stalls_count_once():
    rows = _late_rows()
    report = _audit(rows)
    assert report["total_transitions"] == 66 and report["timing_observation_count"] == 68
    assert (
        report["stall_count"] == report["frame_gap_count"] == report["inference_overrun_count"] == 1
    )
    event = report["timing_overruns"][0]
    assert event["inference_overrun"] and event["frame_gap"]
    assert (
        event["episode_index"] == 9 and event["step"] == 16 and event["frame_index_in_audit"] == 50
    )
    assert report["boundary_spikes"][0]["frame_index_in_audit"] == 50
    assert report["stall_rate_pct"] == 1.47
    rows[50]["inference_ms"] = 1.0
    assert _audit(rows)["frame_gap_count"] == 1
    assert _audit(rows, max_gap_ms=200)["stall_count"] == 0


def test_rate_never_exceeds_observed_frames():
    rows = _frames()
    rows[0]["inference_ms"] = 51.0
    assert _audit(rows)["stall_rate_pct"] == 2.94
    for row in rows:
        row["inference_ms"] = 75.0
    report = _audit(rows)
    assert report["stall_rate_pct"] == 100
    assert report["stall_count"] == 34 and report["escalation_detected"]
    assert len(report["timing_overruns"]) == 15


@pytest.mark.parametrize("kind", ["one", "short", "isolated", "no_time", "partial_time"])
def test_insufficient_motion_or_timing_is_not_a_pass(tmp_path, capsys, kind):
    rows = _frames()
    if kind == "one":
        rows = rows[:1]
    elif kind == "short":
        rows = rows[:12]
    elif kind == "isolated":
        for i, row in enumerate(rows):
            row["episode_index"] = i
    else:
        for row in rows:
            del row["inference_ms"]
            if kind == "no_time" or row["frame_index"] == 11:
                del row["timestamp"]
    report = _audit(rows)
    assert not report["passed"] and report["severity"] == "NOT_EVALUATED"
    if kind == "partial_time":
        assert report["timing_status"] == "PARTIAL"
    path = tmp_path / "shift.jsonl"
    _write(path, rows)
    assert run_cli(["chunk-audit", str(path), "--json", "--fail-on-issues"]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["coverage"]["status"] == "partial" and result["coverage"]["reasons"]
    assert result["severity"] == "NOT_EVALUATED" and not result["passed"]


@pytest.mark.parametrize(
    "replacement,reason",
    [
        ({"action": [None, 0.2]}, "invalid_action"),
        ({"action": [float("nan"), 0.2]}, "invalid_action"),
        ({"action": [0.2]}, "action_width_changed"),
        ({"observation.state": [True, 0.2]}, "invalid_state"),
        ({"inference_ms": -1}, "invalid_inference_ms"),
        ({"timestamp": 9 / 30}, "timestamp_not_increasing"),
        ({"frame_index": 9.1}, "invalid_episode_or_frame_index"),
        ({"chunk_id": {}}, "invalid_chunk_id"),
    ],
)
def test_bad_samples_are_localized_instead_of_imputed(replacement, reason):
    rows = _frames()
    rows[10].update(replacement)
    report = _audit(rows)
    assert not report["passed"] and report["integrity_issue_count"] == 1
    assert report["integrity_issues"] == [
        {"episode_index": 0, "step": 10, "frame_index_in_audit": 10, "reason": reason}
    ]
    assert report["boundary_spike_count"] == 0


def test_index_break_is_not_a_boundary_jump():
    rows = _frames()
    del rows[15]
    report = _audit(rows)
    assert report["integrity_counts"] == {"frame_index_discontinuity": 1}
    assert report["integrity_issues"][0]["step"] == 16
    assert report["boundary_count"] == 1 and report["boundary_spike_count"] == 0


def test_explicit_chunk_trigger_escalation_does_not_require_latency_column():
    rows = _frames()
    for i, row in enumerate(rows):
        row["chunk_id"] = i
        del row["inference_ms"]
    report = _audit(rows)
    assert report["explicit_chunk_triggers"] == 33
    assert report["escalation_detected"] and not report["passed"]


def test_a_parked_arm_is_not_a_stale_command():
    rows = _frames()
    for i, row in enumerate(rows):
        row["action"] = [0.1] * 5 + [float(i % 2)]
        row["observation.state"] = row["action"].copy()
    assert _audit(rows)["passed"]
    for i, row in enumerate(rows):
        row["observation.state"][0] = i * 0.01
    report = _audit(rows)
    assert report["stale_repeat_runs"] == 1
    assert report["stale_repeat_windows"] == [
        {
            "episode_index": 0,
            "step": 0,
            "last_step": 33,
            "repeat_count": 33,
            "frame_index_in_audit": 0,
            "last_frame_index_in_audit": 33,
            "duration_ms": 1100.0,
            "state_path_l2": 0.33,
        }
    ]
    for row in rows:
        del row["timestamp"]
    assert _audit(rows)["stale_repeat_windows"][0]["duration_ms"] is None


def test_one_transition_and_gap_budget_edge():
    rows = _frames(2)
    rows[1]["chunk_id"] = 1
    for row in rows:
        del row["inference_ms"]
    rows[1]["timestamp"] = 0.05
    report = _audit(rows, chunk_size=1)
    assert report["passed"]
    assert report["timing_observation_count"] == report["timed_transition_count"] == 1
    assert report["frame_interval_count"] == report["boundary_count"] == 1
    rows[1]["timestamp"] = 0.050001
    report = _audit(rows, chunk_size=1)
    assert not report["passed"]
    assert report["frame_gap_count"] == report["stall_count"] == 1
    assert report["stall_rate_pct"] == 100.0


def test_compare_raw_boundary_jump_before_rounding():
    rows = _frames()
    for i, row in enumerate(rows):
        row["action"] = [0.0 if i < 16 else 0.250001, 0.0, 0.0, 0.0, 0.0, 0.0]
        row["observation.state"] = row["action"].copy()
    report = _audit(rows)
    assert report["boundary_spike_count"] == 1
    assert report["boundary_spikes"][0]["delta_l2"] == 0.250001
    for row in rows[16:]:
        row["action"][0] = 0.25
    assert _audit(rows)["boundary_spike_count"] == 0


@pytest.mark.parametrize(
    "options",
    [
        {"control_hz": float("nan")},
        {"control_hz": float("inf")},
        {"chunk_size": True},
        {"chunk_size": 2.5},
        {"max_inference_ms": 0},
        {"max_gap_ms": -3},
        {"boundary_spike_ratio": float("nan")},
        {"max_stale_repeat": 0},
    ],
)
def test_invalid_detector_settings_fail_before_input(options):
    with pytest.raises(ValueError):
        _audit([], **options)


def test_mcp_timing_overrides_match_cli(tmp_path, capsys):
    path = tmp_path / "latency.jsonl"
    _write(path, _late_rows())
    assert (
        run_cli(
            ["chunk-audit", str(path), "--json", "--max-inference-ms", "80", "--max-gap-ms", "200"]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    call = handle_mcp_message(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "worldflux_chunk_audit",
                "arguments": {"path": str(path), "max_inference_ms": 80, "max_gap_ms": 200},
            },
        }
    )
    assert call["result"]["structuredContent"] == result
    assert not result["passed"] and result["stall_count"] == 0


def test_global_and_local_row_positions_are_both_preserved(tmp_path, capsys):
    rows = _late_rows()
    _write(tmp_path / "first.jsonl", rows[:34])
    _write(tmp_path / "second.jsonl", rows[34:])
    assert run_cli(["chunk-audit", str(tmp_path), "--json", "--fail-on-issues"]) == 1
    result = json.loads(capsys.readouterr().out)
    for item in (result["timing_overruns"][0], result["boundary_spikes"][0]):
        assert item["episode_index"] == 9 and item["step"] == 16
        assert item["source_file"] == "second.jsonl" and item["decoded_row_in_file"] == 16
        assert item["frame_index_in_audit"] == 50


def test_recording_formats_and_browser_share_chunk_evidence(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    rows = _late_rows()
    _write(tmp_path / "test.jsonl", rows)
    with (tmp_path / "test.csv").open("w", encoding="utf8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(
            [
                "episode_index",
                "frame_index",
                "timestamp",
                "action_0",
                "action_1",
                "state_0",
                "state_1",
                "inference_ms",
                "chunk_id",
            ]
        )
        for row in rows:
            writer.writerow(
                [
                    row["episode_index"],
                    row["frame_index"],
                    row["timestamp"],
                    *row["action"],
                    *row["observation.state"],
                    row["inference_ms"],
                    row["chunk_id"],
                ]
            )
    pq.write_table(pa.Table.from_pylist(rows), tmp_path / "test.parquet", compression="NONE")
    nested = [dict(row) for row in rows]
    for row in nested:
        row["chunk_state"] = {
            "inference_ms": row.pop("inference_ms"),
            "chunk_id": row.pop("chunk_id"),
        }
    pq.write_table(pa.Table.from_pylist(nested), tmp_path / "nested.parquet", compression="NONE")
    expected = _audit(rows)
    vectors = []
    for path in sorted(tmp_path.iterdir()):
        raw = path.read_bytes()
        parsed = parse_container_bytes(raw)
        result = _audit(parsed.clean_frames)
        assert result["chunk_audit_sha256"] == expected["chunk_audit_sha256"], path.name
        assert result["boundary_spikes"][0]["frame_index_in_audit"] == 50
        vectors.append(base64.b64encode(raw).decode("ascii"))
    if not shutil.which("node"):
        pytest.skip("Browser checks need Node")
    script = """
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {auditFileBuffer} from './landing-page/app/audit/mcap-browser-parser.ts';
const [vectors, expected] = JSON.parse(readFileSync(0,'utf8'));
for(const raw of vectors){
 const data=Uint8Array.from(Buffer.from(raw,'base64'));
 const report=(await auditFileBuffer('rollout.jsonl',data.buffer)).chunkAudit;
 assert.equal(report.chunkAuditSha256,expected);
 assert.equal(report.inferenceOverrunCount,1);
 assert.equal(report.frameGapCount,1);
 assert.equal(report.boundarySpikes[0].frameIndexInAudit,50);
}
"""
    subprocess.run(
        ["node", "--experimental-strip-types", "--input-type=module", "-e", script],
        cwd=Path(__file__).resolve().parents[3],
        input=json.dumps([vectors, expected["chunk_audit_sha256"]]),
        text=True,
        check=True,
    )


@pytest.mark.parametrize("field", ["timestamp_ns", "log_time_ns"])
@pytest.mark.parametrize("origin", [0, 1_798_685_500_123_456_879])
@pytest.mark.parametrize("interval", [1, 49_999_999, 50_000_000, 50_000_001, 300_000_000_001])
def test_nanosecond_intervals_are_subtracted_before_float_conversion(field, origin, interval, tmp_path, capsys):
    rows = [{field: origin + i * interval, "action": [i / 100]} for i in range(2)]
    limit = 300_000 if interval > 100_000_000_000 else 50
    failed = interval > limit * 1_000_000
    report = _audit(rows, chunk_size=1, max_gap_ms=limit)
    assert report["timed_transition_count"] == 1 and report["frame_interval_count"] == 1
    assert report["max_frame_interval_ns"] == interval
    assert report["frame_gap_count"] == int(failed)
    assert report["timing_status"] == ("FAIL" if failed else "PASS")
    assert report["passed"] == (not failed)
    if failed:
        assert report["timing_overruns"][0]["frame_gap_ns"] == interval
    path = tmp_path / "nano.jsonl"
    _write(path, rows)
    assert run_cli(["chunk-audit", str(path), "--chunk-size", "1", "--max-gap-ms", str(limit),
                    "--json", "--fail-on-issues"]) == int(failed)
    assert json.loads(capsys.readouterr().out)["max_frame_interval_ns"] == interval


@pytest.mark.parametrize(("last", "reason"), [
    ({"timestamp_ns": .5}, "invalid_timestamp_precision"),
    ({"timestamp_ns": 1.79e18}, "invalid_timestamp_precision"),
    ({"timestamp_ns": False}, "invalid_timestamp"),
    ({"timestamp_ns": "5"}, "invalid_timestamp"),
    ({"timestamp_ns": 10}, "timestamp_not_increasing"),
    ({"timestamp_ns": 9}, "timestamp_not_increasing"),
    ({"log_time_ns": 15}, "timestamp_source_changed"),
    ({"timestamp": .15}, "timestamp_source_changed"),
])
def test_invalid_or_switched_clock_cannot_approve_a_chunk(last, reason):
    report = _audit([{"timestamp_ns": 10, "action": [0]}, {**last, "action": [.01]}], chunk_size=1)
    assert not report["passed"] and report["timing_status"] == "FAIL"
    assert report["integrity_counts"] == {reason: 1}
    assert report["frame_interval_count"] == 0 and report["max_frame_interval_ns"] is None


def test_missing_clock_never_falls_back_to_row_position():
    rows = [{"frame_index": i, "timestamp_ns": i * 10_000_000, "action": [i / 100]} for i in range(5)]
    del rows[2]["timestamp_ns"]
    partial = _audit(rows, chunk_size=1)
    assert partial["timing_status"] == "PARTIAL" and partial["timed_transition_count"] == 2
    for row in rows:
        row.pop("timestamp_ns", None)
    missing = _audit(rows, chunk_size=1)
    assert not missing["passed"] and missing["timing_status"] == "NOT_EVALUATED"
    assert missing["frame_interval_count"] == 0


def test_overflowing_action_delta_keeps_clock_observation_but_is_not_a_timed_transition():
    rows = [{"timestamp": i / 100, "action": [a]} for i, a in enumerate([1e308, -1e308])]
    result = _audit(rows, chunk_size=1)
    assert result["integrity_counts"] == {"invalid_action_delta": 1}
    assert result["timing_observation_count"] == 1
    assert result["timed_transition_count"] == result["total_transitions"] == 0
    assert not result["passed"]
