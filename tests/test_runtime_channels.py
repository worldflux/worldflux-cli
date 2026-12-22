"""Real MCAP message records for RT02's pre-merge timing diagnostics."""

from dataclasses import replace
import json
from pathlib import Path
import struct

import pytest

from worldflux_cli.cli import run_cli
from worldflux_cli.mcap_parser import MCAP_MAGIC, parse_container_bytes
from worldflux_cli.runtime_audit import audit_runtime_telemetry

EPOCH_NS = 1_764_000_000_000_000_000
MS = 1_000_000
TWIST = b"\x00\x01\x00\x00" + struct.pack("<6d", 0.2, 0, 0, 0, 0, 0)


def _record(opcode: int, data: bytes) -> bytes:
    return struct.pack("<BQ", opcode, len(data)) + data


def _string(value: str) -> bytes:
    payload = value.encode()
    return struct.pack("<I", len(payload)) + payload


def _message(channel, sequence, elapsed_ms, *, published_ms=None, payload=TWIST):
    stamp = EPOCH_NS + elapsed_ms * MS
    published = stamp if published_ms is None else EPOCH_NS + published_ms * MS
    return _record(0x05, struct.pack("<HIQQ", channel, sequence, stamp, published) + payload)


def _mcap(topics, messages, *, chunk_at=None):
    header = _record(0x01, _string("ros2") + _string("test"))
    schema = _record(
        0x03,
        struct.pack("<H", 1)
        + _string("geometry_msgs/msg/Twist")
        + _string("ros2msg")
        + struct.pack("<I", 0),
    )
    channels = b"".join(
        _record(
            0x04, struct.pack("<HH", i, 1) + _string(topic) + _string("cdr") + struct.pack("<I", 0)
        )
        for i, topic in topics.items()
    )
    if chunk_at is not None:
        blocks = (b"".join(messages[:chunk_at]), b"".join(messages[chunk_at:]))
        messages = [
            _record(
                0x06,
                struct.pack("<QQQI", 0, 0, len(block), 0)
                + _string("")
                + struct.pack("<Q", len(block))
                + block,
            )
            for block in blocks
        ]
    data_end = _record(0x0F, struct.pack("<I", 0))
    footer = _record(0x02, struct.pack("<QQI", 0, 0, 0))
    return (
        MCAP_MAGIC
        + header
        + schema
        + channels
        + b"".join(messages)
        + data_end
        + footer
        + MCAP_MAGIC
    )


def _run(path: Path, capsys):
    code = run_cli(["runtime-audit", str(path), "--json", "--fail-on-issues"])
    return code, json.loads(capsys.readouterr().out)


def _streams(report):
    return {(c["source_index"], c["channel_id"]): c for c in report["mcap_timing"]["channels"]}


@pytest.mark.parametrize("phase_ms", [1, 10])
@pytest.mark.parametrize("has_sequence", [True, False])
def test_loss_is_visible_before_merging_and_time_alone_does_not_block(
    tmp_path,
    capsys,
    phase_ms,
    has_sequence,
):
    messages = []
    for i in range(100):
        messages.append(_message(1, 501 + i, 20 * i))
        if not 40 <= i < 50:
            messages.append(_message(2, i + 1 if has_sequence else 0, 20 * i + phase_ms))
    path = tmp_path / "interleaved.mcap"
    path.write_bytes(_mcap({1: "/cmd_vel", 2: "/velocity"}, messages, chunk_at=83))
    code, report = _run(path, capsys)
    streams = _streams(report)
    assert streams[0, 1]["messages_seen"] == 100
    assert streams[0, 1]["counter_jump_intervals"] == 0
    assert streams[0, 2]["messages_seen"] == 90
    assert streams[0, 2]["record_gap_intervals"] == 1
    assert streams[0, 2]["max_positive_record_interval_ns"] == 220 * MS
    assert streams[0, 2]["estimated_missing_sequence_values"] == (10 if has_sequence else None)
    assert report["summary"]["dds_drop_count"] == 0
    assert report["verdict"] == ("FAIL" if has_sequence else "WARN")
    assert code == int(has_sequence)
    gap = next(
        f for f in report["findings"] if f["subtype"].startswith("MCAP_") and "GAP" in f["subtype"]
    )
    assert gap["examples"][0]["channel_id"] == 2
    assert gap["examples"][0]["log_delta_ns"] == 220 * MS


def test_same_topic_different_channels_rates_and_files_do_not_share_counters(tmp_path, capsys):
    for file_index, origin in enumerate((1, 501)):
        events = [(20 * i, 1, origin + i) for i in range(100)]
        events += [(3 + 50 * i, 2, origin + 200 + i) for i in range(41)]
        (tmp_path / f"run-{file_index}.mcap").write_bytes(
            _mcap(
                {1: "/velocity", 2: "/velocity"},
                [_message(cid, seq, t) for t, cid, seq in sorted(events)],
            )
        )
    # A non-MCAP stream retains the legacy path by itself in the same directory.
    (tmp_path / "run-z.jsonl").write_text(
        '{"episode_index": 1, "timestamp": 0, "seq": 900, "ego_speed_mps": 0.2}\n',
        encoding="utf-8",
    )
    code, report = _run(tmp_path, capsys)
    streams = _streams(report)
    assert code == 0 and report["verdict"] == "PASS"
    assert set(streams) == {(0, 1), (0, 2), (1, 1), (1, 2)}
    assert {stream["estimated_period_ns"] for stream in streams.values()} == {20 * MS, 50 * MS}
    assert report["summary"]["mcap_counter_jump_intervals"] == 0


def test_unexplained_counter_origin_change_is_not_a_missing_message_claim(tmp_path, capsys):
    messages = [_message(1, i + (500 if i >= 20 else 1), i * 20) for i in range(50)]
    path = tmp_path / "new-origin.mcap"
    path.write_bytes(_mcap({1: "/velocity"}, messages))
    code, report = _run(path, capsys)
    stream = _streams(report)[0, 1]
    assert code == 0 and report["verdict"] == "PASS"
    assert stream["counter_jump_intervals"] == 1
    assert stream["record_gap_intervals"] == 0
    assert stream["estimated_missing_sequence_values"] is None


def test_same_channel_interleaved_publishers_disable_counter_estimate(tmp_path, capsys):
    events = []
    for i in range(75):
        if 30 <= i < 40:
            continue
        # MCAP does not identify the writers when both sequences use one channel.
        events.append(_message(1, i // 2 + (501 if i % 2 else 1), i * 20))
    path = tmp_path / "shared-channel.mcap"
    path.write_bytes(_mcap({1: "/velocity"}, events))
    code, report = _run(path, capsys)
    stream = _streams(report)[0, 1]
    assert code == 0 and report["verdict"] == "WARN"
    assert stream["counter_order_discontinuities"] > 0
    assert stream["record_gap_intervals"] == 1
    assert stream["estimated_missing_sequence_values"] is None


def test_uint32_rollover_is_contiguous_and_clock_regressions_are_separate(tmp_path, capsys):
    path = tmp_path / "clock.mcap"
    path.write_bytes(
        _mcap(
            {1: "/velocity"},
            [
                _message(
                    1,
                    (2**32 - 12 + i) % 2**32,
                    i * 20 if i < 30 else (i - 30) * 20,
                    published_ms=(i if i < 36 else i - 36) * 20 + 1,
                )
                for i in range(65)
            ],
        )
    )
    code, report = _run(path, capsys)
    stream = _streams(report)[0, 1]
    assert code == 0 and report["verdict"] == "WARN"
    assert stream["counter_order_discontinuities"] == 0
    assert stream["counter_jump_intervals"] == 0
    assert stream["record_time_regressions"] == stream["publish_time_regressions"] == 1
    assert stream["record_gap_intervals"] == 0


def test_variable_rate_largest_interval_is_reported_without_periodic_gap_finding(tmp_path, capsys):
    stamp_ms = 0
    events = []
    for i in range(60):
        events.append(_message(1, 0, stamp_ms))
        stamp_ms += 120 if i % 3 == 0 else 20
    path = tmp_path / "variable.mcap"
    path.write_bytes(_mcap({1: "/event_driven"}, events))
    code, report = _run(path, capsys)
    stream = _streams(report)[0, 1]
    assert code == 0 and report["verdict"] == "PASS"
    assert stream["timing_status"] == "variable"
    assert stream["record_gap_intervals"] == 0
    assert stream["max_positive_record_interval_ns"] == 120 * MS
    assert stream["estimated_period_ns"] is None


def test_decode_error_is_not_an_mcap_gap_and_opt_in_preserves_normal_frames(tmp_path, capsys):
    path = tmp_path / "undecodable.mcap"
    raw = _mcap(
        {1: "/velocity"},
        [
            _message(1, i + 1, i * 20, payload=TWIST if i != 20 else b"\x00\x01\x00\x00")
            for i in range(40)
        ],
    )
    before = parse_container_bytes(raw)
    with_timing = parse_container_bytes(raw, capture_mcap_timing=True)
    assert before == replace(with_timing, mcap_channels=None)
    path.write_bytes(raw)
    code, report = _run(path, capsys)
    assert code == 1 and report["summary"]["undecoded_message_count"] == 1
    assert _streams(report)[0, 1]["messages_seen"] == 40
    assert report["summary"]["mcap_record_gap_intervals"] == 0
    assert [finding["code"] for finding in report["findings"]] == ["RT00"]


def test_capped_header_analysis_reports_partial_coverage(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr("worldflux_cli.mcap_parser.MAX_MCAP_TIMING_MESSAGES", 25)
    path = tmp_path / "partial.mcap"
    path.write_bytes(
        _mcap(
            {1: "/velocity"}, [_message(1, i + 1, i * 20) for i in range(40) if i not in (12, 13)]
        )
    )
    code, report = _run(path, capsys)
    stream = _streams(report)[0, 1]
    assert code == 0 and report["verdict"] == "WARN"
    assert stream["messages_seen"] == 38
    assert stream["headers_analyzed"] == 25 and not stream["capture_complete"]
    assert stream["estimated_missing_sequence_values"] is None
    assert "MCAP_TIMING_CAPTURE_TRUNCATED" in {item["subtype"] for item in report["findings"]}


def test_legacy_json_receipt_payload_remains_compatible():
    frames = [{"timestamp": i * 0.1, "seq": i, "ego_speed_mps": 0.2} for i in range(15)]
    report = audit_runtime_telemetry(frames, file_name="legacy.jsonl")
    assert "mcap_timing" not in report
    assert report["schemaVersion"] == "wf-runtime-audit-v2"
    assert (
        report["runtime_audit_sha256"]
        == "97f6abc3f50ca8d0ba643aaf68d8780e087792b1fa658579d9987579e9176aae"
    )
