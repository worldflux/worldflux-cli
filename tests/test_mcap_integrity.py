"""Complete-file MCAP integrity checks shared by readiness, scoring and MCP."""

import base64
import json
from pathlib import Path
import shutil
import struct
import subprocess
import zlib

import pytest

from worldflux_cli import mcap_parser
from worldflux_cli.cli import run_cli
from worldflux_cli.mcap_parser import MCAP_MAGIC, inspect_mcap_channels, parse_container_bytes
from worldflux_cli.mcp_server import handle_mcp_message
from worldflux_cli.samples import build_warehouse_mcap_bytes

ROOT = Path(__file__).resolve().parents[3]


def _record(opcode, payload):
    return struct.pack("<BQ", opcode, len(payload)) + payload


def _field(data):
    return struct.pack("<I", len(data)) + data


def _flip(raw, pos):
    result = bytearray(raw)
    result[pos] ^= 1
    return bytes(result)


def _records(raw):
    pos = 8
    while pos < len(raw) - 8:
        opcode, size = struct.unpack_from("<BQ", raw, pos)
        yield opcode, pos
        pos += 9 + size


def _vectors():
    # Optional CRCs, unrecognized extension bytes and private records are legal.
    header = _record(1, bytes(8) + b"extension")
    channel = _record(4, bytes(4) + _field(b"/state") + _field(b"json") + bytes(4))
    msg = _record(5, bytes(22) + b'{"ego_speed_mps":0.4,"nearest_human_dist_m":1.6}')
    end = _record(15, bytes(4))
    footer = _record(2, bytes(20))
    data = MCAP_MAGIC + header + channel + msg
    trailer = end + footer + MCAP_MAGIC
    attachment = bytes(16) + _field(b"notes") + _field(b"text/plain") + struct.pack("<Q", 2) + b"ok"
    blob = _record(9, attachment + struct.pack("<I", zlib.crc32(attachment)) + b"extension")
    yield "valid_unindexed", True, data + trailer
    yield "valid_extra_records", True, data + blob + _record(0x88, b"private") + trailer
    yield (
        "valid_empty_summary_crc",
        True,
        data + end + footer[:-4] + struct.pack("<I", zlib.crc32(footer[:-4])) + MCAP_MAGIC,
    )
    yield "valid_generator", True, build_warehouse_mcap_bytes()
    yield "invalid_attachment_crc", False, data + blob.replace(b"notes", b"Notes") + trailer
    yield "missing_data_end", False, data + footer + MCAP_MAGIC
    yield "missing_footer", False, data + end + MCAP_MAGIC
    yield "missing_header", False, MCAP_MAGIC + channel + msg + trailer
    yield "duplicate_header", False, data + header + trailer
    yield "duplicate_end", False, data + end + trailer
    yield "early_footer", False, data + end + footer + footer + MCAP_MAGIC
    yield "message_after_end", False, data + end + msg + footer + MCAP_MAGIC
    yield "reserved_opcode", False, data + _record(0, b"") + trailer
    yield "bad_data_end_length", False, data + _record(15, bytes(5)) + footer + MCAP_MAGIC
    yield "bad_footer_length", False, data + end + _record(2, bytes(21)) + MCAP_MAGIC
    yield "nonlegacy_chunk_index", False, data + _record(8, bytes(4)) + footer + MCAP_MAGIC
    yield "unknown_channel", False, MCAP_MAGIC + header + msg + trailer
    yield "unknown_schema", False, MCAP_MAGIC + header + _flip(channel, 11) + msg + trailer
    yield "incomplete_map", False, MCAP_MAGIC + header + _flip(channel, -4) + msg + trailer
    yield (
        "schema_after_channel",
        False,
        MCAP_MAGIC
        + header
        + _flip(channel, 11)
        + _record(3, bytes([1]) + bytes(13))
        + msg
        + trailer,
    )

    indexed = (ROOT / "examples" / "warehouse_shift_04.mcap").read_bytes()
    yield "valid_indexed", True, indexed
    starts = dict(_records(indexed))
    yield "bad_data_crc", False, _flip(indexed, starts[15] + 9)
    yield "bad_summary_crc", False, _flip(indexed, -12)
    # Disable outer CRCs so that index and reference mismatches are tested independently.
    raw = bytearray(indexed)
    raw[starts[15] + 9 : starts[15] + 13] = bytes(4)
    raw[-12:-8] = bytes(4)
    indexed = bytes(raw)
    yield "valid_indexed_no_outer_crc", True, indexed
    for name, op, pos in (
        ("bad_chunk_crc", 6, 24),
        ("bad_msg_index_time", 7, 6),
        ("bad_msg_index_offset", 7, 14),
        ("bad_msg_index_count", 7, 2),
        ("bad_chunk_index_offset", 8, 16),
        ("bad_chunk_index_size", 8, 24),
        ("bad_chunk_index_msg_offset", 8, 38),
        ("bad_summary_schema", 3, 6),
        ("bad_summary_channel", 4, 8),
        ("bad_statistics", 11, 0),
        ("bad_channel_statistics", 11, 48),
        ("bad_summary_pointer", 2, 0),
    ):
        yield name, False, _flip(indexed, starts[op] + 9 + pos)


@pytest.mark.parametrize(
    "case,valid,raw", [pytest.param(name, valid, raw, id=name) for name, valid, raw in _vectors()]
)
def test_readiness_and_scoring_agree(case, valid, raw):
    if valid:
        assert inspect_mcap_channels(raw)
        assert parse_container_bytes(raw).clean_frames
    else:
        for read in (inspect_mcap_channels, parse_container_bytes):
            with pytest.raises(ValueError, match="MCAP"):
                read(raw)


def test_browser_rejects_same_integrity_failures():
    if not shutil.which("node"):
        pytest.skip("Browser parity requires Node")
    script = """
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { auditFileBuffer, inspectMcapChannels } from './landing-page/app/audit/mcap-browser-parser.ts';
for (const [name, valid, payload] of JSON.parse(readFileSync(0, 'utf8'))) {
  const bytes = Uint8Array.from(Buffer.from(payload, 'base64'));
  for (const check of [() => inspectMcapChannels(bytes), () => auditFileBuffer('run.mcap', bytes.buffer)]) {
    if (valid) await assert.doesNotReject(check, name);
    else await assert.rejects(check, /MCAP/, name);
  }
}
"""
    vectors = [[key, valid, base64.b64encode(raw).decode()] for key, valid, raw in _vectors()]
    subprocess.run(
        ["node", "--experimental-strip-types", "--input-type=module", "-e", script],
        cwd=ROOT,
        input=json.dumps(vectors),
        text=True,
        check=True,
    )


def test_invalid_data_cannot_issue_receipts_or_successful_tool_results(tmp_path, capsys):
    path = tmp_path / "run.mcap"
    raw = build_warehouse_mcap_bytes()
    path.write_bytes(_flip(raw, -41))  # Only the data section CRC differs.
    for command in (["audit", str(path)], ["gate", str(path)], ["diff", str(path), str(path)]):
        assert run_cli(command) == 2
        captured = capsys.readouterr()
        assert not captured.out
        assert "data CRC32 mismatch at byte" in captured.err
        assert "re-export" in captured.err and "Traceback" not in captured.err
    reply = handle_mcp_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "worldflux_audit", "arguments": {"path": str(path)}},
        }
    )
    assert reply["result"]["isError"]
    assert "CRC32" in reply["result"]["content"][0]["text"]


def test_readiness_releases_frames_even_for_chunked_input(monkeypatch):
    observed_lengths = []
    ingest = mcap_parser._ingest_ros2_message

    def monitor(**kwargs):
        observed_lengths.append(len(kwargs["frames"]))
        return ingest(**kwargs)

    monkeypatch.setattr(mcap_parser, "_ingest_ros2_message", monitor)
    channels = inspect_mcap_channels(build_warehouse_mcap_bytes())
    assert channels[1].decoded_messages == channels[1].total_messages == 5
    assert observed_lengths == [0] * 5


def test_mcap_multi_schema_same_topic_keeps_channels_separate():
    """Verify two channels sharing a topic name with different schemas stay distinct."""
    header = _record(1, bytes(8))
    schema_a = _record(3, struct.pack("<H", 1) + _field(b"custom/A") + _field(b"jsonschema") + _field(b"{}"))
    schema_b = _record(3, struct.pack("<H", 2) + _field(b"custom/B") + _field(b"jsonschema") + _field(b"{}"))
    chan_a = _record(4, struct.pack("<HH", 1, 1) + _field(b"/mixed") + _field(b"json") + bytes(4))
    chan_b = _record(4, struct.pack("<HH", 2, 2) + _field(b"/mixed") + _field(b"json") + bytes(4))
    msg_a = _record(5, struct.pack("<HIQQ", 1, 0, 1000, 1000) + b'{"ego_speed_mps":0.5,"nearest_human_dist_m":1.5}')
    msg_b = _record(5, struct.pack("<HIQQ", 2, 0, 2000, 2000) + b'{"ego_speed_mps":0.8,"nearest_human_dist_m":1.2}')
    raw = MCAP_MAGIC + header + schema_a + schema_b + chan_a + chan_b + msg_a + msg_b + _record(15, bytes(4)) + _record(2, bytes(20)) + MCAP_MAGIC
    channels = inspect_mcap_channels(raw)
    assert sorted(channels.keys()) == [1, 2]
    assert channels[1].topic == "/mixed" and channels[1].schema == "custom/A"
    assert channels[2].topic == "/mixed" and channels[2].schema == "custom/B"
    assert channels[1].decoded_messages == 1 and channels[2].decoded_messages == 1


def test_mcap_quota_error_gives_actionable_slice_guidance(monkeypatch):
    """Oversized MCAP chunks fail closed with mcap filter / --ignore-non-kinematic guidance."""
    monkeypatch.setattr(mcap_parser, "MAX_TOTAL_UNCOMPRESSED_BYTES", 4)
    chunk_body = _record(4, struct.pack("<HH", 1, 0) + _field(b"/s") + _field(b"json") + bytes(4))
    chunk = _record(6, struct.pack("<QQQI", 0, 0, len(chunk_body), 0) + _field(b"") + struct.pack("<Q", len(chunk_body)) + chunk_body)
    raw = MCAP_MAGIC + _record(1, bytes(8)) + chunk + _record(15, bytes(4)) + _record(2, bytes(20)) + MCAP_MAGIC
    with pytest.raises(ValueError, match="mcap filter") as excinfo:
        parse_container_bytes(raw)
    assert "--ignore-non-kinematic" in str(excinfo.value)
