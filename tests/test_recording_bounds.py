"""Regression controls for binary input limits, framing and timestamp preservation."""

from __future__ import annotations

import bz2
import json
import os
import sqlite3
import struct
import sys
import zlib

import pytest

from worldflux_cli import mcap_parser as parser, mcap_summary, sanitize_file
from worldflux_cli import protobuf_schema_decoder as proto, ros2_schema_cdr as cdr


def _field(data):
    return struct.pack("<I", len(data)) + data


def _record(op, payload):
    return struct.pack("<BQ", op, len(payload)) + payload


def _zlib_bag(compressed, declared):
    chunk = (
        struct.pack("<QQQI", 0, 0, declared, 0)
        + _field(b"zlib")
        + struct.pack("<Q", len(compressed))
        + compressed
    )
    return (
        parser.MCAP_MAGIC + _record(1, bytes(8)) + _record(6, chunk)
        + _record(15, bytes(4)) + _record(2, bytes(20)) + parser.MCAP_MAGIC
    )


@pytest.mark.parametrize("reader", [parser.inspect_mcap_channels, parser.parse_container_bytes])
def test_mcap_zlib_corruption_is_an_input_error(reader):
    with pytest.raises(ValueError, match="zlib chunk decompression failed"):
        reader(_zlib_bag(b"broken", 100))
    with pytest.raises(ValueError, match="EOF"):
        reader(_zlib_bag(zlib.compress(b"")[:-1], 0))
    with pytest.raises(ValueError, match="trailing"):
        reader(_zlib_bag(zlib.compress(b"") + b"extra", 0))
    with pytest.raises(ValueError, match="uncompressed_size"):
        reader(_zlib_bag(zlib.compress(bytes(1024 * 1024)), 1))


def test_zlib_exact_limit_and_empty_chunk():
    for data in (b"", bytes(10000)):
        assert parser._decompress_chunk("zlib", zlib.compress(data), len(data)) == data
    with pytest.raises(parser.DecodeLimitError):
        parser._decompress_chunk("zlib", zlib.compress(b"a"), 0)


def test_stdlib_zstd_concatenated_frames_differing_sizes_and_shared_budget():
    zstd = pytest.importorskip("compression.zstd")
    # Mix tiny frames and a frame spanning several input buffers.
    payload = os.urandom(150000)
    compressed = zstd.compress(b"a") * 200 + zstd.compress(payload) + zstd.compress(b"end")
    expected = b"a" * 200 + payload + b"end"
    assert parser._decompress_chunk("zstd", compressed, len(expected)) == expected
    with pytest.raises(parser.DecodeLimitError):
        parser._decompress_chunk("zstd", compressed, len(expected) - 1)
    with pytest.raises(ValueError, match="EOF"):
        parser._decompress_chunk("zstd", compressed[:-1])


@pytest.mark.parametrize("with_size", [True, False])
def test_zstandard_stream_needs_complete_frames_even_after_full_output(monkeypatch, with_size):
    codec = pytest.importorskip("zstandard")
    monkeypatch.setitem(sys.modules, "compression", None)
    compressor = codec.ZstdCompressor(write_checksum=True, write_content_size=with_size)
    raw = bytes(512 * 1024) + os.urandom(180000)
    frame = compressor.compress(raw)
    skip = struct.pack("<II", 0x184D2A5F, 3) + b"abc"
    stream = frame + skip + compressor.compress(b"end")
    assert parser._decompress_chunk("zstd", stream, len(raw) + 3) == raw + b"end"
    with pytest.raises(parser.DecodeLimitError):
        parser._decompress_chunk("zstd", stream, len(raw) + 2)
    for invalid in (frame[:-1], stream[:-3], frame + frame[:2], frame + skip[:-1], frame + skip[:6]):
        with pytest.raises(ValueError, match="zstd"):
            parser._decompress_chunk("zstd", invalid)


@pytest.mark.parametrize("data", [b"invalid", bz2.compress(b"")[:-1], bz2.compress(b"") + b"tail"])
def test_corrupt_ros1_bz2_cannot_silently_discard_bytes(data):
    hdr = _field(b"op=\x05") + _field(b"compression=bz2")
    with pytest.raises(ValueError, match="bz2 chunk"):
        parser.parse_container_bytes(parser.ROSBAG1_MAGIC + _field(hdr) + _field(data))


def _db3(path, *, topic=1, stamp=0, data=b'{"action":[1]}', duplicate=False):
    conn = sqlite3.connect(path)
    try:
        conn.execute("CREATE TABLE topics (id INTEGER, name TEXT, type TEXT, serialization_format TEXT)")
        conn.execute("CREATE TABLE messages (id INTEGER PRIMARY KEY, topic_id INTEGER, timestamp INTEGER, data BLOB)")
        for _ in range(1 + duplicate):
            conn.execute("INSERT INTO topics VALUES (1, '/signal', '', 'json')")
        conn.execute("INSERT INTO messages VALUES (1, ?, ?, ?)", (topic, stamp, data))
        conn.commit()
    finally:
        conn.close()
    return path.read_bytes()


@pytest.mark.parametrize(
    "changes,diagnostic",
    [
        ({"topic": 2}, "topic ID"),
        ({"topic": 1.5}, "topic ID"),
        ({"duplicate": True}, "duplicate"),
        ({"stamp": 1.5}, "timestamp"),
        ({"stamp": "unknown"}, "timestamp"),
        ({"data": 128}, "BLOB"),
        ({"data": "payload"}, "BLOB"),
        ({"data": None}, "BLOB"),
    ],
)
def test_db3_dynamic_storage_types_are_checked(tmp_path, changes, diagnostic):
    data = _db3(tmp_path / "test.db3", **changes)
    with pytest.raises(ValueError, match=diagnostic):
        parser.parse_container_bytes(data)


def test_db3_fallback_escapes_uri_and_cleans_up(tmp_path, monkeypatch):
    raw = _db3(tmp_path / "test.db3")
    work = tmp_path / "db # cache"
    work.mkdir()
    monkeypatch.setattr(parser.tempfile, "tempdir", str(work))
    original = sqlite3.connect

    class NoDeserialize(sqlite3.Connection):
        def deserialize(self, *_):
            raise sqlite3.NotSupportedError

    monkeypatch.setattr(sqlite3, "connect", lambda *a, **kw: original(*a, factory=NoDeserialize, **kw))
    assert parser.parse_container_bytes(raw).clean_frames == [{"action": [1]}]
    assert not list(work.iterdir())


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="POSIX FIFO")
def test_regular_file_readers_do_not_wait_for_fifo_writers(tmp_path, monkeypatch):
    pipe = tmp_path / "pipe"
    os.mkfifo(pipe)
    original = os.open

    def nonblocking(path, flags, *args, **kwargs):
        if os.path.basename(path) == pipe.name:
            assert flags & os.O_NONBLOCK
        return original(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", nonblocking)
    if original in os.supports_dir_fd:
        monkeypatch.setattr(os, "supports_dir_fd", os.supports_dir_fd | {nonblocking})
    with pytest.raises(ValueError, match="non-regular"):
        parser.read_bounded_input_bytes(pipe)
    with pytest.raises(ValueError, match="non-regular"):
        parser.read_bounded_file_nofollow(tmp_path, pipe.name, max_bytes=100, allowed_root=tmp_path)


@pytest.mark.parametrize("updated", [b"short", b"larger than before"])
@pytest.mark.parametrize("metadata", [True, False])
def test_file_size_changes_during_read_fail_closed(tmp_path, monkeypatch, updated, metadata):
    path = tmp_path / "data"
    path.write_bytes(b"original")
    original = os.fdopen

    def change_after_stat(fd, mode):
        path.write_bytes(updated)
        return original(fd, mode)

    monkeypatch.setattr(os, "fdopen", change_after_stat)
    with pytest.raises(ValueError, match="size changed"):
        if metadata:
            parser.read_bounded_file_nofollow(tmp_path, path.name, max_bytes=100)
        else:
            parser.read_bounded_input_bytes(path)


def test_summary_closes_raw_descriptor_on_fdopen_failure(tmp_path, monkeypatch):
    path = tmp_path / "input.mcap"
    path.write_bytes(b"")
    descriptors = []

    def broken(fd, mode):
        descriptors.append(fd)
        raise OSError("failed to wrap descriptor")

    monkeypatch.setattr(os, "fdopen", broken)
    with pytest.raises(OSError, match="failed to wrap"):
        mcap_summary._python_mcap_summary_file(path)
    with pytest.raises(OSError):
        os.fstat(descriptors[0])


def test_summary_refuses_file_replaced_between_lstat_and_open(tmp_path, monkeypatch):
    first = tmp_path / "first.mcap"
    other = tmp_path / "other.mcap"
    first.write_bytes(b"first")
    other.write_bytes(_zlib_bag(zlib.compress(b""), 0))
    original = os.open
    monkeypatch.setattr(os, "open", lambda path, flags: original(other, flags))
    with pytest.raises(ValueError, match="changed"):
        mcap_summary._python_mcap_summary_file(first)


@pytest.mark.parametrize(
    "field",
    [
        b"int32[9] position", b"string<=9 name",
        b"struct X { sequence<long,9> position; };",
        b"struct X { string<9> name; };",
        b"typedef long P[9]; struct X { P position; };",
        b"struct X { long position[9]; };",
    ],
)
def test_schema_bounds_fail_closed_without_unbounded_decimal_conversion(field):
    parse = cdr.parse_ros2idl_schema if b"struct" in field else cdr.parse_ros2msg_schema
    assert parse("X", field) is not None
    assert parse("X", field.replace(b"9", b"9" * 5000)) is None
    assert parse("X", field.replace(b"9", b"0" * 5000 + b"9")) is not None


def test_idl_typedef_collision_and_missing_msg_bound():
    prefix = b"".join(b"typedef long T%d;" % i for i in range(1000))
    struct_def = b"struct X { T999 position; };"
    assert cdr.parse_ros2idl_schema("X", prefix + struct_def)
    assert cdr.parse_ros2idl_schema("X", prefix + b"typedef short t999;" + struct_def) is None
    assert cdr.parse_ros2idl_schema("X", prefix + b"struct t999 {};" + struct_def) is None
    assert cdr.parse_ros2msg_schema("X", b"int32[<=] position") is None


@pytest.mark.parametrize("extra", [b"\x10\x01", b"\x1a\x01x", b"\x22\x00", b"\x2a\x01s"])
def test_protobuf_shared_repeated_budget_counts_unpacked_values_and_omitted_bytes(monkeypatch, extra):
    schema = proto.ProtoSchema("JointState", {
        "JointState": {
            1: proto.ProtoField("position", 1, 5, True),
            2: proto.ProtoField("other", 2, 5, True),
            3: proto.ProtoField("image", 3, 12, True),
            4: proto.ProtoField("child", 4, 11, True, "Child"),
            5: proto.ProtoField("names", 5, 9, True),
        },
        "Child": {},
    })
    monkeypatch.setattr(proto, "MAX_REPEATED", 2)
    packed = b"\x0a\x02\x01\x02"
    assert proto.decode_protobuf_with_schema(schema, packed, 0)[0]["action"] == [1.0, 2.0]
    assert proto.decode_protobuf_with_schema(schema, packed + extra, 0) is None
    assert proto.decode_protobuf_with_schema(schema, extra + packed, 0) is None


@pytest.mark.parametrize(
    "field,value",
    [
        ("timestamp_ns", -1), ("timestamp_ns", 2**64), ("timestamp_ns", 1.2),
        ("timestamp", -0.1), ("timestamp", 1e300), ("timestamp", 10**400),
    ],
)
def test_mcap_sanitize_rejects_unrepresentable_clocks_atomically(tmp_path, field, value):
    src, dest = tmp_path / "source.jsonl", tmp_path / "out.mcap"
    src.write_text(json.dumps({field: value, "action": [1]}))
    dest.write_bytes(b"prior")
    with pytest.raises(ValueError, match="timestamp"):
        sanitize_file(src, dest)
    assert dest.read_bytes() == b"prior"
    assert not list(tmp_path.glob(".worldflux-*"))


def test_mcap_sanitize_preserves_endpoints_and_only_synthesizes_missing_clocks(tmp_path):
    src, dest = tmp_path / "source.jsonl", tmp_path / "out.mcap"
    frames = [{"timestamp": 0}, {"action": [2]}, {"timestamp_ns": 2**64 - 1}]
    src.write_text("\n".join(map(json.dumps, frames)))
    sanitize_file(src, dest)
    assert parser.inspect_mcap_channels(dest.read_bytes())[1].log_time_ns.tolist() == [0, 1, 2**64 - 1]


def test_protobuf_field_number_limit_applies_to_descriptors_and_unknown_wire_fields():
    def descriptor(number):
        field = b"\x0a\x08position\x18" + number + b"\x20\x03\x28\x05"
        message = b"\x0a\x0aJointState\x12" + bytes([len(field)]) + field
        file = b"\x22" + bytes([len(message)]) + message
        return b"\x0a" + bytes([len(file)]) + file

    schema = proto.parse_protobuf_schema("JointState", descriptor(bytes.fromhex("ffffffff01")))
    assert schema is not None
    assert proto.parse_protobuf_schema("JointState", descriptor(bytes.fromhex("8080808002"))) is None
    valid = bytes.fromhex("f8ffffff0f 01")
    assert proto.decode_protobuf_with_schema(schema, valid, 0)[0]["action"] == [1.0]
    for bad in ("8080808010 01", "8280808010 00", "00 01"):
        assert proto.decode_protobuf_with_schema(schema, valid + bytes.fromhex(bad), 0) is None


def _joint_state(endian, field, n):
    data = bytearray(struct.pack(endian + "iII4x", 0, 0, 1))
    names = n if field == "name" else 1
    data.extend(struct.pack(endian + "I", names))
    for _ in range(names):
        size = n if field == "name_bytes" else 2
        data.extend(bytes(-len(data) % 4))
        data.extend(struct.pack(endian + "I", size) + b"x" * (size - 1) + b"\0")
    for key in ("position", "velocity", "effort"):
        length = n if field == key else 1
        data.extend(bytes(-len(data) % 4))
        data.extend(struct.pack(endian + "I", length))
        data.extend(bytes(-len(data) % 8 + length * 8))
    return (b"\0\1\0\0" if endian == "<" else bytes(4)) + data


@pytest.mark.parametrize("endian", ["<", ">"])
@pytest.mark.parametrize("field", ["name", "position", "velocity", "effort", "name_bytes"])
def test_joint_state_limits_in_audit_runtime_and_embedded_schema(endian, field):
    name = "sensor_msgs/msg/JointState"
    limit = 1024 if field == "name_bytes" else 2048
    good = _joint_state(endian, field, limit)
    bad = _joint_state(endian, field, limit + 1)
    for decode in (parser._decode_ros2_cdr, parser._decode_ros2_runtime_cdr):
        assert decode(name, good, 0) is not None
        with pytest.raises(ValueError, match="JointState"):
            decode(name, bad, 0)
    schema = (
        b"int32 sec\nuint32 nanosec\nstring frame_id\nstring[] name\n"
        b"float64[] position\nfloat64[] velocity\nfloat64[] effort\n"
    )
    data = _record(3, b"\1\0" + _field(name.encode()) + _field(b"ros2msg") + _field(schema))
    data += _record(4, b"\1\0\1\0" + _field(b"/arm") + _field(b"cdr") + bytes(4))
    data += b"".join(_record(5, struct.pack("<HIQQ", 1, i, i, i) + msg)
                     for i, msg in enumerate((good, bad)))
    bag = _zlib_bag(zlib.compress(data), len(data))
    timing = parser.inspect_mcap_channels(bag)[1]
    assert (timing.total_messages, timing.decoded_messages, timing.structurally_decoded_messages) == (2, 1, 0)
    assert len(parser.parse_container_bytes(bag).clean_frames) == 1


def _summary_bag(data=b"", summary=b"", pointer=0):
    prefix = parser.MCAP_MAGIC + _record(1, bytes(8)) + data + _record(15, bytes(4))
    footer = struct.pack("<QQI", len(prefix) if summary else 0, pointer, 0)
    return prefix + summary + _record(2, footer) + parser.MCAP_MAGIC


def test_summary_caps_header_walks_and_cumulative_metadata(monkeypatch):
    monkeypatch.setattr(mcap_summary, "_MAX_SUMMARY_RECORDS", 2)
    monkeypatch.setattr(mcap_summary, "_MAX_DATA_RECORDS", 2)
    record = _record(0x80, b"")
    for summary in (b"", record * 2):
        assert mcap_summary._python_mcap_summary_json(_summary_bag(record * 2, summary))
        with pytest.raises(ValueError, match="record limit"):
            mcap_summary._python_mcap_summary_json(_summary_bag(record * 3, summary))
    with pytest.raises(ValueError, match="record limit"):
        mcap_summary._python_mcap_summary_json(_summary_bag(summary=record * 3))
    monkeypatch.setattr(mcap_summary, "_MAX_SUMMARY_BYTES", 31)
    schema = _record(3, b"\1\0" + bytes(8) + _field(b"ab"))
    with pytest.raises(ValueError, match="scan size"):
        mcap_summary._python_mcap_summary_json(_summary_bag(schema * 2))


def test_summary_offsets_with_and_without_footer_pointer_and_overlapping_ranges():
    first = len(_summary_bag()) - 37
    groups = _record(0x80, b"") * 2 + _record(0x81, b"")

    def check(op, offset, size, pointer=0):
        entry = _record(14, struct.pack("<BQQ", op, first + offset, size))
        return mcap_summary._python_mcap_summary_json(
            _summary_bag(summary=groups + entry * 3, pointer=pointer)
        )

    assert check(0x80, 0, 18)
    assert check(0x80, 9, 9, first + 27)
    assert check(0x81, 27, 0)
    for args in ((0x80, 0, 27), (0x81, 0, 9), (0x80, 0, 10), (0x80, 1, 8),
                 (0x81, 18, 9, first + 5), (0x80, 0, 99)):
        with pytest.raises(ValueError, match="Summary|summary_offset"):
            check(*args)


def test_summary_validates_each_repeated_index_against_top_level_headers():
    metadata = _record(12, bytes(8))
    start = 8 + len(_record(1, bytes(8)))

    def index(offset, size):
        return _record(13, struct.pack("<QQI", offset, size, 0))

    one = index(start, len(metadata))
    two = index(start + len(metadata), len(metadata))
    assert mcap_summary._python_mcap_summary_json(_summary_bag(metadata * 2, two + one + two))
    for bad in (index(start + 1, len(metadata)), index(start, len(metadata) - 1)):
        with pytest.raises(ValueError, match="top-level Metadata"):
            mcap_summary._python_mcap_summary_json(_summary_bag(metadata * 2, one + bad + two))


def test_timing_only_counts_json_actions_without_saving_merge_indices():
    data = _record(4, b"\1\0\0\0" + _field(b"/action") + _field(b"json") + bytes(4))
    data += _record(5, b"\1\0" + bytes(20) + b'{"action":[1]}') * 100
    bag = _zlib_bag(zlib.compress(data), len(data))
    integrity = parser.McapIntegrity(bag)
    state = {"undecoded": 0, "total_inflated": 0}
    timing = {}
    parser._walk_mcap_records(
        integrity.raw[8:-8], integrity, {}, {}, [], set(), state,
        mcap_channels=timing, timing_only=True,
    )
    assert timing[1].decoded_messages == len(timing[1].log_time_ns) == 100
    assert not state.get("ros_action_indices")
