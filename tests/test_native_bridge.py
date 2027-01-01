"""Regression coverage for ABI v3 ownership, integer widths and byte buffers."""

from __future__ import annotations

import ctypes
import hashlib
import math
import os
from pathlib import Path
import struct
from unittest.mock import Mock
import zlib

import pytest

from worldflux_cli import _native as native
from worldflux_cli import protobuf_schema_decoder as proto


@pytest.fixture
def compiled() -> None:
    if not native.is_native_available():
        if os.environ.get("WORLDFLUX_REQUIRE_NATIVE") == "1":
            pytest.fail(str(native.native_status()))
        pytest.skip("compiled ABI v3 unavailable")


@pytest.fixture
def loader(monkeypatch, tmp_path):
    for attr in ("_LOAD_REASON", "_LOADED_PATH", "_LOADED_ABI_VERSION", "_LOADED_FEATURES"):
        monkeypatch.setattr(native, attr, getattr(native, attr))
    monkeypatch.delenv("WORLDFLUX_DISABLE_NATIVE", raising=False)
    monkeypatch.chdir(tmp_path)
    Path("first").touch()
    Path("second").touch()
    monkeypatch.setattr(native, "_candidate_lib_paths", lambda: [Path("first"), Path("second")])
    load = Mock()
    monkeypatch.setattr(ctypes, "CDLL", load)
    return load


def test_loader_rejects_abi_and_clears_stale_status(loader, monkeypatch):
    wrong = Mock()
    wrong.wf_abi_version.return_value = 42
    loader.side_effect = [OSError("not a library"), wrong]
    monkeypatch.setattr(native, "_LIB", native._load_native_lib())
    assert native.native_status() == {
        "available": False,
        "reason": "abi_mismatch:expected=3,got=42",
        "path": None,
        "abi_version": None,
        "expected_abi_version": 3,
        "features": 0,
    }
    assert all(Path(call.args[0]).is_absolute() for call in loader.call_args_list)
    wrong.wf_mcap_summary_json.assert_not_called()


def test_loader_recovers_from_missing_symbol_and_supports_legacy_v3(loader, monkeypatch):
    incomplete = Mock()
    incomplete.wf_abi_version.return_value = 3
    del incomplete.wf_free_buffer
    legacy = Mock()
    legacy.wf_abi_version.return_value = 3
    del legacy.wf_abi_features
    loader.side_effect = [incomplete, legacy]
    monkeypatch.setattr(native, "_LIB", native._load_native_lib())
    assert native._LIB is legacy
    assert native.native_status()["path"] == str(Path("second").absolute())
    assert not native.has_cdr_nf_flags()
    assert legacy.wf_free_buffer.restype is None
    assert legacy.wf_walk_mcap_chunk_ros2_json.argtypes[-3] is ctypes.c_int64
    assert legacy.wf_count_nonfinite_weights.restype is ctypes.c_int64


def test_loader_disabled_never_opens_candidates(loader, monkeypatch):
    monkeypatch.setenv("WORLDFLUX_DISABLE_NATIVE", "1")
    monkeypatch.setattr(native, "_LIB", native._load_native_lib())
    loader.assert_not_called()
    assert native.native_status()["reason"] == "disabled_by_env"
    assert native.mcap_summary_json(b"") is None
    assert native.decode_cdr_joint_state_json(b"") is None
    assert native.walk_mcap_chunk_ros2_json(b"", {}) is None
    assert native.audit_kinematics_f64(b"", 0, 0) is None
    with pytest.raises(native.NativeInvalidInputError):
        native.audit_kinematics_f64(b"", 0, 1 << 128)


class _JsonLibrary:
    """Simulate native results without giving a real allocator a forged pointer."""

    def __init__(self, payload=b"{}", rc=0, size=None):
        self.buffer = ctypes.create_string_buffer(payload)
        self.size = len(payload) if size is None else size
        self.rc = rc
        self.frees = []

    def wf_mcap_summary_json(self, raw, size, out, length):
        assert len(raw) == size
        ctypes.cast(out, ctypes.POINTER(ctypes.c_void_p))[0] = ctypes.addressof(self.buffer)
        ctypes.cast(length, ctypes.POINTER(ctypes.c_size_t))[0] = self.size
        if isinstance(self.rc, Exception):
            raise self.rc
        return self.rc

    def wf_free_buffer(self, ptr, size):
        self.frees.append((ptr.value, size))


@pytest.mark.parametrize(
    ("payload", "rc", "size", "error"),
    [
        (b"{}", 1, None, native.NativeInvalidInputError),
        (b"{}", 2, None, native.NativeInvalidInputError),
        (b"{}", 3, None, native.NativeInternalError),
        (b"{}", 97, None, native.NativeInternalError),
        (b"{}", OSError("injected failure"), None, OSError),
        (b"", 0, None, native.NativeInternalError),
        (b"{}", 0, 2**32 - 1, native.NativeInternalError),
        (b"\xff", 0, None, native.NativeInternalError),
        (b"broken", 0, None, native.NativeInternalError),
        (b'{"x":NaN}', 0, None, native.NativeInternalError),
        (b"[]", 0, None, native.NativeInternalError),
    ],
)
def test_ffi_buffer_freed_once_on_error(monkeypatch, payload, rc, size, error):
    lib = _JsonLibrary(payload, rc, size)
    monkeypatch.setattr(native, "_LIB", lib)
    if size is not None:
        monkeypatch.setattr(ctypes, "string_at", lambda *_: pytest.fail("invalid length was read"))
    with pytest.raises(error):
        native.mcap_summary_json(b"test")
    assert lib.frees == [(ctypes.addressof(lib.buffer), lib.size)]


def test_ffi_buffer_keeps_allocator_even_if_backend_changes(monkeypatch):
    lib = _JsonLibrary()
    monkeypatch.setattr(native, "_LIB", lib)

    def copy_fails(*_):
        monkeypatch.setattr(native, "_LIB", None)
        raise MemoryError

    monkeypatch.setattr(ctypes, "string_at", copy_fails)
    with pytest.raises(MemoryError):
        native.mcap_summary_json(b"test")
    assert lib.frees == [(ctypes.addressof(lib.buffer), 2)]


@pytest.mark.parametrize("length", [0, 1, 55, 56, 63, 64, 65, 119, 120, 127, 128])
def test_digest_bytes_and_strided_views(compiled, length):
    class MisleadingBytes(bytes):
        def __len__(self):
            return super().__len__() + 1

    payload = bytes(range(length))
    for data in [MisleadingBytes(payload), bytearray(payload), memoryview(payload)[::-1]]:
        expected = memoryview(data).tobytes()
        assert native.sha256_bytes(data) == hashlib.sha256(expected).digest()
        assert native.crc32_bytes(data) == zlib.crc32(expected)
    assert native.count_nonfinite_weights(2**32 + 1, struct.pack("<f", math.inf)) == 0


def test_crc32_multiblock_and_partial_tail_match_zlib(compiled):
    data = bytes(range(256)) * 4097
    for n in [1 << 20, (1 << 20) + 63]:
        view = memoryview(data)[3 : n + 3]
        assert native.crc32_bytes(view) == zlib.crc32(view)


def test_truncated_protobuf_varint_stays_within_native_fallback_record(compiled):
    schema = proto.ProtoSchema("Sensor", {"Sensor": {1: proto.ProtoField("count", 1, 4, False)}})

    def record(payload):
        return struct.pack("<BQHIQQ", 5, len(payload) + 22, 65535, 0, 0, 0) + payload

    for width in range(1, 11):
        bad = record(b"\x08" + b"\x80" * width)
        good = record(b"\x08\x01")
        chunk = bad + good
        records = native.walk_mcap_chunk_ros2_json(chunk, {65535: native.SCHEMA_UNKNOWN}, max_messages=-1)["records"]
        assert [row["at"] for row in records] == [0, len(bad)]
        for i, row in enumerate(records):
            assert row["fb"] is True
            start = row["at"] + 9
            payload = chunk[start + 22 : start + row["len"]]
            decoded = proto.decode_protobuf_with_schema(schema, payload, 0)
            assert (decoded is None) == (i == 0)


@pytest.mark.parametrize("endian", ["<", ">"])
def test_joint_state_round_trip_and_chunk_fallback(compiled, endian):
    prefix = b"\0\1\0\0" if endian == "<" else b"\0\0\0\0"
    body = struct.pack(endian + "iII4xII", -1, 25, 1, 0, 5)
    values = [-0.0, 5e-324, 1.7976931348623157e308, math.inf, math.nan]
    msg = prefix + body + struct.pack(endian + "5dII", *values, 0, 0)
    decoded = native.decode_cdr_joint_state_json(msg)
    assert decoded["p"][:4] == values[:4]
    assert math.copysign(1, decoded["p"][0]) == -1
    assert math.isnan(decoded["p"][4])
    assert decoded["nf"] is True
    assert decoded["ht"] == -1 + 25 / 1e9

    def record(payload):
        return struct.pack("<BQHIQQ", 5, len(payload) + 22, 65535, 1, 2**64 - 1, 2) + payload

    good = record(msg)
    bad = record(msg[:-1])
    channels = {65535: native.SCHEMA_JOINT_STATE}
    records = native.walk_mcap_chunk_ros2_json(good + bad, channels, max_messages=-1)["records"]
    assert records[0]["log"] == 2**64 - 1
    assert records[0]["d"]["p"][-1] == {"__nf": "nan"}
    assert records[1] == {"fb": True, "op": 5, "at": len(good), "len": len(bad) - 9}
    assert native.walk_mcap_chunk_ros2_json(good, channels)["records"][0]["fb"] is True


@pytest.mark.parametrize(
    ("channels", "limit"),
    [
        ({-1: 1}, 0),
        ({65536: 1}, 0),
        ({(1 << 1024) + 65535: 1}, -1),
        ({0: -1}, 0),
        ({0: 256}, 0),
        ({}, 1 << 63),
        ({}, -(1 << 63) - 1),
        ({True: 1}, 0),
        ({}, 1.5),
    ],
)
def test_integer_wrap_is_rejected_before_ctypes(monkeypatch, channels, limit):
    monkeypatch.setattr(native, "_LIB", object())
    with pytest.raises(native.NativeInvalidInputError):
        native.walk_mcap_chunk_ros2_json(b"", channels, max_messages=limit)


def _kin_args():
    return dict(
        actions_bytes=struct.pack("<2d", 0.0, 2.0),
        n_frames=2,
        dim=1,
        states_bytes=b"",
        state_dim=0,
        has_state=b"\0\0",
        orig_idx_bytes=struct.pack("=2q", 0, 1),
        episodes_bytes=bytes(16),
        frame_idx_bytes=struct.pack("=2q", 0, 1),
        has_frame_idx=b"\1\1",
        timestamps_bytes=struct.pack("=2d", 0.0, 0.1),
        has_ts=b"\1\1",
        cont_idx=[0],
        action_unit_scale=1.0,
        lerobot_ts_scale=1.0,
    )


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("n_frames", True),
        ("dim", 1.0),
        ("state_dim", 1 << 80),
        ("states_bytes", b"x"),
        ("has_ts", b""),
        ("frame_idx_bytes", bytes(15)),
        ("action_unit_scale", math.nan),
        ("lerobot_ts_scale", 0),
        ("cont_idx", [0, 0]),
        ("cont_idx", [2**32]),
        ("cont_idx", [-1]),
        ("cont_idx", []),
    ],
)
def test_invalid_lerobot_buffers_rejected_before_ctypes(monkeypatch, key, value):
    monkeypatch.setattr(native, "_LIB", object())
    with pytest.raises(native.NativeInvalidInputError):
        native.lerobot_kinematics_json(**(_kin_args() | {key: value}))


def test_lerobot_typed_views_and_discontinuous_frame_indices(compiled):
    args = _kin_args()
    args["actions_bytes"] = memoryview(args["actions_bytes"]).cast("d")
    result = native.lerobot_kinematics_json(**args)
    assert result["max_step_l2"] == 2.0
    assert result["flagged_steps"][0]["idx"] == 1
    args["frame_idx_bytes"] = struct.pack("=2q", 2**63 - 1, -(2**63))
    assert native.lerobot_kinematics_json(**args)["transitions_compared"] == 0


def test_mcap_file_rejects_link_and_bad_paths(compiled, tmp_path):
    magic = b"\x89MCAP0\r\n"
    payload = magic + struct.pack("<BQ8xBQ4xBQ20x", 1, 8, 15, 4, 2, 20) + magic
    path = tmp_path / "データ.mcap"
    path.write_bytes(payload)
    assert native.mcap_summary_file(path) == native.mcap_summary_json(memoryview(payload))
    for invalid in ["\udcff", "", str(path) + "\0", tmp_path]:
        with pytest.raises(native.NativeInvalidInputError):
            native.mcap_summary_file(invalid)
    link = tmp_path / "link.mcap"
    try:
        link.symlink_to(path)
    except OSError:
        pytest.skip("symlink creation unavailable")
    with pytest.raises(native.NativeInvalidInputError):
        native.mcap_summary_file(link)
