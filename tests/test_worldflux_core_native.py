"""Ground-truth, parity, and safety tests for Rust `worldflux_core` ABI v2 and Python fallback.

Covers Codex audit findings F01-F11 and Round 2 findings B01/B02/H01-H03/M01-M03/L01 directly.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import zlib

import pytest

from worldflux_cli import _native
from worldflux_cli.cli import (
    _emit_shielded_error,
    _python_mcap_summary_json,
    _python_mcap_summary_stream,
    run_cli,
)
from worldflux_cli.onnx_inspector import _count_nonfinite_weight_bytes

MAGIC = b"\x89MCAP0\r\n"

SUMMARY_PARITY_KEYS = (
    "profile",
    "library",
    "file_bytes",
    "has_footer",
    "has_summary",
    "has_statistics",
    "decompressed",
    "completeness",
    "message_count_source",
    "chunk_count_source",
    "schema_count",
    "statistics_schema_count",
    "channel_count",
    "statistics_channel_count",
    "chunk_count",
    "chunk_index_count",
    "statistics_chunk_count",
    "message_count",
    "start_time_ns",
    "end_time_ns",
    "duration_s",
    "schemas",
    "channels",
)


def _require_native() -> None:
    if not _native.is_native_available():
        if os.environ.get("WORLDFLUX_REQUIRE_NATIVE", "").strip() == "1":
            pytest.fail(f"WORLDFLUX_REQUIRE_NATIVE=1 but native lib unavailable: {_native.native_status()}")
        pytest.skip("libworldflux_core native library not built in this environment")


def _rec(op: int, payload: bytes) -> bytes:
    return bytes([op]) + struct.pack("<Q", len(payload)) + payload


def _pstr(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<I", len(b)) + b


def _header(profile: str = "ros2", library: str = "testlib") -> bytes:
    return _rec(0x01, _pstr(profile) + _pstr(library))


def _schema(sid: int, name: str, enc: str = "ros2msg", data: bytes = b"") -> bytes:
    return _rec(0x03, struct.pack("<H", sid) + _pstr(name) + _pstr(enc) + struct.pack("<I", len(data)) + data)


def _valid_chunk_rec(s_ns: int = 0, e_ns: int = 1_000_000_000) -> bytes:
    chunk_body = struct.pack("<QQQI", s_ns, e_ns, 0, 0) + _pstr("") + struct.pack("<Q", 0)
    assert len(chunk_body) >= 40
    return _rec(0x06, chunk_body)


def _channel(cid: int, sid: int, topic: str, enc: str = "cdr", metadata: bytes = b"") -> bytes:
    return _rec(0x04, struct.pack("<HH", cid, sid) + _pstr(topic) + _pstr(enc) + struct.pack("<I", len(metadata)) + metadata)


def _chunk_index(s_ns: int, e_ns: int, chunk_off: int, chunk_len: int = 0) -> bytes:
    """Spec-compliant >=64-byte MCAP v0 ChunkIndex record."""
    body = struct.pack("<QQQQIQ", s_ns, e_ns, chunk_off, chunk_len, 0, 0)
    body += _pstr("") + struct.pack("<QQ", 0, 0)
    assert len(body) >= 64
    return _rec(0x08, body)


def _stats(
    mc: int,
    sc: int,
    cc: int,
    chc: int,
    s_ns: int,
    e_ns: int,
    ch_counts: list[tuple[int, int]] | None = None,
) -> bytes:
    counts = ch_counts or []
    body = struct.pack("<QHIIIIQQ", mc, sc, cc, 0, 0, chc, s_ns, e_ns)
    body += struct.pack("<I", len(counts) * 10)
    for cid, cnt in counts:
        body += struct.pack("<HQ", cid, cnt)
    assert len(body) >= 46
    return _rec(0x0B, body)


def _footer(summary_start: int, summary_offset_start: int = 0, summary_crc: int = 0) -> bytes:
    return _rec(0x02, struct.pack("<QQI", summary_start, summary_offset_start, summary_crc))


def _build_mcap(data_section: bytes, summary_section: bytes = b"", *, with_crc: bool = False) -> bytes:
    hdr = _header()
    de = _rec(0x0F, struct.pack("<I", 0))
    prefix = MAGIC + hdr + data_section + de
    if summary_section:
        summary_start = len(prefix)
        footer_pre = _footer(summary_start, 0, 0)
        crc = (zlib.crc32(footer_pre[:25], zlib.crc32(summary_section)) & 0xFFFFFFFF) if with_crc else 0
        return prefix + summary_section + _footer(summary_start, 0, crc) + MAGIC
    return prefix + _footer(0, 0, 0) + MAGIC


def _assert_parity(data: bytes) -> dict:
    py_sum = _python_mcap_summary_json(data)
    if _native.is_native_available():
        rust_sum = _native.mcap_summary_json(data)
        assert rust_sum is not None
        assert rust_sum["engine"] == "worldflux-core-rust"
        assert py_sum["engine"] == "python-fallback"
        for k in SUMMARY_PARITY_KEYS:
            assert rust_sum[k] == py_sum[k], f"parity mismatch on {k}: rust={rust_sum[k]!r} py={py_sum[k]!r}"
        return rust_sum
    return py_sum


def test_f11_native_status_and_abi() -> None:
    st = _native.native_status()
    assert st["expected_abi_version"] == 3
    if os.environ.get("WORLDFLUX_REQUIRE_NATIVE", "").strip() == "1":
        assert st["available"] is True and st["abi_version"] == 3 and st["reason"] == "ok"
    elif os.environ.get("WORLDFLUX_DISABLE_NATIVE", "").strip() == "1":
        assert st["available"] is False and st["reason"] == "disabled_by_env"


def test_native_nonfinite_parity_all_dtypes(monkeypatch: pytest.MonkeyPatch) -> None:
    _require_native()
    cases = [
        (1, struct.pack("<8f", 0.0, -0.0, 1.0, -3.5, 1e-42, float("inf"), float("-inf"), float("nan"))),
        (11, struct.pack("<6d", 0.0, -0.0, 1e-320, float("inf"), float("-inf"), float("nan"))),
        (10, struct.pack("<6H", 0x0000, 0x3C00, 0x7C00, 0xFC00, 0x7E00, 0x0001)),
        (16, struct.pack("<5H", 0x0000, 0x7F80, 0xFF80, 0x7FC0, 0x7F7F)),
        (17, bytes([0x00, 0x7F, 0xFF, 0x10])),
        (18, bytes([0x00, 0x80, 0x7F])),
        (19, bytes([0x00, 0x7C, 0xFC, 0x01])),
        (24, bytes([0x00, 0xFF, 0xFE])),
    ]
    for dtype, blob in cases:
        rust_cnt = _native.count_nonfinite_weights(dtype, blob)
        assert rust_cnt is not None
        monkeypatch.setattr(_native, "_LIB", None)
        py_cnt = _count_nonfinite_weight_bytes(dtype, blob)
        monkeypatch.undo()
        assert rust_cnt == py_cnt, f"dtype={dtype}: rust={rust_cnt} != py={py_cnt}"


def test_f03_b01_malformed_mcap_rejected_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    hdr = _header()
    de = _rec(0x0F, struct.pack("<I", 0))
    bad_utf8_hdr = _rec(0x01, struct.pack("<I", 2) + b"\xff\xfe" + struct.pack("<I", 0))
    stats_42 = _rec(0x0B, struct.pack("<QHIIIIQQ", 0, 0, 0, 0, 0, 0, 0, 0))
    ci_16 = _rec(0x08, struct.pack("<QQ", 0, 1))
    bad_meta_idx = _build_mcap(_schema(1, "S"), _rec(0x0D, struct.pack("<QQ", 8 + len(hdr), len(_schema(1, "S"))) + _pstr("m")))
    s_rec = _schema(1, "S")
    sum_base = 8 + len(hdr) + len(de)
    bad_sum_off = MAGIC + hdr + de + s_rec + _rec(0x0E, struct.pack("<BQQ", 0x03, sum_base + 1, len(s_rec) - 1)) + _footer(sum_base, sum_base + len(s_rec), 0) + MAGIC
    # Round 3 B01 regressions:
    c_rec = _channel(1, 1, "/a")
    mixed_sum_off = MAGIC + hdr + de + s_rec + c_rec + _rec(0x0E, struct.pack("<BQQ", 0x03, sum_base, len(s_rec) + len(c_rec))) + _footer(sum_base, sum_base + len(s_rec) + len(c_rec), 0) + MAGIC
    bad_ch_meta_utf8 = _build_mcap(b"", _channel(1, 0, "/a", metadata=_pstr("k") + struct.pack("<I", 2) + b"\xff\xfe"))
    chunk_39b = _build_mcap(_rec(0x06, b"\x00" * 39), _chunk_index(0, 1, 8 + len(hdr), 48))
    zero_len_ci = _build_mcap(_valid_chunk_rec(), _chunk_index(0, 1, 8 + len(hdr), 0))
    meta_rec = _rec(0x0C, _pstr("m") + struct.pack("<I", 0))
    meta_1025_data = meta_rec + _schema(1, "S")
    meta_1025_sum = b"".join(_rec(0x0D, struct.pack("<QQ", 8 + len(hdr), len(meta_rec)) + _pstr(f"m{i}")) for i in range(1024))
    meta_1025_sum += _rec(0x0D, struct.pack("<QQ", 8 + len(hdr) + len(meta_rec), len(_schema(1, "S"))) + _pstr("bad1025"))
    meta_1025_bad = _build_mcap(meta_1025_data, meta_1025_sum, with_crc=True)
    summaryless_nonzero_crc = MAGIC + hdr + de + _footer(0, 0, 1) + MAGIC
    # Round 4 B01 regressions: spoofed references inside a private (0x80) record + Summary w/ 39B Chunk & no Index
    inner_chunk = _valid_chunk_rec(0, 0)
    spoof_chunk = _build_mcap(_rec(0x80, inner_chunk), _chunk_index(0, 0, 8 + len(hdr) + 9, len(inner_chunk)))
    inner_meta = _rec(0x0C, _pstr("m") + struct.pack("<I", 0))
    spoof_meta = _build_mcap(_rec(0x80, inner_meta), _rec(0x0D, struct.pack("<QQ", 8 + len(hdr) + 9, len(inner_meta)) + _pstr("m")))
    summary_with_39b_no_idx = _build_mcap(_rec(0x06, b"\x00" * 39), _schema(1, "S"))

    bad_payloads = {
        "empty.mcap": b"",
        "onebyte.mcap": b"\x00",
        "magic_only_16b.mcap": MAGIC + MAGIC,
        "u64max_header.mcap": MAGIC + b"\x01\xff\xff\xff\xff\xff\xff\xff\xff" + MAGIC,
        "missing_footer.mcap": MAGIC + hdr + de + MAGIC,
        "missing_data_end.mcap": MAGIC + hdr + _footer(0, 0, 0) + MAGIC,
        "bad_footer_len.mcap": MAGIC + hdr + de + _rec(0x02, b"\x00" * 16) + MAGIC,
        "bad_summary_start.mcap": MAGIC + hdr + de + _footer(99999, 0, 0) + MAGIC,
        "trunc_summary.mcap": MAGIC + hdr + de + _rec(0x03, b"\x01\x00") + _footer(8 + len(hdr) + len(de), 0, 0) + MAGIC,
        "bad_utf8_header.mcap": MAGIC + bad_utf8_hdr + de + _footer(0, 0, 0) + MAGIC,
        "zero_byte_chunk.mcap": _build_mcap(_rec(0x06, b"")),
        "stats_42b.mcap": _build_mcap(b"", stats_42),
        "chunk_index_16b.mcap": _build_mcap(b"", ci_16),
        "bad_metadata_index.mcap": bad_meta_idx,
        "bad_summary_offset_boundary.mcap": bad_sum_off,
        "mixed_summary_offset_group.mcap": mixed_sum_off,
        "bad_channel_metadata_utf8.mcap": bad_ch_meta_utf8,
        "summary_with_39b_chunk.mcap": chunk_39b,
        "zero_length_chunk_index.mcap": zero_len_ci,
        "metadata_index_1025_bad.mcap": meta_1025_bad,
        "summaryless_nonzero_crc.mcap": summaryless_nonzero_crc,
        "spoofed_chunk_in_private_rec.mcap": spoof_chunk,
        "spoofed_meta_in_private_rec.mcap": spoof_meta,
        "summary_with_39b_chunk_no_idx.mcap": summary_with_39b_no_idx,
    }
    for name, data in bad_payloads.items():
        with pytest.raises(ValueError):
            _python_mcap_summary_json(data)
        if _native.is_native_available():
            with pytest.raises(_native.NativeInvalidInputError):
                _native.mcap_summary_json(data)
        p = tmp_path / name
        p.write_bytes(data)
        rc = run_cli(["summary", str(p), "--format", "json"])
        cap = capsys.readouterr()
        assert rc != 0, f"Malformed MCAP {name} exited 0!"
        assert "Traceback (most recent call last)" not in (cap.out + cap.err)


def test_b02_output_json_amplification_bounded(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # 8 KiB schema name referenced by 2,200 channels -> >16 MiB JSON must fail closed.
    big_name = "A" * 8192
    s1 = _schema(1, big_name)
    channels = b"".join(_channel(cid, 1, f"/c{cid}") for cid in range(1, 2201))
    bomb = _build_mcap(b"", s1 + channels)
    with pytest.raises(ValueError, match="maximum allowed output size|maximum cumulative"):
        _python_mcap_summary_json(bomb)
    if _native.is_native_available():
        with pytest.raises(_native.NativeInvalidInputError):
            _native.mcap_summary_json(bomb)

    # Round 3 B02: Unicode '界' * 3000 x 1000 channels -> ensure_ascii=False keeps stdout <= 16 MiB with parity.
    uni_s = _schema(1, "界" * 3000)
    uni_ch = b"".join(_channel(cid, 1, f"/c{cid}") for cid in range(1, 1001))
    uni_ok = _build_mcap(b"", uni_s + uni_ch, with_crc=True)
    p_ok = tmp_path / "uni_ok.mcap"
    p_ok.write_bytes(uni_ok)
    assert run_cli(["summary", str(p_ok)]) == 0
    out_ok = capsys.readouterr().out
    assert len(out_ok.encode("utf-8")) <= 16 * 1024 * 1024

    # Round 4 B02: verify exact engine-independent cap & trailing newline enforcement
    from worldflux_cli.cli import _python_mcap_summary_file
    for n_chars in (5580, 5590):
        probe = _build_mcap(b"", _schema(1, "界" * n_chars) + uni_ch, with_crc=True)
        pp = tmp_path / f"probe_{n_chars}.mcap"
        pp.write_bytes(probe)
        py_ok = True
        try:
            _python_mcap_summary_file(pp)
        except ValueError:
            py_ok = False
        if _native.is_native_available():
            rs_ok = True
            try:
                _native.mcap_summary_file(pp)
            except _native.NativeInvalidInputError:
                rs_ok = False
            assert py_ok == rs_ok, f"B02 boundary mismatch at n_chars={n_chars}: py={py_ok} rs={rs_ok}"
        rc_p = run_cli(["summary", str(pp)])
        out_p = capsys.readouterr().out
        if rc_p == 0:
            assert len(out_p.encode("utf-8")) <= 16 * 1024 * 1024

    # Round 4 B02 closure: \b and \f escape identically in Rust & Python (2B each) and exact cap has zero over-rejection.
    for ctrl in ("\x08", "\x0c"):
        ctrl_blob = _build_mcap(b"", _schema(1, ctrl * 3000) + uni_ch, with_crc=True)
        res_ctrl = _assert_parity(ctrl_blob)
        assert res_ctrl["schema_count"] == 1
    big_a_chs = b"".join(_channel(cid, 1, f"/c{cid}") for cid in range(1, 1001))
    near_cap = _build_mcap(b"", _schema(1, "A" * 16500) + big_a_chs, with_crc=True)
    _assert_parity(near_cap)

    # Round 4 N01: 8,000 overlapping SummaryOffset records must complete in O(N) (<1.0s).
    import time as _time
    hdr = _header()
    de = _rec(0x0F, struct.pack("<I", 0))
    s_rec = _schema(1, "S")
    sum_base = 8 + len(hdr) + len(de)
    offsets = _rec(0x0E, struct.pack("<BQQ", 0x03, sum_base, len(s_rec))) * 8000
    sos = sum_base + len(s_rec)
    footer_pre = _footer(sum_base, sos, 0)
    crc = zlib.crc32(footer_pre[:25], zlib.crc32(s_rec + offsets)) & 0xFFFFFFFF
    n01_blob = MAGIC + hdr + de + s_rec + offsets + _footer(sum_base, sos, crc) + MAGIC
    t0 = _time.perf_counter()
    assert _python_mcap_summary_json(n01_blob)["schema_count"] == 1
    assert (_time.perf_counter() - t0) < 1.0
    if _native.is_native_available():
        t1 = _time.perf_counter()
        assert _native.mcap_summary_json(n01_blob)["schema_count"] == 1
        assert (_time.perf_counter() - t1) < 1.0

    # Unicode '界' * 6000 x 1000 channels -> >16 MiB compact UTF-8 JSON must fail closed on BOTH Rust & Python.
    uni_big = _build_mcap(b"", _schema(1, "界" * 6000) + uni_ch, with_crc=True)
    with pytest.raises(ValueError, match="maximum allowed output size|maximum cumulative"):
        _python_mcap_summary_json(uni_big)
    if _native.is_native_available():
        with pytest.raises(_native.NativeInvalidInputError):
            _native.mcap_summary_json(uni_big)


def test_f04_f05_f06_h01_h03_m03_mcap_ground_truth(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    chunk_rec = _valid_chunk_rec(0, 1_000_000_000)
    chunk_off = 8 + len(_header())
    s1 = _schema(1, "geometry_msgs/msg/Twist")
    c1 = _channel(1, 1, "/cmd_vel")
    st_zero = _stats(2, 1, 1, 1, 0, 1_000_000_000, [(1, 2)])
    ci_zero = _chunk_index(0, 1_000_000_000, chunk_off, len(chunk_rec))

    # F04 + H01: order-independent chunk_count with valid Summary CRC32
    m_stats_first = _build_mcap(chunk_rec, s1 + c1 + st_zero + ci_zero, with_crc=True)
    m_index_first = _build_mcap(chunk_rec, s1 + c1 + ci_zero + st_zero, with_crc=True)
    for blob in (m_stats_first, m_index_first):
        res = _assert_parity(blob)
        assert res["chunk_count"] == 1 and res["chunk_count_source"] == "statistics"
        assert res["message_count"] == 2 and res["message_count_source"] == "statistics"
        assert res["completeness"] == "complete" and res["decompressed"] is False
        assert res["start_time_ns"] == 0 and res["duration_s"] == pytest.approx(1.0)
        # H01: flip 1 bit inside Summary -> rejected by both Rust and Python
        tampered = bytearray(blob)
        tampered[8 + len(_header()) + len(chunk_rec) + len(_rec(0x0F, struct.pack("<I", 0))) + 10] ^= 1
        with pytest.raises(ValueError):
            _python_mcap_summary_json(bytes(tampered))
        if _native.is_native_available():
            with pytest.raises(_native.NativeInvalidInputError):
                _native.mcap_summary_json(bytes(tampered))

    # F05: ChunkIndex without Statistics -> message_count null / unavailable / partial
    m_no_stats = _build_mcap(chunk_rec, s1 + c1 + ci_zero)
    res_ns = _assert_parity(m_no_stats)
    assert res_ns["chunk_count"] == 1 and res_ns["chunk_count_source"] == "chunk_index"
    assert res_ns["message_count"] is None and res_ns["message_count_source"] == "unavailable"
    assert res_ns["completeness"] == "partial"

    # H03: Summary without Statistics and without ChunkIndex -> chunk_count null / unavailable
    m_no_stats_no_idx = _build_mcap(b"", s1 + c1)
    res_h03 = _assert_parity(m_no_stats_no_idx)
    assert res_h03["chunk_count"] is None and res_h03["chunk_count_source"] == "unavailable"

    # F05: Summary-less MCAP with valid >=40B Chunk -> message_count null / chunk_count 1
    m_chunk_no_sum = _build_mcap(_valid_chunk_rec(0, 0), b"")
    res_cn = _assert_parity(m_chunk_no_sum)
    assert res_cn["chunk_count"] == 1 and res_cn["chunk_count_source"] == "data_scan"
    assert res_cn["message_count"] is None and res_cn["completeness"] == "partial"

    # F06 + M03: Statistics with 0 messages -> null start/end/duration
    m_zero_msgs = _build_mcap(chunk_rec, _stats(0, 0, 1, 1, 0, 0, []) + ci_zero)
    res_zm = _assert_parity(m_zero_msgs)
    assert res_zm["message_count"] == 0 and res_zm["start_time_ns"] is None and res_zm["duration_s"] is None
    assert res_zm["channel_count"] == 0 and res_zm["statistics_channel_count"] == 1

    # CLI JSON & text modes with null fields
    p_ns = tmp_path / "no_stats_no_idx.mcap"
    p_ns.write_bytes(m_no_stats_no_idx)
    assert run_cli(["summary", str(p_ns)]) == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["chunk_count"] is None and parsed["message_count"] is None
    assert run_cli(["summary", str(p_ns), "--format", "text"]) == 0
    txt = capsys.readouterr().out
    assert "chunks=unknown" in txt and "messages=unknown" in txt


def test_f09_seek_based_summary_reads_bounded_bytes(tmp_path: Path) -> None:
    p = tmp_path / "large_20mb.mcap"
    chunk_off = 8 + len(_header())
    s1 = _schema(1, "sensor_msgs/msg/JointState")
    c1 = _channel(1, 1, "/joint_states")
    st = _stats(100, 1, 1, 1, 1_000_000_000, 2_000_000_000, [(1, 100)])
    ci = _chunk_index(1_000_000_000, 2_000_000_000, chunk_off, 20 * 1024 * 1024 + 9)
    hdr = _header()
    de = _rec(0x0F, struct.pack("<I", 0))
    chunk_len = 20 * 1024 * 1024
    with p.open("wb") as fh:
        fh.write(MAGIC)
        fh.write(hdr)
        fh.write(bytes([0x06]) + struct.pack("<Q", chunk_len))
        fh.seek(chunk_len - 1, 1)
        fh.write(b"\x00")
        fh.write(de)
        summary_start = fh.tell()
        fh.write(s1 + c1 + st + ci)
        fh.write(_footer(summary_start, 0, 0))
        fh.write(MAGIC)

    class _CountingFile:
        def __init__(self, inner):
            self._inner = inner
            self.bytes_read = 0

        def seek(self, off, whence=0):
            return self._inner.seek(off, whence)

        def read(self, n=-1):
            b = self._inner.read(n)
            self.bytes_read += len(b)
            return b

    with p.open("rb") as fh:
        cf = _CountingFile(fh)
        py_sum = _python_mcap_summary_stream(cf, p.stat().st_size)
    assert cf.bytes_read < 4096, f"Expected seek-first summary to read <4 KiB, read {cf.bytes_read}"
    assert py_sum["message_count"] == 100 and py_sum["chunk_count"] == 1
    if _native.is_native_available():
        rust_sum = _native.mcap_summary_file(p)
        assert rust_sum is not None
        for k in SUMMARY_PARITY_KEYS:
            assert rust_sum[k] == py_sum[k]


def test_f01_f02_f07_f08_m02_kinematics_safety_and_math() -> None:
    with pytest.raises(_native.NativeInvalidInputError):
        _native.audit_kinematics_f64(b"\x00" * 8, 2, 1, 1e-6)
    with pytest.raises(_native.NativeInvalidInputError):
        _native.audit_kinematics_f64(b"", -1, 1, 1e-6)
    with pytest.raises(_native.NativeInvalidInputError):
        _native.audit_kinematics_f64(b"", True, 1, 1e-6)  # type: ignore[arg-type]
    with pytest.raises(_native.NativeInvalidInputError):
        _native.audit_kinematics_f64(b"", 0, 0, -1.0)
    with pytest.raises(_native.NativeInvalidInputError):
        _native.audit_kinematics_f64(b"", 0, 0, float("nan"))

    _require_native()
    # M02: typed memoryview.cast("d") uses mv.nbytes, not len(mv)
    typed_mv = memoryview(struct.pack("<2d", 0.0, 5.0)).cast("d")
    assert len(typed_mv) == 2 and typed_mv.nbytes == 16
    mv_res = _native.audit_kinematics_f64(typed_mv, 2, 1, 1e-6)
    assert mv_res is not None and math.isclose(mv_res["max_step_l2"], 5.0, abs_tol=1e-12)

    # F07: large finite value scaled L2 + subtraction overflow
    huge = _native.audit_kinematics_f64(struct.pack("<2d", 0.0, 1e200), 2, 1, 1e-6)
    assert huge is not None and math.isclose(huge["max_step_l2"], 1e200, rel_tol=1e-12) and huge["overflow_pairs"] == 0
    ovf = _native.audit_kinematics_f64(struct.pack("<2d", -1e308, 1e308), 2, 1, 1e-6)
    assert ovf is not None and math.isinf(ovf["max_step_l2"]) and ovf["overflow_pairs"] == 1

    # F08: NaN run never counted as stale
    nans = _native.audit_kinematics_f64(struct.pack("<5d", *([float("nan")] * 5)), 5, 1, 1e-6)
    assert nans is not None and nans["nonfinite_count"] == 5 and nans["valid_pairs"] == 0 and nans["stale_runs"] == 0

    # Subprocess sanity against compiled release dylib
    code = "\n".join(
        [
            "from worldflux_cli import _native",
            "assert _native.native_status()['abi_version'] == 3",
            "try:",
            "    _native.mcap_summary_json(b'\\x89MCAP0\\r\\n' * 2)",
            "    raise SystemExit(9)",
            "except _native.NativeInvalidInputError:",
            "    pass",
            "try:",
            "    _native.audit_kinematics_f64(b'\\x00' * 8, 2, 1)",
            "    raise SystemExit(9)",
            "except _native.NativeInvalidInputError:",
            "    pass",
            "print('OK')",
        ]
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0 and proc.stdout.strip() == "OK", proc.stderr


def test_f10_h02_shielded_error_json_contract(capsys: pytest.CaptureFixture[str]) -> None:
    rc = _emit_shielded_error(ValueError(10**5000), argv=["--format", "json"], supports_force=False)
    cap = capsys.readouterr()
    assert rc == 2 and "Traceback" not in (cap.out + cap.err) and "unformattable message" in (cap.out + cap.err)

    # H02: NativeInternalError MUST emit structured JSON on stdout (both explicit --format json and default summary)
    for argv in (["summary", "x.mcap"], ["summary", "x.mcap", "--format=json"]):
        rc2 = _emit_shielded_error(_native.NativeInternalError("panic rc=3"), argv=argv, supports_force=False)
        cap2 = capsys.readouterr()
        assert rc2 == 2
        body = json.loads(cap2.out)
        assert body["ok"] is False and body["error_type"] == "NativeInternalError"
