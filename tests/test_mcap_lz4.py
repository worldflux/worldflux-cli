"""LZ4 MCAP parity and bounded failure paths, including without the optional codec."""

import builtins
import json
import struct
import zlib

import pytest

from worldflux_cli.cli import run_cli
from worldflux_cli.mcap_parser import MCAP_MAGIC, _decompress_chunk, parse_container_bytes

# A standard LZ4 frame for _records(), including the LZ4 content checksum.
_COMPRESSED = bytes.fromhex(
    "04224d186c40a601000000000000d9b600000032032c000100f01901001700000067656f6d6574"
    "72795f6d7367732f6d73672f547769737407000000726f73326d73672e0020041c0600013500f0"
    "070100090000002f76656c6f63697479030000006364721d0020054a06000125000107007500ca67"
    "a7fc7a180800500100009a99010022c93f20000f02000f0753000055004080f0c46a5300040800"
    "0f53002c1002810030e1bf6d53000508000f53002b000f014080d1ba7053000408000fa6001c"
    "50000000000000000000dea578d5"
)


def _record(kind: int, body: bytes) -> bytes:
    return struct.pack("<BQ", kind, len(body)) + body


def _string(value: str) -> bytes:
    raw = value.encode()
    return struct.pack("<I", len(raw)) + raw


def _records() -> bytes:
    records = _record(
        3,
        struct.pack("<H", 1)
        + _string("geometry_msgs/msg/Twist")
        + _string("ros2msg")
        + struct.pack("<I", 0),
    )
    records += _record(
        4, struct.pack("<HH", 1, 1) + _string("/velocity") + _string("cdr") + struct.pack("<I", 0)
    )
    cdr = b"\x00\x01\x00\x00" + struct.pack("<6d", 0.2, 0, 0, 0, 0, 0)
    for index in range(4):
        stamp = 1_764_000_000_000_000_000 + 50_000_000 * index
        records += _record(5, struct.pack("<HIQQ", 1, index, stamp, stamp) + cdr)
    return records


def _encode(*chunks: bytes | None, declared_size: int | None = None) -> bytes:
    raw = _records()
    data = MCAP_MAGIC + _record(1, _string("ros2") + _string("worldflux lz4 regression"))
    for chunk in chunks:
        encoding = "" if chunk is None else "lz4"
        body = raw if chunk is None else chunk
        size = len(raw) if declared_size is None else declared_size
        data += _record(
            6,
            struct.pack("<QQQI", 0, 0, size, zlib.crc32(raw))
            + _string(encoding)
            + struct.pack("<Q", len(body))
            + body,
        )
    return (
        data + _record(15, struct.pack("<I", zlib.crc32(data))) + _record(2, bytes(20)) + MCAP_MAGIC
    )


def _contract(tmp_path):
    path = tmp_path / "contract.json"
    path.write_text(
        json.dumps(
            {
                "schemaVersion": "wf-mcap-input-contract-v1",
                "required": {
                    "/velocity": {
                        "schema": "geometry_msgs/msg/Twist",
                        "encoding": "cdr",
                        "clock": "log_time",
                        "min_messages": 4,
                        "min_rate_hz": 20,
                        "max_gap_ms": 50,
                    }
                },
                "optional": {},
            }
        ),
        encoding="utf-8",
    )
    return path


def _run(args, capsys):
    code = run_cli(args)
    captured = capsys.readouterr()
    assert not captured.err
    return code, json.loads(captured.out)


def test_lz4_audit_and_input_check_match_uncompressed(tmp_path, capsys):
    pytest.importorskip("lz4.frame")
    uncompressed = tmp_path / "plain" / "shift.mcap"
    compressed = tmp_path / "lz4" / "shift.mcap"
    for path, record in ((uncompressed, None), (compressed, _COMPRESSED)):
        path.parent.mkdir()
        path.write_bytes(_encode(record))
    plain = parse_container_bytes(uncompressed.read_bytes(), capture_mcap_timing=True)
    lz4 = parse_container_bytes(compressed.read_bytes(), capture_mcap_timing=True)
    assert plain == lz4
    audits = [
        _run(["audit", str(path), "--format", "json"], capsys)
        for path in (uncompressed, compressed)
    ]
    assert all(code == 0 for code, _ in audits)
    for key in ("frame_count", "passed", "axioms", "not_evaluated_count", "evaluated_topics"):
        assert audits[0][1][key] == audits[1][1][key]
    contract = _contract(tmp_path)
    checks = [
        _run(["check-input", str(path), "--contract", str(contract), "--json"], capsys)
        for path in (uncompressed, compressed)
    ]
    assert checks[0] == checks[1]
    assert checks[0][0] == 0 and checks[0][1]["status"] == "PASS"


def test_check_input_reports_missing_optional_lz4_dependency(tmp_path, capsys, monkeypatch):
    actual_import = builtins.__import__

    def without_lz4(name, *args, **kwargs):
        if name == "lz4" or name.startswith("lz4."):
            raise ImportError("LZ4 is unavailable in this environment")
        return actual_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_lz4)
    path = tmp_path / "shift.mcap"
    path.write_bytes(_encode(_COMPRESSED))
    code, report = _run(
        ["check-input", str(path), "--contract", str(_contract(tmp_path)), "--json"], capsys
    )
    assert code == 2 and report["status"] == "INDETERMINATE"
    assert report["errors"][0]["code"] == "MCAP_UNREADABLE"
    assert "requires 'lz4'" in report["errors"][0]["detail"]


@pytest.mark.parametrize(
    "chunk, diagnosis",
    [
        (_COMPRESSED[:-1], "EOF"),
        (_COMPRESSED + b"unexpected", "trailing unconsumed"),
        (b"not an LZ4 frame", "decompression failed"),
    ],
)
def test_check_input_reports_corrupt_lz4_as_indeterminate(tmp_path, capsys, chunk, diagnosis):
    pytest.importorskip("lz4.frame")
    path = tmp_path / "shift.mcap"
    path.write_bytes(_encode(chunk))
    code, report = _run(
        ["check-input", str(path), "--contract", str(_contract(tmp_path)), "--json"], capsys
    )
    assert code == 2 and report["status"] == "INDETERMINATE"
    assert report["errors"][0]["code"] == "MCAP_UNREADABLE"
    assert diagnosis in report["errors"][0]["detail"]


def test_lz4_bounded_expansion_across_multiple_decoder_calls():
    lz4 = pytest.importorskip("lz4.frame")
    raw = b"\x00" * (4 * 1024 * 1024 + 1)
    compressed = lz4.compress(raw, store_size=False)
    assert len(compressed) < len(raw) // 100
    assert _decompress_chunk("lz4", compressed, max_bytes=len(raw)) == raw
    with pytest.raises(ValueError, match="uncompressed size quota"):
        _decompress_chunk("lz4", compressed, max_bytes=len(raw) - 1)


def test_mcap_keeps_chunk_and_total_limits_for_lz4(tmp_path, capsys, monkeypatch):
    pytest.importorskip("lz4.frame")
    path = tmp_path / "shift.mcap"
    contract = _contract(tmp_path)
    monkeypatch.setattr("worldflux_cli.mcap_parser.MAX_CHUNK_BYTES", 300)
    # An underdeclared size cannot bypass the bound on actual expansion.
    path.write_bytes(_encode(_COMPRESSED, declared_size=1))
    code, report = _run(["check-input", str(path), "--contract", str(contract), "--json"], capsys)
    assert code == 2 and report["status"] == "INDETERMINATE"
    assert "uncompressed size quota" in report["errors"][0]["detail"]

    monkeypatch.setattr("worldflux_cli.mcap_parser.MAX_CHUNK_BYTES", 600)
    monkeypatch.setattr("worldflux_cli.mcap_parser.MAX_TOTAL_UNCOMPRESSED_BYTES", 800)
    path.write_bytes(_encode(_COMPRESSED, _COMPRESSED))
    code, report = _run(["check-input", str(path), "--contract", str(contract), "--json"], capsys)
    assert code == 2 and report["status"] == "INDETERMINATE"
    assert "total quota" in report["errors"][0]["detail"]
