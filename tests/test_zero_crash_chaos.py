"""100+ case Zero-Crash Chaos & Fuzz Harness across all major worldflux-cli commands.

Verifies that ANY malformed, truncated, binary-garbage, fake-extension, deeply-nested,
invalid-UTF-8, NaN/Inf, missing, or conflicting input NEVER leaks a raw Python traceback.
"""

from __future__ import annotations

import json
import math
import random
import struct
from pathlib import Path

import pytest

from worldflux_cli.cli import run_cli
from worldflux_cli.onnx_inspector import _count_nonfinite_weight_bytes


def test_onnx_nonfinite_bitmask_exact_parity() -> None:
    """Bitmask scanner must match IEEE-754 math.isfinite across NaN, +Inf, -Inf, subnormals, -0.0."""
    vals_f32 = [0.0, -0.0, 1.0, -3.5, 1e-42, -1e-42, float("inf"), float("-inf"), float("nan"), -float("nan")]
    blob_f32 = struct.pack(f"<{len(vals_f32)}f", *vals_f32)
    assert _count_nonfinite_weight_bytes(1, blob_f32) == 4
    # Short trailing byte ignored cleanly
    assert _count_nonfinite_weight_bytes(1, blob_f32 + b"\xff\xff\xff") == 4

    vals_f64 = [0.0, -0.0, 1e-320, 1e308, float("inf"), float("-inf"), float("nan")]
    blob_f64 = struct.pack(f"<{len(vals_f64)}d", *vals_f64)
    assert _count_nonfinite_weight_bytes(11, blob_f64) == 3

    # float16: 0.0 (0x0000), 1.0 (0x3C00), +inf (0x7C00), -inf (0xFC00), nan (0x7E00), subnormal (0x0001)
    blob_f16 = struct.pack("<6H", 0x0000, 0x3C00, 0x7C00, 0xFC00, 0x7E00, 0x0001)
    assert _count_nonfinite_weight_bytes(10, blob_f16) == 3

    # bfloat16: 0.0 (0x0000), +inf (0x7F80), -inf (0xFF80), qNaN (0x7FC0), finite max (0x7F7F)
    blob_bf16 = struct.pack("<5H", 0x0000, 0x7F80, 0xFF80, 0x7FC0, 0x7F7F)
    assert _count_nonfinite_weight_bytes(16, blob_bf16) == 3


def _make_chaos_payloads(base: Path) -> dict[str, Path]:
    rng = random.Random(42)
    files: dict[str, Path] = {}

    def put(name: str, data: bytes) -> None:
        p = base / name
        p.write_bytes(data)
        files[name] = p

    # Empty, 1-byte, invalid UTF-8, NUL storms
    for ext in ("mcap", "jsonl", "json", "csv", "parquet", "onnx", "xml", "yaml", "db3", "bag"):
        put(f"empty.{ext}", b"")
        put(f"onebyte.{ext}", b"\x00")
        put(f"badutf8.{ext}", b"\xff\xfe\x80\x81\x00\xc0\xaf")
        put(f"rand.{ext}", rng.randbytes(257))

    # Fake magic headers / truncated containers
    put("trunc_magic.mcap", b"\x89MCAP0\r\n")
    put("bad_len.mcap", b"\x89MCAP0\r\n\x01\xff\xff\xff\xff\xff\xff\xff\xff\x89MCAP0\r\n")
    put("trunc_parq.parquet", b"PAR1\x00\x00\x00\x00PAR1")
    put("fake_png.mcap", b"\x89PNG\r\n\x1a\n" + b"A" * 64)
    put("fake_zip.onnx", b"PK\x03\x04" + b"B" * 64)
    put("fake_pdf.xml", b"%PDF-1.7\n" + b"C" * 64)
    put("trunc_onnx.onnx", b"\x08\x07\x3a\xff\xff\xff\x7f")
    put("deep_json.jsonl", (b'{"a":' * 220 + b"1" + b"}" * 220 + b"\n"))
    put("deep_xml.xml", b"<mujoco>" + b"<body>" * 180 + b"</body>" * 180 + b"</mujoco>")
    put("nan_inf.jsonl", b'{"timestamp":NaN,"action":[Infinity,-Infinity,1e309]}\n')
    put("huge_int.json", b'{"frames":[{"timestamp":' + b"9" * 400 + b"}]}")
    put("bad_csv.csv", b"a,b,c\n1,2\n\"unterminated,row\n\xff\xfe,NaN,inf\n")
    put("bad_yaml.yaml", b"physics_dt: [unclosed\n  - : :\n")
    put("valid_tiny.mcap", b"\x89MCAP0\r\n\x01\x08\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x89MCAP0\r\n")
    put("valid_bad_ext.txt", b"hello world\n")
    return files


CHAOS_SPECS: list[tuple[str, str, list[str]]] = []
for _ext in ("mcap", "jsonl", "json", "csv", "parquet", "db3", "bag"):
    for _prefix in ("empty", "onebyte", "badutf8", "rand"):
        CHAOS_SPECS.append(("audit", f"{_prefix}.{_ext}", ["--format", "json"]))
for _fname in ("trunc_magic.mcap", "bad_len.mcap", "trunc_parq.parquet", "fake_png.mcap", "deep_json.jsonl", "nan_inf.jsonl", "huge_int.json", "bad_csv.csv", "valid_tiny.mcap"):
    CHAOS_SPECS.append(("audit", _fname, ["--format", "json"]))
    CHAOS_SPECS.append(("curate", _fname, ["--format", "json"]))
    CHAOS_SPECS.append(("chunk-audit", _fname, ["--format", "json"]))
    CHAOS_SPECS.append(("runtime-audit", _fname, ["--format", "json"]))
for _fname in ("empty.onnx", "onebyte.onnx", "badutf8.onnx", "rand.onnx", "fake_zip.onnx", "trunc_onnx.onnx"):
    CHAOS_SPECS.append(("check-onnx-budget", _fname, ["--hardware", "orin-nano", "--hz", "10", "--format", "json"]))
for _fname in ("empty.xml", "onebyte.xml", "badutf8.xml", "rand.xml", "fake_pdf.xml", "deep_xml.xml", "empty.yaml", "bad_yaml.yaml", "rand.yaml"):
    CHAOS_SPECS.append(("sim-check", _fname, ["--format", "json"]))
for _fname in ("empty.mcap", "onebyte.mcap", "badutf8.mcap", "rand.mcap", "trunc_magic.mcap", "bad_len.mcap", "fake_png.mcap"):
    CHAOS_SPECS.append(("sanitize", _fname, []))
for _fname in ("empty.mcap", "onebyte.mcap", "badutf8.mcap", "rand.mcap", "trunc_magic.mcap"):
    CHAOS_SPECS.append(("check-input", _fname, ["--format", "json"]))
for _fname in ("empty.mcap", "onebyte.mcap", "badutf8.mcap", "rand.mcap", "trunc_magic.mcap", "bad_len.mcap", "fake_png.mcap"):
    CHAOS_SPECS.append(("summary", _fname, ["--format", "json"]))


@pytest.mark.parametrize(("cmd", "fname", "extra"), CHAOS_SPECS)
def test_zero_crash_never_dumps_traceback(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    cmd: str,
    fname: str,
    extra: list[str],
) -> None:
    files = _make_chaos_payloads(tmp_path)
    target = files[fname]
    args = [cmd, str(target), *extra]
    if cmd == "sanitize":
        args.extend(["--out", str(tmp_path / f"out_{fname}.jsonl")])
    rc = run_cli(args)
    captured = capsys.readouterr()
    assert isinstance(rc, int) and 0 <= rc <= 130
    combined = captured.out + "\n" + captured.err
    assert "Traceback (most recent call last)" not in combined, f"Raw traceback leaked on {cmd} {fname}: {combined}"
    if "--format" in extra and "json" in extra and captured.out.strip():
        # Every JSON-mode output that emits stdout must be parseable JSON!
        parsed = json.loads(captured.out)
        assert isinstance(parsed, dict)
        # Semantic oracle: corrupt/empty/truncated/fake inputs must NEVER falsely claim PASS!
        assert parsed.get("passed") is not True, f"False passed=True on corrupt input {cmd} {fname}: {parsed}"
        assert parsed.get("status") != "PASS", f"False status=PASS on corrupt input {cmd} {fname}: {parsed}"
        assert parsed.get("verdict") != "PASS", f"False verdict=PASS on corrupt input {cmd} {fname}: {parsed}"


def test_zero_crash_missing_directory_and_broken_pipe(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Missing file
    rc_miss = run_cli(["audit", str(tmp_path / "does_not_exist.mcap"), "--format", "json"])
    cap = capsys.readouterr()
    assert rc_miss != 0 and "Traceback (most recent call last)" not in (cap.out + cap.err)

    # Directory passed as input
    rc_dir = run_cli(["audit", str(tmp_path), "--format", "json"])
    cap = capsys.readouterr()
    assert rc_dir != 0 and "Traceback (most recent call last)" not in (cap.out + cap.err)

    # Conflicting flags
    rc_conf = run_cli(["curate", str(tmp_path / "x.jsonl"), "--json", "--format", "text"])
    cap = capsys.readouterr()
    assert rc_conf == 2 and "Traceback (most recent call last)" not in (cap.out + cap.err)

    # Crash shield handles MemoryError, RecursionError (RuntimeError subclass), and
    # UnicodeDecodeError (ValueError subclass) as structured JSON under --format json!
    from unittest.mock import patch

    for exc_obj, expected_type in (
        (MemoryError("oom"), "MemoryError"),
        (RecursionError("depth"), "RecursionError"),
        (UnicodeDecodeError("utf-8", b"\xff", 0, 1, "bad"), "UnicodeDecodeError"),
    ):
        with patch("worldflux_cli.cli.build_parser", side_effect=exc_obj):
            rc_err = run_cli(["audit", "x.mcap", "--format", "json"])
            cap_err = capsys.readouterr()
            assert rc_err != 0
            body = json.loads(cap_err.out)
            assert body["ok"] is False and body["error_type"] == expected_type
            assert "Traceback" not in cap_err.err
    assert math.isfinite(1.0)
