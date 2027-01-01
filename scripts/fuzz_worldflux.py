#!/usr/bin/env python3
"""Continuous structured + mutational fuzzing & Rust/Python parity harness for worldflux-cli."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import struct
import sys
import tempfile
import time
from unittest.mock import patch
import zlib

# Allow running directly from repo root.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from worldflux_cli import _native, mcap_parser, onnx_inspector, protobuf_schema_decoder  # noqa: E402
from worldflux_cli.evaluator import _audit_lerobot_kinematics, audit_bytes  # noqa: E402
from worldflux_cli.mcap_summary import _python_mcap_summary_json  # noqa: E402

MCAP_MAGIC = b"\x89MCAP0\r\n"


def _pstr(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<I", len(raw)) + raw


def _mcap_rec(op: int, payload: bytes) -> bytes:
    return bytes([op]) + struct.pack("<Q", len(payload)) + payload


def _build_mcap_with_stats(msg_count: int = 1, crc_corrupt: bool = False) -> bytes:
    header = _mcap_rec(0x01, _pstr("ros2") + _pstr("fuzz-lib"))
    data_end = _mcap_rec(0x0F, struct.pack("<I", 0))
    ch = _mcap_rec(
        0x04, struct.pack("<HH", 1, 0) + _pstr("/fuzz") + _pstr("json") + struct.pack("<I", 0)
    )
    stats = _mcap_rec(
        0x0B,
        struct.pack("<QHIIIIQQI", msg_count, 0, 1, 0, 0, 0, 0, 1_000_000_000, 10)
        + struct.pack("<HQ", 1, msg_count),
    )
    sum_start = len(MCAP_MAGIC) + len(header) + len(data_end)
    summary = ch + stats
    footer_pre = _mcap_rec(0x02, struct.pack("<QQI", sum_start, 0, 0))
    crc = zlib.crc32(summary + footer_pre[:25]) & 0xFFFFFFFF
    if crc_corrupt:
        crc ^= 0x0000_0001
    footer = _mcap_rec(0x02, struct.pack("<QQI", sum_start, 0, crc))
    return MCAP_MAGIC + header + data_end + summary + footer + MCAP_MAGIC


def _build_jt_cdr(rng: random.Random, *, inject_nan: bool = False) -> bytes:
    n_j = rng.randint(1, 6)
    n_p = rng.randint(1, 4)
    body = bytearray()
    body += struct.pack("<iI", rng.randint(0, 1000), rng.randint(0, 999_999_999))
    body += struct.pack("<I", 1) + b"\x00"
    while len(body) % 4:
        body += b"\x00"
    body += struct.pack("<I", n_j)
    for j in range(n_j):
        nm = f"j{j}".encode() + b"\x00"
        body += struct.pack("<I", len(nm)) + nm
        while len(body) % 4:
            body += b"\x00"
    body += struct.pack("<I", n_p)
    dur_ns = 0
    for p_idx in range(n_p):
        for arr_kind in range(4):
            present = (arr_kind == 0) or rng.choice([True, False])
            if not present:
                body += struct.pack("<I", 0)
                continue
            body += struct.pack("<I", n_j)
            while len(body) % 8:
                body += b"\x00"
            for k in range(n_j):
                val = (
                    math.nan
                    if (inject_nan and p_idx == 0 and arr_kind == 0 and k == 0)
                    else rng.uniform(-3.0, 3.0)
                )
                body += struct.pack("<d", val)
        dur_ns += rng.randint(10_000_000, 100_000_000)
        body += struct.pack("<iI", dur_ns // 1_000_000_000, dur_ns % 1_000_000_000)
    return b"\x00\x01\x00\x00" + bytes(body)


def _mutate_bytes(rng: random.Random, seed: bytes) -> bytes:
    buf = bytearray(seed)
    for _ in range(rng.randint(1, 4)):
        if not buf:
            break
        op = rng.randint(0, 3)
        idx = rng.randrange(len(buf))
        if op == 0:
            buf[idx] ^= 1 << rng.randint(0, 7)
        elif op == 1:
            buf[idx] = rng.randint(0, 255)
        elif op == 2 and len(buf) > 1:
            del buf[idx:]
        else:
            buf.append(rng.randint(0, 255))
    return bytes(buf)


_JS = "sensor_msgs/msg/JointState"
_JT = "trajectory_msgs/msg/JointTrajectory"
_TWIST = "geometry_msgs/msg/Twist"
_STAMPED = "geometry_msgs/msg/TwistStamped"
_ODOM = "nav_msgs/msg/Odometry"
_IMU = "sensor_msgs/msg/Imu"
_SCHEMAS = (_JS, _TWIST, _STAMPED, _ODOM, _IMU)
_EXTREMES = (
    -0.0,
    math.ulp(0.0),
    -math.ulp(0.0),
    sys.float_info.min,
    sys.float_info.max,
    -sys.float_info.max,
    math.inf,
    -math.inf,
    math.nan,
)
_DTYPES = (1, 10, 11, 14, 15, 16, 17, 18, 19, 20, 24)
_FAILURES = ("crashes", "native_panics", "parity_mismatches", "false_passes")


def _build_cdr(rng: random.Random, schema: str, step: int) -> bytes:
    # Align fields relative to the body (after the four-byte encapsulation).
    endian = "<" if step % 2 == 0 else ">"
    body = bytearray()

    def put(fmt: str, *args: object) -> None:
        width = 8 if fmt.endswith("d") else 4
        body.extend(bytes(-len(body) % width))
        body.extend(struct.pack(endian + fmt, *args))

    def string(raw: bytes) -> None:
        put("I", len(raw) + 1)
        body.extend(raw + b"\0")

    def doubles(count: int) -> None:
        values = [rng.uniform(-2, 2) for _ in range(count)]
        if step % 4 >= 2:
            values[rng.randrange(count)] = rng.choice(_EXTREMES)
        put(f"{count}d", *values)

    if schema != _TWIST:
        put("iI", rng.randint(-1, 1000), rng.randrange(1_000_000_000))
        string(b"base")
    if schema == _JS:
        put("I", 2)
        string(b"j0")
        string(b"j\xff" if step % 5 == 4 else "軸".encode())
        for width in (2, 2 if step % 3 else 0, 2):
            put("I", width)
            if width:
                doubles(width)
    elif schema in (_TWIST, _STAMPED):
        doubles(6)
    elif schema == _ODOM:
        string(b"base_link")
        for count in (7, 36, 6, 36):  # pose, covariance, twist, covariance
            doubles(count)
    else:
        for count in (4, 9, 3, 9, 3, 9):  # Imu orientation, velocities, acceleration
            doubles(count)
    return bytes((0, int(endian == "<"), 0, 0)) + body


def _cdr_case(rng: random.Random, step: int, schema: str) -> tuple[bytes, bool | None]:
    variant = step % 8
    if schema == _JT:
        cdr = _build_jt_cdr(rng, inject_nan=variant == 2)
        if variant == 2:
            return cdr, False
    else:
        cdr = _build_cdr(rng, schema, step)
    if variant < 4:
        return cdr, True
    if variant == 4:
        # Preserve the record prefix while truncating inside the CDR body.
        return cdr[: rng.randrange(4, len(cdr))], None
    if variant == 5:
        if schema == _TWIST:
            return cdr[:-1], False
        # Oversized nested array, child frame, or header string length.
        pos = 24 if schema in (_JT, _JS, _ODOM) else 12
        return cdr[:pos] + b"\xff" * 4 + cdr[pos + 4 :], False
    if variant == 6:
        return b"\x00\xff" + cdr[2:], False
    return _mutate_bytes(rng, cdr), None


def _check_cdr(schema: str, data: bytes, valid: bool | None, native: bool) -> str | None:
    dropped = [0]
    try:
        audit = mcap_parser._decode_ros2_cdr(schema, data, -1, dropped_nf_out=dropped)
    except ValueError:
        audit = None
    if valid is False and audit is not None:
        return "false_passes"
    if valid is True and audit is None:
        return "crashes"
    if not native:
        return None

    kind = mcap_parser._CDR_SAFE_SCHEMA_KINDS.get(schema.lower(), _native.SCHEMA_UNKNOWN)
    chunk = _mcap_rec(5, struct.pack("<HIQQ", 1, 0, 0, 0) + data)
    result = _native.walk_mcap_chunk_ros2_json(chunk, {1: kind}, max_messages=-1)
    (record,) = result["records"]
    decoded = record.get("d")
    if decoded is None and record != {"fb": True, "op": 5, "at": 0, "len": len(chunk) - 9}:
        return "parity_mismatches"
    if schema == _IMU:  # Imu stays on the Python path in ABI v3.
        return None if kind == _native.SCHEMA_UNKNOWN and decoded is None else "parity_mismatches"
    if schema in (_JT, _JS):
        direct = (
            _native.decode_cdr_joint_trajectory_json
            if schema == _JT
            else _native.decode_cdr_joint_state_json
        )
        try:
            standalone = direct(data)
        except _native.NativeInvalidInputError:
            standalone = None
        if json.dumps(standalone, sort_keys=True) != json.dumps(
            _native._restore_nf(decoded), sort_keys=True
        ):
            return "parity_mismatches"
    if audit is None:
        return None if decoded is None else "false_passes"
    if decoded is None or dropped[0] != decoded.get("dnf", 0):
        return "parity_mismatches"
    if dropped[0] and decoded.get("nf") is not True:
        return "parity_mismatches"
    runtime = mcap_parser._decode_ros2_runtime_cdr(schema, data, -1)
    frames = mcap_parser._cdr_build_frames_from_native(decoded, topic="", log_time_ns=-1, seq=None)
    # Preserve signed zero and compare NaNs by category, not Python object identity.
    if json.dumps(frames, sort_keys=True) != json.dumps((audit, runtime), sort_keys=True):
        return "parity_mismatches"
    return None


def _summary_case(rng: random.Random, step: int) -> tuple[bytes, bool | None]:
    data = _build_mcap_with_stats(rng.choice((0, 1, (1 << 64) - 1)), crc_corrupt=step % 8 == 0)
    start = struct.unpack_from("<Q", data, len(data) - 28)[0]
    variant = step % 8
    if variant in (0, 1):
        return data, variant == 1
    if variant == 2:
        return data[: rng.randrange(1, 25)], False
    if variant == 3:
        # Keep the footer valid with no CRC to reach the truncated record parser.
        return data[: -37 - rng.randint(1, 54)] + _mcap_rec(
            2, struct.pack("<QQI", start, 0, 0)
        ) + MCAP_MAGIC, False
    if variant == 4:
        return data[: -rng.randint(1, 37)], False
    if variant in (5, 6):
        chunk = _mcap_rec(6, struct.pack("<QQQIIQ", 0, 0, 0, 0, 0, 0))
        if variant == 5:
            chunk = chunk[: rng.randrange(1, len(chunk))]
        footer = _mcap_rec(2, bytes(20))
        return data[: start - 13] + chunk + data[
            start - 13 : start
        ] + footer + MCAP_MAGIC, variant == 6
    # Sometimes keep the outer framing intact to get beyond the CRC guard.
    if rng.getrandbits(1):
        summary = _mutate_bytes(rng, data[start:-37])
        footer = _mcap_rec(2, struct.pack("<QQI", start, 0, 0))
        return data[:start] + summary + footer + MCAP_MAGIC, None
    return _mutate_bytes(rng, data), None


def _check_summary(data: bytes, valid: bool | None, native: bool) -> str | None:
    try:
        py = _python_mcap_summary_json(data)
    except ValueError:
        py = None
    if valid is False and py is not None:
        return "false_passes"
    if valid is True and py is None:
        return "crashes"
    if native:
        try:
            rust = _native.mcap_summary_json(data)
            if rust is None:
                return "parity_mismatches"
        except _native.NativeInvalidInputError:
            rust = None
        if py is None and rust is not None:
            return "false_passes"
        for summary in (py, rust):
            if summary is not None:
                del summary["engine"]
        if py != rust:
            return "parity_mismatches"
    return None


def _varint_case(step: int) -> tuple[bytes, int | None]:
    # Transitions between every encoding width, including uint64's tenth byte.
    cases = [0, 1]
    for shift in range(7, 64, 7):
        cases.extend(((1 << shift) - 1, 1 << shift))
    cases.append((1 << 64) - 1)
    malformed = (b"", b"\x80", b"\xff" * 9, b"\x80" * 9 + b"\x02", b"\xff" * 10 + b"\x00")
    index = step % (len(cases) + len(malformed))
    if index >= len(cases):
        return malformed[index - len(cases)], None
    value = cases[index]
    remaining = value
    encoded = bytearray()
    while remaining > 127:
        encoded.append((remaining & 127) | 128)
        remaining >>= 7
    return bytes(encoded) + bytes([remaining]), value


def _check_varint(data: bytes, expected: int | None) -> str | None:
    with memoryview(data) as view:
        try:
            onnx = onnx_inspector._read_varint(view, 0)
        except ValueError:
            onnx = None
        proto = protobuf_schema_decoder._read_varint(view, 0, len(view))
    wanted = None if expected is None else (expected, len(data))
    if onnx != wanted or proto != wanted:
        return "false_passes" if expected is None else "parity_mismatches"
    return None


def _check_weights(raw: bytes, native: bool) -> str | None:
    with patch.object(_native, "_LIB", None):
        expected = [onnx_inspector._count_nonfinite_weight_bytes(t, raw) for t in _DTYPES]
    if native and (
        _native.sha256_bytes(raw) != hashlib.sha256(raw).digest()
        or _native.crc32_bytes(raw) != zlib.crc32(raw)
        or [_native.count_nonfinite_weights(t, raw) for t in _DTYPES] != expected
    ):
        return "parity_mismatches"
    return None


def _frames(rng: random.Random, step: int) -> list[dict]:
    count = rng.randint(32, 64)
    dim = rng.choice([6, 7, 8, 14])
    frames = []
    for i in range(count):
        act = [rng.uniform(-0.4, 0.4) for _ in range(dim)]
        if i == count // 2:
            act[0] = rng.choice((3.0, math.ulp(0.0), math.inf, math.nan))
        frames.append(
            {
                "episode_index": int(i >= count // 2 and step % 3 == 0),
                "frame_index": i,
                "timestamp": (i - 1 if i == 7 and step % 2 else i) * 0.05,
                "action": act,
                "observation.state": [rng.uniform(-0.4, 0.4) for _ in range(dim)],
            }
        )
    return frames


def _save_case(directory: Path, name: str, data: bytes) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory, prefix=".wf_case_") as temp:
        staged = Path(temp) / "input"
        staged.write_bytes(data)
        os.replace(staged, directory / name)


def run_fuzz_campaign(
    *,
    seed: int,
    iters: int,
    corpus_dir: Path | None = None,
    start: int = 0,
) -> dict[str, int]:
    if iters < 0 or start < 0:
        raise ValueError("iters and start must be non-negative")
    stats = {"iters": iters, **dict.fromkeys(_FAILURES, 0)}
    native = _native.is_native_available()
    if os.environ.get("WORLDFLUX_REQUIRE_NATIVE", "").strip() == "1" and not native:
        raise RuntimeError(
            f"WORLDFLUX_REQUIRE_NATIVE=1 set, but native core is unavailable: {_native.native_status()}"
        )

    for i in range(start, start + iters):
        # Sampling is independent of preceding cases, failures and native availability.
        rng = random.Random(f"{seed}:{i}")
        step, bucket = divmod(i, 8)
        failure = None
        data = b""
        label = f"bucket{bucket}"
        detail = ""
        try:
            if bucket == 0:
                label = "mcap"
                data, valid = _summary_case(rng, step)
                failure = _check_summary(data, valid, native)
            elif bucket == 1:
                label = "weights"
                data = rng.randbytes(rng.randint(0, 256))
                if step % 2:
                    data = (
                        struct.pack("<9d", *_EXTREMES)
                        + struct.pack(
                            "<6I", 1, 0x80000001, 0x7F7FFFFF, 0x7F800000, 0xFF800000, 0x7F800001
                        )
                        + data
                    )
                failure = _check_weights(data, native)
            elif bucket in (2, 7):
                if bucket == 2:
                    schema = _JT
                else:
                    step, index = divmod(step, len(_SCHEMAS))
                    schema = _SCHEMAS[index]
                label = schema.rsplit("/", 1)[-1]
                data, valid = _cdr_case(rng, step, schema)
                failure = _check_cdr(schema, data, valid, native)
            elif bucket == 3:
                label = "kin"
                frames = _frames(rng, step)
                data = json.dumps(frames).encode()
                actual = _audit_lerobot_kinematics(frames)
                if native:
                    with patch.object(_native, "_LIB", None):
                        expected = _audit_lerobot_kinematics(frames)
                    if actual != expected:
                        failure = "parity_mismatches"
            elif bucket == 4:
                label = "jsonl"
                bad = step % 2 == 0
                clearance = 0.25 if bad else 1.5
                data = (
                    json.dumps(
                        {
                            "timestamp": 0.0,
                            "navigation": {
                                "ego_speed_mps": 2.1 if bad else 0.2,
                                "nearest_human_dist_m": clearance,
                            },
                            "sensor_state": {"min_clearance_m": clearance},
                        }
                    )
                    + "\n"
                ).encode()
                if audit_bytes("fuzz.jsonl", data).passed and bad:
                    failure = "false_passes"
            elif bucket == 5:
                label = "text"
                data = rng.choice(
                    [
                        b"",
                        b"{bad json",
                        b'{"action":[NaN,Infinity,-Infinity]}\n',
                        b"timestamp,speed_mps,clearance_m\n0.0,abc,0.5\n",
                        rng.randbytes(rng.randint(1, 128)),
                    ]
                )
                try:
                    rep = audit_bytes(
                        "fuzz.csv" if data.startswith(b"timestamp,") else "fuzz.jsonl", data
                    )
                    if b"NaN" in data and rep.passed:
                        failure = "false_passes"
                except _native.NativeInvalidInputError:
                    raise
                except ValueError:
                    pass
            else:
                label = "varint"
                data, expected_value = _varint_case(step)
                failure = _check_varint(data, expected_value)
        except _native.NativeInternalError as exc:
            failure = "native_panics"
            detail = str(exc)
        except Exception as exc:
            failure = "crashes"
            detail = f"{type(exc).__name__}: {exc}"

        if failure:
            stats[failure] += 1
            print(
                f"{failure} {label} --seed {seed} --start {i} --iters 1 {detail}", file=sys.stderr
            )
            if corpus_dir is not None:
                _save_case(corpus_dir, f"{failure}_{label}_{seed}_{i}.bin", data)

    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description="WorldFlux continuous fuzzing & parity harness")
    parser.add_argument("--seed", type=int, default=20261228)
    parser.add_argument("--iters", type=int, default=10_000)
    parser.add_argument("--start", type=int, default=0, help="First case index for direct replay")
    parser.add_argument("--corpus-dir", type=Path, default=None)
    args = parser.parse_args()

    if args.start < 0 or args.iters < 0:
        parser.error("--start and --iters must be non-negative")
    t0 = time.perf_counter()
    res = run_fuzz_campaign(
        seed=args.seed, iters=args.iters, corpus_dir=args.corpus_dir, start=args.start
    )
    elapsed = time.perf_counter() - t0
    print(
        f"PYTHON_FUZZ_DONE seed={args.seed} iters={res['iters']} elapsed_s={elapsed:.2f} "
        f"native={_native.is_native_available()} crashes={res['crashes']} "
        f"native_panics={res['native_panics']} parity_mismatches={res['parity_mismatches']} "
        f"false_passes={res['false_passes']}"
    )
    if any(res[k] > 0 for k in _FAILURES):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
