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
import time
import zlib

# Allow running directly from repo root.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from worldflux_cli import _native  # noqa: E402
from worldflux_cli.evaluator import _audit_lerobot_kinematics, audit_bytes  # noqa: E402
from worldflux_cli.onnx_inspector import _count_nonfinite_weight_bytes  # noqa: E402

MCAP_MAGIC = b"\x89MCAP0\r\n"


def _pstr(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<I", len(raw)) + raw


def _mcap_rec(op: int, payload: bytes) -> bytes:
    return bytes([op]) + struct.pack("<Q", len(payload)) + payload


def _build_mcap_with_stats(msg_count: int = 1, crc_corrupt: bool = False) -> bytes:
    header = _mcap_rec(0x01, _pstr("ros2") + _pstr("fuzz-lib"))
    data_end = _mcap_rec(0x0F, struct.pack("<I", 0))
    ch = _mcap_rec(0x04, struct.pack("<HH", 1, 0) + _pstr("/fuzz") + _pstr("json") + struct.pack("<I", 0))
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
                val = math.nan if (inject_nan and p_idx == 0 and arr_kind == 0 and k == 0) else rng.uniform(-3.0, 3.0)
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


def run_fuzz_campaign(*, seed: int, iters: int, corpus_dir: Path | None = None) -> dict[str, int]:
    rng = random.Random(seed)
    stats = {
        "iters": iters,
        "crashes": 0,
        "native_panics": 0,
        "parity_mismatches": 0,
        "false_passes": 0,
    }
    valid_mcap = _build_mcap_with_stats(3, crc_corrupt=False)
    corrupt_mcap = _build_mcap_with_stats(3, crc_corrupt=True)
    has_native = _native.is_native_available()
    # H03: Fail closed when caller requires native library verification.
    if os.environ.get("WORLDFLUX_REQUIRE_NATIVE", "").strip() == "1" and not has_native:
        raise RuntimeError(
            f"WORLDFLUX_REQUIRE_NATIVE=1 set, but native core is unavailable: {_native.native_status()}"
        )

    def _record_crash(kind: str, label: str, data: bytes | str) -> None:
        stats[kind] += 1
        if corpus_dir is not None:
            corpus_dir.mkdir(parents=True, exist_ok=True)
            p = corpus_dir / f"{kind}_{label}.bin"
            p.write_bytes(data if isinstance(data, bytes) else data.encode("utf-8", errors="replace"))

    for i in range(iters):
        bucket = i % 6
        step = i // 6
        try:
            if bucket == 0:
                # MCAP summary fuzz (byte mutations + CRC corruption rejection)
                sample = corrupt_mcap if (step % 3 == 0) else _mutate_bytes(rng, valid_mcap)
                if has_native:
                    try:
                        out = _native.mcap_summary_json(sample)
                        if (step % 3 == 0) and out is not None:
                            _record_crash("false_passes", f"bad_crc_{i}", sample)
                    except _native.NativeInternalError:
                        _record_crash("native_panics", f"mcap_{i}", sample)
                    except _native.NativeInvalidInputError:
                        pass
            elif bucket == 1:
                # SHA-256 / CRC-32 / non-finite weights parity
                raw = rng.randbytes(rng.randint(0, 256))
                if has_native:
                    if _native.sha256_bytes(raw) != hashlib.sha256(raw).digest():
                        _record_crash("parity_mismatches", f"sha256_{i}", raw)
                    if _native.crc32_bytes(raw) != (zlib.crc32(raw) & 0xFFFFFFFF):
                        _record_crash("parity_mismatches", f"crc32_{i}", raw)
                    for dtype in (1, 10, 11, 16):
                        n_nat = _native.count_nonfinite_weights(dtype, raw)
                        saved_lib = _native._LIB
                        try:
                            _native._LIB = None
                            n_py = _count_nonfinite_weight_bytes(dtype, raw)
                        finally:
                            _native._LIB = saved_lib
                        if n_nat != n_py:
                            _record_crash("parity_mismatches", f"nf_{dtype}_{i}", raw)
            elif bucket == 2:
                # JointTrajectory CDR strictness (must reject NaN, accept valid)
                inject_nan = (step % 2 == 0)
                cdr = _build_jt_cdr(rng, inject_nan=inject_nan)
                if has_native:
                    if inject_nan:
                        try:
                            _native.decode_cdr_joint_trajectory_json(cdr)
                            _record_crash("false_passes", f"jt_nan_{i}", cdr)
                        except _native.NativeInvalidInputError:
                            pass
                    else:
                        dec = _native.decode_cdr_joint_trajectory_json(cdr)
                        if not isinstance(dec, dict) or dec.get("k") != "jt":
                            _record_crash("crashes", f"jt_valid_{i}", cdr)
                    mut_cdr = _mutate_bytes(rng, cdr)
                    try:
                        _native.decode_cdr_joint_trajectory_json(mut_cdr)
                    except _native.NativeInternalError:
                        _record_crash("native_panics", f"jt_mut_{i}", mut_cdr)
                    except _native.NativeInvalidInputError:
                        pass
            elif bucket == 3:
                # LeRobot kinematics Rust vs Python exact parity
                n_fr = rng.randint(32, 64)
                dim = rng.choice([6, 7, 8, 14])
                frames = []
                for f in range(n_fr):
                    spike = 3.0 if (f == n_fr // 2 and step % 2 == 0) else 0.0
                    act = [rng.uniform(-0.4, 0.4) + (spike if d == 0 else 0.0) for d in range(dim)]
                    st = [rng.uniform(-0.4, 0.4) for _ in range(dim)]
                    frames.append(
                        {
                            "episode_index": 0 if f < n_fr // 2 else (0 if rng.random() > 0.2 else 1),
                            "frame_index": f,
                            "timestamp": f * 0.05,
                            "action": act,
                            "observation.state": st,
                        }
                    )
                res_nat = _audit_lerobot_kinematics(frames)
                # Force Python comparison by temporarily clearing _LIB
                saved_lib = _native._LIB
                try:
                    _native._LIB = None
                    res_py = _audit_lerobot_kinematics(frames)
                finally:
                    _native._LIB = saved_lib
                if res_nat != res_py:
                    _record_crash("parity_mismatches", f"kin_{i}", json.dumps(frames))
            elif bucket == 4:
                # JSONL safety fault injection (must NEVER false-PASS on violation)
                is_bad = (step % 2 == 0)
                speed = 2.1 if is_bad else 0.2
                clr = 0.25 if is_bad else 1.5
                payload = (
                    json.dumps(
                        {
                            "timestamp": 0.0,
                            "navigation": {"ego_speed_mps": speed, "nearest_human_dist_m": clr},
                            "sensor_state": {"min_clearance_m": clr},
                        }
                    )
                    + "\n"
                ).encode()
                rep = audit_bytes("fuzz.jsonl", payload)
                if is_bad and rep.passed:
                    _record_crash("false_passes", f"jsonl_bad_{i}", payload)
            else:
                # Random JSONL / CSV fuzzing (zero unhandled crashes)
                raw_txt = rng.choice(
                    [
                        b"",
                        b"{bad json",
                        b'{"action":[NaN,Infinity,-Infinity]}\n',
                        b"timestamp,speed_mps,clearance_m\n0.0,abc,0.5\n",
                        rng.randbytes(rng.randint(1, 128)),
                    ]
                )
                try:
                    rep = audit_bytes("fuzz_rand.jsonl", raw_txt)
                    if b"NaN" in raw_txt and rep.passed:
                        _record_crash("false_passes", f"nan_jsonl_{i}", raw_txt)
                except ValueError:
                    pass
        except _native.NativeInternalError as exc:
            _record_crash("native_panics", f"exc_{i}", str(exc))
        except Exception as exc:
            _record_crash("crashes", f"exc_{i}", f"{type(exc).__name__}: {exc}")

    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description="WorldFlux continuous fuzzing & parity harness")
    parser.add_argument("--seed", type=int, default=20261228)
    parser.add_argument("--iters", type=int, default=10_000)
    parser.add_argument("--corpus-dir", type=Path, default=None)
    args = parser.parse_args()

    t0 = time.perf_counter()
    res = run_fuzz_campaign(seed=args.seed, iters=args.iters, corpus_dir=args.corpus_dir)
    elapsed = time.perf_counter() - t0
    print(
        f"PYTHON_FUZZ_DONE seed={args.seed} iters={res['iters']} elapsed_s={elapsed:.2f} "
        f"native={_native.is_native_available()} crashes={res['crashes']} "
        f"native_panics={res['native_panics']} parity_mismatches={res['parity_mismatches']} "
        f"false_passes={res['false_passes']}"
    )
    if any(res[k] > 0 for k in ("crashes", "native_panics", "parity_mismatches", "false_passes")):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
