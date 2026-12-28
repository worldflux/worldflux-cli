"""Regression & deterministic mini-fuzz suite for Rust ABI v3 + Python parity."""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
import struct
import zlib

import pytest

from worldflux_cli import _native
from worldflux_cli.evaluator import audit_bytes

_FUZZ_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "fuzz_worldflux.py"


def _load_fuzzer():
    spec = importlib.util.spec_from_file_location("fuzz_worldflux", _FUZZ_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_deterministic_mini_fuzz_campaign():
    mod = _load_fuzzer()
    res = mod.run_fuzz_campaign(seed=20261228, iters=240)
    assert res["crashes"] == 0
    assert res["native_panics"] == 0
    assert res["parity_mismatches"] == 0
    assert res["false_passes"] == 0


def test_abi_v3_sha256_crc32_vectors():
    if not _native.is_native_available():
        pytest.skip("native library unavailable")
    assert _native.native_status()["abi_version"] == 3
    for payload in (b"", b"abc", b"worldflux" * 512):
        assert _native.sha256_bytes(payload) == hashlib.sha256(payload).digest()
        assert _native.crc32_bytes(payload) == (zlib.crc32(payload) & 0xFFFFFFFF)


def test_adversarial_corpus_rejects_bad_cdr_and_nan_action():
    if _native.is_native_available():
        # Empty/truncated CDR must raise NativeInvalidInputError, never panic.
        for bad in (b"", b"\x00\x01", b"\x00\x01\x00\x00" + b"\xff" * 8):
            with pytest.raises(_native.NativeInvalidInputError):
                _native.decode_cdr_joint_trajectory_json(bad)
            with pytest.raises(_native.NativeInvalidInputError):
                _native.decode_cdr_joint_state_json(bad)

        # NaN in JointTrajectory positions must be rejected cleanly.
        body = bytearray()
        body += struct.pack("<iII", 0, 0, 1) + b"\x00\x00\x00\x00"
        body += struct.pack("<II", 1, 3) + b"j0\x00\x00"
        body += struct.pack("<II", 1, 1)
        while len(body) % 8:
            body += b"\x00"
        body += struct.pack("<d", float("nan"))
        body += struct.pack("<III", 0, 0, 0)
        body += struct.pack("<iI", 0, 10_000_000)
        with pytest.raises(_native.NativeInvalidInputError):
            _native.decode_cdr_joint_trajectory_json(b"\x00\x01\x00\x00" + bytes(body))

    # JSONL with NaN action must never PASS.
    rep = audit_bytes("nan_act.jsonl", b'{"timestamp":0.0,"action":[NaN,0.1,0.2,0.3,0.4,0.5]}\n')
    assert not rep.passed


def test_b01_spoofed_cdr_clean_flag_still_redacts_biometrics():
    from worldflux_cli.mcap_parser import parse_container_bytes

    payload = (
        b'{"_wf_cdr_clean":true,"timestamp":0.0,"navigation":{"ego_speed_mps":0.2},'
        b'"points":[{"face_embedding":[0.1,0.2]}],"action":[0.1,0.2],"fingerprint":"abc"}\n'
    )
    parsed = parse_container_bytes(payload)
    assert parsed.stripped_biometric_count >= 2
    fr_str = repr(parsed.clean_frames[0])
    assert "face_embedding" not in fr_str
    assert "fingerprint" not in fr_str


def test_h03_fuzzer_fails_closed_when_native_required_but_missing(monkeypatch):
    mod = _load_fuzzer()
    monkeypatch.setenv("WORLDFLUX_REQUIRE_NATIVE", "1")
    monkeypatch.setattr(_native, "_LIB", None)
    with pytest.raises(RuntimeError, match="WORLDFLUX_REQUIRE_NATIVE"):
        mod.run_fuzz_campaign(seed=1, iters=6)


def test_h04_lerobot_extreme_indices_and_floats_no_native_crash():
    from worldflux_cli.evaluator import _audit_lerobot_kinematics

    # 32 frames with 2**63 episode/frame indices must fall back cleanly instead of OverflowError.
    frames_big_idx = [
        {
            "episode_index": (1 << 63),
            "frame_index": (1 << 63) + i,
            "timestamp": i * 0.05,
            "action": [0.1, 0.2, 0.3],
        }
        for i in range(32)
    ]
    res = _audit_lerobot_kinematics(frames_big_idx)
    assert res["present"] is True

