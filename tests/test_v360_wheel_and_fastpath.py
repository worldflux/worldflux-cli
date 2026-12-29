"""Regression tests for worldflux-cli v3.6.0 fast path, nf/dnf flags, isolation, and wheel builder."""

from __future__ import annotations

import json
import math
import struct
import zlib

import pytest

from worldflux_cli import _native, __version__
from worldflux_cli.evaluator import _evaluate_clean_frames, audit_bytes
from worldflux_cli.mcap_parser import parse_container_bytes


def _mcap_rec(opcode: int, payload: bytes) -> bytes:
    return bytes([opcode]) + struct.pack("<Q", len(payload)) + payload


def _mcap_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<I", len(b)) + b


def _cdr_align(buf: bytearray, align: int) -> None:
    rem = len(buf) % align
    if rem:
        buf.extend(b"\x00" * (align - rem))


def _cdr_str(buf: bytearray, s: str) -> None:
    _cdr_align(buf, 4)
    b = s.encode("utf-8") + b"\x00"
    buf.extend(struct.pack("<I", len(b)))
    buf.extend(b)


def _cdr_header(buf: bytearray, sec: int, nsec: int, frame_id: str = "base") -> None:
    buf.extend(struct.pack("<iI", sec, nsec))
    _cdr_str(buf, frame_id)


def _make_joint_state_cdr(
    sec: int,
    nsec: int,
    names: list[str],
    positions: list[float],
    velocities: list[float] | None = None,
    efforts: list[float] | None = None,
    *,
    omit_efforts: bool = False,
) -> bytes:
    body = bytearray()
    _cdr_header(body, sec, nsec)
    _cdr_align(body, 4)
    body.extend(struct.pack("<I", len(names)))
    for n in names:
        _cdr_str(body, n)
    seqs = (positions, velocities or []) if omit_efforts else (positions, velocities or [], efforts or [])
    for arr in seqs:
        _cdr_align(body, 4)
        body.extend(struct.pack("<I", len(arr)))
        if arr:
            _cdr_align(body, 8)
            body.extend(struct.pack(f"<{len(arr)}d", *arr))
    return b"\x00\x01\x00\x00" + bytes(body)


def _make_twist_cdr(vx: float, vy: float, az: float) -> bytes:
    return b"\x00\x01\x00\x00" + struct.pack("<6d", vx, vy, 0.0, 0.0, 0.0, az)


def _make_odom_cdr(sec: int, nsec: int, cov0: float, vx: float, z: float = 0.0) -> bytes:
    body = bytearray()
    _cdr_header(body, sec, nsec)
    _cdr_str(body, "base_link")
    _cdr_align(body, 8)
    body.extend(struct.pack("<7d", 0.0, 0.0, z, 0.0, 0.0, 0.0, 1.0))
    cov = [cov0] + [0.0] * 35
    body.extend(struct.pack("<36d", *cov))
    body.extend(struct.pack("<6d", vx, 0.0, 0.0, 0.0, 0.0, 0.0))
    return b"\x00\x01\x00\x00" + bytes(body)


def _build_chunked_mcap(
    schemas: list[tuple[int, str, str]],
    channels: list[tuple[int, int, str, str]],
    messages: list[tuple[int, int, int, bytes]],
    *,
    pad: bool = True,
) -> bytes:
    msgs = list(messages)
    chunk_recs = bytearray()
    for cid, seq, log_ns, payload in msgs:
        msg = struct.pack("<HIQQ", cid, seq, log_ns, log_ns) + payload
        chunk_recs.extend(_mcap_rec(0x05, msg))
    while pad and len(chunk_recs) < 4200 and msgs:
        cid, seq, log_ns, payload = msgs[-1]
        msg = struct.pack("<HIQQ", cid, seq + 1, log_ns + 1_000_000, log_ns + 1_000_000) + payload
        chunk_recs.extend(_mcap_rec(0x05, msg))
        msgs.append((cid, seq + 1, log_ns + 1_000_000, payload))
    raw_chunk = bytes(chunk_recs)
    crc = zlib.crc32(raw_chunk) & 0xFFFFFFFF
    chunk_hdr = struct.pack("<QQQI", 0, 0, len(raw_chunk), crc) + _mcap_str("none") + struct.pack("<Q", len(raw_chunk))
    parts = [b"\x89MCAP0\r\n"]
    parts.append(_mcap_rec(0x01, _mcap_str("ros2") + _mcap_str("worldflux")))
    for sid, sname, senc in schemas:
        parts.append(_mcap_rec(0x03, struct.pack("<H", sid) + _mcap_str(sname) + _mcap_str(senc) + struct.pack("<I", 0)))
    for cid, sid, topic, menc in channels:
        parts.append(_mcap_rec(0x04, struct.pack("<HH", cid, sid) + _mcap_str(topic) + _mcap_str(menc) + struct.pack("<I", 0)))
    parts.append(_mcap_rec(0x06, chunk_hdr + raw_chunk))
    parts.append(_mcap_rec(0x0F, struct.pack("<I", 0)))
    parts.append(_mcap_rec(0x02, struct.pack("<QQI", 0, 0, 0)))
    parts.append(b"\x89MCAP0\r\n")
    return b"".join(parts)


def _run_native_and_fallback(monkeypatch: pytest.MonkeyPatch, fn):
    import os
    # Ensure native run uses a real loaded library when present, then truly force Python fallback via _LIB = None.
    orig_lib = _native._LIB
    orig_feat = _native._LOADED_FEATURES
    if orig_lib is None:
        monkeypatch.delenv("WORLDFLUX_DISABLE_NATIVE", raising=False)
        reloaded = _native._load_native_lib()
        monkeypatch.setattr(_native, "_LIB", reloaded)
        orig_lib = reloaded
        orig_feat = _native._LOADED_FEATURES
    if orig_lib is not None:
        assert _native.is_native_available() is True
        nat_res = fn()
    elif os.environ.get("WORLDFLUX_REQUIRE_NATIVE", "").strip() == "1":
        raise RuntimeError("WORLDFLUX_REQUIRE_NATIVE=1 but native library failed to load")
    else:
        nat_res = None

    monkeypatch.setattr(_native, "_LIB", None)
    monkeypatch.setattr(_native, "_LOADED_FEATURES", 0)
    monkeypatch.setenv("WORLDFLUX_DISABLE_NATIVE", "1")
    assert _native.is_native_available() is False
    py_res = fn()

    monkeypatch.setattr(_native, "_LIB", orig_lib)
    monkeypatch.setattr(_native, "_LOADED_FEATURES", orig_feat)
    monkeypatch.delenv("WORLDFLUX_DISABLE_NATIVE", raising=False)
    return (nat_res if nat_res is not None else py_res), py_res


def test_version_is_360() -> None:
    assert __version__ == "3.11.0"


@pytest.mark.parametrize(
    ("schema", "payload_ok", "payload_nf", "expected_nf"),
    [
        (
            "sensor_msgs/msg/JointState",
            _make_joint_state_cdr(1, 0, ["j0", "j1"], [0.1, 0.2]),
            _make_joint_state_cdr(1, 0, ["j0", "j1"], [float("nan"), 0.2]),
            2,  # observation.state + action (fallback from velocities)
        ),
        (
            "sensor_msgs/msg/JointState",
            _make_joint_state_cdr(1, 0, ["j0", "j1"], [0.1, 0.2], [0.0, 0.0], [0.1, 0.2]),
            _make_joint_state_cdr(1, 0, ["j0", "j1"], [0.1, 0.2], [0.0, 0.0], [float("inf"), float("nan")]),
            2,  # B03: dropped non-finite efforts
        ),
        (
            "geometry_msgs/msg/Twist",
            _make_twist_cdr(0.5, 0.0, 0.1),
            _make_twist_cdr(float("inf"), 0.0, 0.1),
            1,
        ),
        (
            "nav_msgs/msg/Odometry",
            _make_odom_cdr(1, 0, 0.01, 0.5),
            _make_odom_cdr(1, 0, float("-inf"), 0.5, z=float("nan")),
            2,  # B03: dropped non-finite pose[2] + cov0
        ),
        (
            "nav_msgs/msg/Odometry",
            _make_odom_cdr(1, 0, 0.01, 0.5),
            _make_odom_cdr(1, 0, 0.01, float("-inf")),
            1,
        ),
    ],
)
def test_nonfinite_cdr_nf_and_dnf_native_vs_python_parity(
    monkeypatch: pytest.MonkeyPatch,
    schema: str,
    payload_ok: bytes,
    payload_nf: bytes,
    expected_nf: int,
) -> None:
    msgs = [(1, i, (i + 1) * 10_000_000, payload_ok if i != 2 else payload_nf) for i in range(60)]
    mcap_bytes = _build_chunked_mcap([(1, schema, "ros2msg")], [(1, 1, "/topic", "cdr")], msgs)

    rep_nat, rep_py = _run_native_and_fallback(monkeypatch, lambda: audit_bytes("nf.mcap", mcap_bytes))
    assert rep_nat.passed is False
    assert rep_py.passed is False
    assert rep_nat.non_finite_value_count == expected_nf
    assert rep_py.non_finite_value_count == expected_nf
    assert rep_nat.report_sha256 == rep_py.report_sha256


def test_joint_name_nan_string_fails_closed_both_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    bad_name_cdr = _make_joint_state_cdr(1, 0, ["nan", "j1"], [0.1, 0.2])
    msgs = [(1, i, (i + 1) * 10_000_000, bad_name_cdr) for i in range(60)]
    mcap_bytes = _build_chunked_mcap(
        [(1, "sensor_msgs/msg/JointState", "ros2msg")],
        [(1, 1, "/joint_states", "cdr")],
        msgs,
    )
    rep_nat, rep_py = _run_native_and_fallback(monkeypatch, lambda: audit_bytes("nan_name.mcap", mcap_bytes))
    assert rep_nat.passed is False
    assert rep_py.passed is False
    assert rep_nat.non_finite_value_count > 0
    assert rep_nat.non_finite_value_count == rep_py.non_finite_value_count
    assert rep_nat.report_sha256 == rep_py.report_sha256


def test_joint_name_pii_scrubbed_in_runtime_frames(monkeypatch: pytest.MonkeyPatch) -> None:
    pii_cdr = _make_joint_state_cdr(1, 0, ["operator@example.com", "j1"], [0.1, 0.2])
    msgs = [(1, i, (i + 1) * 10_000_000, pii_cdr) for i in range(60)]
    mcap_bytes = _build_chunked_mcap(
        [(1, "sensor_msgs/msg/JointState", "ros2msg")],
        [(1, 1, "/joint_states", "cdr")],
        msgs,
    )
    c_nat, c_py = _run_native_and_fallback(monkeypatch, lambda: parse_container_bytes(mcap_bytes, include_runtime_frames=True))
    for c in (c_nat, c_py):
        assert c.stripped_biometric_count > 0
        for fr in c.clean_frames + c.runtime_frames:
            assert "operator@example.com" not in json.dumps(fr.get("joint_names", []))


def test_omitted_and_truncated_joint_state_efforts_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    omitted_cdr = _make_joint_state_cdr(1, 0, ["j0"], [0.1], [0.2], omit_efforts=True)
    msgs_ok = [(1, i, (i + 1) * 10_000_000, omitted_cdr) for i in range(60)]
    mcap_ok = _build_chunked_mcap(
        [(1, "sensor_msgs/msg/JointState", "ros2msg")],
        [(1, 1, "/joint_states", "cdr")],
        msgs_ok,
    )
    c_nat, c_py = _run_native_and_fallback(monkeypatch, lambda: parse_container_bytes(mcap_ok, include_runtime_frames=True))
    assert len(c_nat.runtime_frames) == len(c_py.runtime_frames) >= 60

    trunc_cdr = omitted_cdr + b"\x05\x00"
    msgs_bad = [(1, i, (i + 1) * 10_000_000, omitted_cdr if i == 0 else trunc_cdr) for i in range(60)]
    mcap_bad = _build_chunked_mcap(
        [(1, "sensor_msgs/msg/JointState", "ros2msg")],
        [(1, 1, "/joint_states", "cdr")],
        msgs_bad,
    )
    r_nat, r_py = _run_native_and_fallback(monkeypatch, lambda: parse_container_bytes(mcap_bad, include_runtime_frames=True))
    assert r_nat.undecoded_message_count == r_py.undecoded_message_count >= 59
    assert len(r_nat.clean_frames) == len(r_py.clean_frames) == 1


def test_mutable_frame_isolation_and_direct_eval_nonfinite(monkeypatch: pytest.MonkeyPatch) -> None:
    js_cdr = _make_joint_state_cdr(1, 0, ["j0", "j1"], [0.1, 0.2])
    msgs = [(1, i, (i + 1) * 20_000_000, js_cdr) for i in range(80)]
    mcap_bytes = _build_chunked_mcap(
        [(1, "sensor_msgs/msg/JointState", "ros2msg")],
        [(1, 1, "/joint_states", "cdr")],
        msgs,
    )
    c = parse_container_bytes(mcap_bytes, include_runtime_frames=True, include_action_frames=True)
    assert c.action_frames is not None
    c.action_frames[0]["observation.state"][0] = float("nan")
    assert math.isfinite(c.clean_frames[0]["observation.state"][0])
    assert math.isfinite(c.runtime_frames[0]["observation.state"][0])

    # Mutating public clean_frames and passing directly to _evaluate_clean_frames MUST detect NaN.
    c.clean_frames[0]["observation.state"][0] = float("nan")
    rep = _evaluate_clean_frames("mut.mcap", len(mcap_bytes), c, c.clean_frames)
    assert rep.passed is False
    assert rep.non_finite_value_count > 0


def test_json_mcap_bad_log_time_matches_rt_flag() -> None:
    bad_json = json.dumps({"log_time": "bad", "ego_speed_mps": 0.5, "min_clearance_m": 2.0}).encode("utf-8")
    good_json = json.dumps({"log_time": 1.0, "ego_speed_mps": 0.5, "min_clearance_m": 2.0}).encode("utf-8")
    mcap_bytes = _build_chunked_mcap(
        [(1, "std_msgs/msg/String", "json")],
        [(1, 1, "/state", "json")],
        [(1, 0, 1_000_000_000, bad_json), (1, 1, 2_000_000_000, good_json)],
    )
    c_true = parse_container_bytes(mcap_bytes, include_runtime_frames=True)
    c_false = parse_container_bytes(mcap_bytes, include_runtime_frames=False)
    assert c_true.undecoded_message_count == c_false.undecoded_message_count
    assert c_true.corrupt_line_count == c_false.corrupt_line_count
    r_true = _evaluate_clean_frames("bad_lt.mcap", len(mcap_bytes), c_true, c_true.clean_frames)
    r_false = _evaluate_clean_frames("bad_lt.mcap", len(mcap_bytes), c_false, c_false.clean_frames)
    assert r_true.passed is False
    assert r_false.passed is False
    assert r_true.report_sha256 == r_false.report_sha256


def test_huge_int_no_overflow_error() -> None:
    huge = 10**400
    for payload in (
        [{"timestamp": 0.0, "action": [huge, 0.0]}],
        [{"timestamp": 0.0, "action": [0.1, 0.0], "observation.state": [huge, 0.0]}],
        [{"timestamp": huge, "action": [0.1, 0.0]}],
    ):
        raw = "\n".join(json.dumps(f) for f in payload).encode("utf-8")
        rep = audit_bytes("huge.jsonl", raw)
        assert rep.frame_count == 1


def test_include_runtime_frames_false_matches_true_sha() -> None:
    js_cdr = _make_joint_state_cdr(1, 0, ["j0", "j1"], [0.1, 0.2])
    msgs = [(1, i, (i + 1) * 20_000_000, js_cdr) for i in range(80)]
    mcap_bytes = _build_chunked_mcap(
        [(1, "sensor_msgs/msg/JointState", "ros2msg")],
        [(1, 1, "/joint_states", "cdr")],
        msgs,
    )
    c_true = parse_container_bytes(mcap_bytes, include_runtime_frames=True)
    c_false = parse_container_bytes(mcap_bytes, include_runtime_frames=False)
    assert len(c_true.runtime_frames) >= 80
    assert "joint_positions" in c_true.runtime_frames[0]
    assert c_true.clean_frames == c_false.clean_frames
    assert c_true.action_frames == c_false.action_frames

    r_true = _evaluate_clean_frames("rt.mcap", len(mcap_bytes), c_true, c_true.clean_frames)
    r_false = _evaluate_clean_frames("rt.mcap", len(mcap_bytes), c_false, c_false.clean_frames)
    assert r_true.report_sha256 == r_false.report_sha256
    assert r_true.lerobot_kinematics == r_false.lerobot_kinematics


def test_hazard_free_fastpath_with_spike_and_mixed_frames() -> None:
    frames = [
        {
            "timestamp": i * 0.05,
            "episode_index": 0,
            "frame_index": i,
            "action": [0.2 * i, 0.1 * i] if i != 5 else [5.0, 5.0],
            "observation.state": [0.0, 0.0] if i < 10 else [0.1 * i, 0.0],
        }
        for i in range(20)
    ]
    raw_jsonl = "\n".join(json.dumps(f) for f in frames).encode("utf-8")
    rep = audit_bytes("spike.jsonl", raw_jsonl)
    assert rep.lerobot_kinematics["spike_count"] >= 1
    assert rep.lerobot_kinematics["stale_runs"] >= 1
    assert any(not math.isnan(s.tick) for s in rep.timeline)


def test_r2_b02_legacy_abi_v3_skips_native_chunk_walker(monkeypatch: pytest.MonkeyPatch) -> None:
    nf_effort_cdr = _make_joint_state_cdr(1, 0, ["j0"], [0.1], [0.0], [float("inf")])
    ok_effort_cdr = _make_joint_state_cdr(1, 0, ["j0"], [0.1], [0.0], [0.2])
    msgs = [(1, i, (i + 1) * 10_000_000, nf_effort_cdr if i == 2 else ok_effort_cdr) for i in range(60)]
    mcap_bytes = _build_chunked_mcap([(1, "sensor_msgs/msg/JointState", "ros2msg")], [(1, 1, "/js", "cdr")], msgs)

    monkeypatch.setattr(_native, "has_cdr_nf_flags", lambda: False)
    called = []
    monkeypatch.setattr(_native, "walk_mcap_chunk_ros2_json", lambda *a, **kw: called.append(1) or None)
    rep = audit_bytes("legacy.mcap", mcap_bytes)
    assert called == []
    assert rep.passed is False
    assert rep.non_finite_value_count == 1


def test_r2_b03_discarded_twist_and_odom_components_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    tw_ok = b"\x00\x01\x00\x00" + struct.pack("<6d", 0.5, 0.0, 0.0, 0.0, 0.0, 0.1)
    tw_bad_vz = b"\x00\x01\x00\x00" + struct.pack("<6d", 0.5, 0.0, float("nan"), 0.0, float("inf"), 0.1)
    msgs_tw = [(1, i, (i + 1) * 10_000_000, tw_bad_vz if i == 3 else tw_ok) for i in range(60)]
    mcap_tw = _build_chunked_mcap([(1, "geometry_msgs/msg/Twist", "ros2msg")], [(1, 1, "/cmd_vel", "cdr")], msgs_tw)
    r_nat, r_py = _run_native_and_fallback(monkeypatch, lambda: audit_bytes("tw_dnf.mcap", mcap_tw))
    assert r_nat.passed is False and r_py.passed is False
    assert r_nat.non_finite_value_count == r_py.non_finite_value_count == 2
    assert r_nat.report_sha256 == r_py.report_sha256

    # Odometry with non-finite pose_cov[10], twist.angular.x, and trailing twist_cov[35]
    def _odom_custom(cov10: float, ax: float, tcov35: float = 0.0) -> bytes:
        body = bytearray()
        _cdr_header(body, 1, 0)
        _cdr_str(body, "base_link")
        _cdr_align(body, 8)
        body.extend(struct.pack("<7d", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0))
        cov = [0.0] * 36
        cov[10] = cov10
        body.extend(struct.pack("<36d", *cov))
        body.extend(struct.pack("<6d", 0.5, 0.0, 0.0, ax, 0.0, 0.0))
        tcov = [0.0] * 36
        tcov[35] = tcov35
        body.extend(struct.pack("<36d", *tcov))
        return b"\x00\x01\x00\x00" + bytes(body)

    odom_ok = _odom_custom(0.01, 0.0, 0.0)
    odom_bad = _odom_custom(float("inf"), float("nan"), float("-inf"))
    msgs_od = [(1, i, (i + 1) * 10_000_000, odom_bad if i == 4 else odom_ok) for i in range(60)]
    mcap_od = _build_chunked_mcap([(1, "nav_msgs/msg/Odometry", "ros2msg")], [(1, 1, "/odom", "cdr")], msgs_od)
    o_nat, o_py = _run_native_and_fallback(monkeypatch, lambda: audit_bytes("od_dnf.mcap", mcap_od))
    assert o_nat.passed is False and o_py.passed is False
    assert o_nat.non_finite_value_count == o_py.non_finite_value_count == 3
    assert o_nat.report_sha256 == o_py.report_sha256


def test_r2_h01_runtime_pii_in_mixed_json_joint_names_and_interface_values() -> None:
    mixed_json = json.dumps({
        "timestamp": 1.0,
        "joint_names": ["operator@example.com", "j0", 42],
        "interface_values": {
            "operator@example.com": {"position": 0.1},
            "face_embedding": [0.1, 0.2],
            "password": "secret",
        },
        "observation.state": [0.1],
    }).encode("utf-8")
    mcap_bytes = _build_chunked_mcap(
        [(1, "std_msgs/msg/String", "json")],
        [(1, 1, "/djs", "json")],
        [(1, 0, 1_000_000_000, mixed_json)],
        pad=False,
    )
    c = parse_container_bytes(mcap_bytes, include_runtime_frames=True)
    for fr in c.runtime_frames:
        assert fr["joint_names"][1] == "j0"
        dumped = json.dumps(fr)
        assert "operator@example.com" not in dumped
        assert "face_embedding" not in dumped
        assert "password" not in dumped


def test_r4_h01_json_runtime_frames_full_recursive_scrub() -> None:
    payload = json.dumps({
        "timestamp": 1.0,
        "password": "top_secret_pw",
        "face_embedding": [0.1, 0.2, 0.3],
        "fingerprint": "fp_raw_value",
        "note": "contact admin@example.com immediately",
        "joint_names": "operator@example.com",
        "interface_values": [{"password": "nested_pw", "email_note": "ops@example.com"}],
        "observation.state": [0.1],
    }).encode("utf-8")
    mcap_bytes = _build_chunked_mcap(
        [(1, "std_msgs/msg/String", "json")],
        [(1, 1, "/djs", "json")],
        [(1, 0, 1_000_000_000, payload)],
        pad=False,
    )
    c = parse_container_bytes(mcap_bytes, include_runtime_frames=True)
    for fr in c.clean_frames + c.runtime_frames:
        dumped = json.dumps(fr)
        for secret in ("top_secret_pw", "nested_pw", "fp_raw_value", "face_embedding", "admin@example.com", "operator@example.com", "ops@example.com"):
            assert secret not in dumped, f"Leaked {secret!r} in {dumped}"


def test_r2_m01_json_timestamp_semantics() -> None:
    msgs = [
        (1, 0, 1_000_000_000, json.dumps({"timestamp": "2026-12-28T10:00:00Z", "ego_speed_mps": 0.5, "min_clearance_m": 2.0}).encode("utf-8")),
        (1, 1, 2_000_000_000, json.dumps({"timestamp": "1.25", "ego_speed_mps": 0.5, "min_clearance_m": 2.0}).encode("utf-8")),
        (1, 2, 3_000_000_000, json.dumps({"timestamp": "2026-12-28T10:00:00", "ego_speed_mps": 0.5, "min_clearance_m": 2.0}).encode("utf-8")),
        (1, 3, 4_000_000_000, json.dumps({"timestamp": True, "ego_speed_mps": 0.5, "min_clearance_m": 2.0}).encode("utf-8")),
    ]
    mcap_bytes = _build_chunked_mcap([(1, "std_msgs/msg/String", "json")], [(1, 1, "/state", "json")], msgs, pad=False)
    c_true = parse_container_bytes(mcap_bytes, include_runtime_frames=True)
    c_false = parse_container_bytes(mcap_bytes, include_runtime_frames=False)
    assert c_true.undecoded_message_count == c_false.undecoded_message_count == 1
    assert len(c_true.clean_frames) == len(c_false.clean_frames) == 3
    assert isinstance(c_true.clean_frames[0]["timestamp"], float)
    assert c_true.clean_frames[1]["timestamp"] == 1.25
    # R3-M01: naive ISO timestamp interpreted deterministically as UTC.
    assert c_true.clean_frames[2]["timestamp"] == c_true.clean_frames[0]["timestamp"]
