"""Tests for WorldFlux CLI v3.1.0 upgrades: degree-unit calibration, .mcap sanitize, CDR Range/Accel, and --measure."""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
import struct
import sys
import types
import zlib

import pytest

from worldflux_cli import cli, mcap_parser
from worldflux_cli.evaluator import audit_bytes, sanitize_file


def _mcap_rec(op: int, payload: bytes) -> bytes:
    return struct.pack("<BQ", op, len(payload)) + payload


def _mcap_bstr(data: bytes) -> bytes:
    return struct.pack("<I", len(data)) + data


def _build_mcap(
    schemas: list[tuple[int, str, str]],
    chans: list[tuple[int, int, str, str]],
    msgs: list[tuple[int, int, int, int, bytes]],
) -> bytes:
    body = _mcap_rec(1, _mcap_bstr(b"") + _mcap_bstr(b"v310-test"))
    for sid, name, enc in schemas:
        body += _mcap_rec(3, struct.pack("<H", sid) + _mcap_bstr(name.encode()) + _mcap_bstr(enc.encode()) + _mcap_bstr(b""))
    for cid, sid, topic, enc in chans:
        body += _mcap_rec(4, struct.pack("<HH", cid, sid) + _mcap_bstr(topic.encode()) + _mcap_bstr(enc.encode()) + struct.pack("<I", 0))
    for cid, seq, log_ns, pub_ns, payload in msgs:
        body += _mcap_rec(5, struct.pack("<HIQQ", cid, seq, log_ns, pub_ns) + payload)
    raw = mcap_parser.MCAP_MAGIC + body
    raw += _mcap_rec(15, struct.pack("<I", zlib.crc32(raw) & 0xFFFFFFFF))
    raw += _mcap_rec(2, struct.pack("<QQI", 0, 0, 0)) + mcap_parser.MCAP_MAGIC
    return raw


def _cdr_header(sec: int, nsec: int, *, endian: str = "<") -> bytes:
    # 1-byte NUL frame_id + padding handled by caller
    return struct.pack(f"{endian}iII", sec, nsec, 1) + b"\x00"


def _pad(b: bytes, align: int) -> bytes:
    rem = len(b) % align
    return b if rem == 0 else b + b"\x00" * (align - rem)


def _cdr_range(sec: int, nsec: int, rmin: float, rmax: float, rng: float, *, little_endian: bool = True) -> bytes:
    encap = b"\x00\x01\x00\x00" if little_endian else b"\x00\x00\x00\x00"
    endian = "<" if little_endian else ">"
    hdr = _cdr_header(sec, nsec, endian=endian)
    body = _pad(hdr + b"\x00", 4) + struct.pack(f"{endian}4f", 0.5, rmin, rmax, rng)
    return encap + body


def _cdr_accel(ax: float, ay: float, *, little_endian: bool = True) -> bytes:
    encap = b"\x00\x01\x00\x00" if little_endian else b"\x00\x00\x00\x00"
    endian = "<" if little_endian else ">"
    return encap + struct.pack(f"{endian}6d", ax, ay, 0.0, 0.0, 0.0, 0.0)


def _cdr_accel_stamped(sec: int, nsec: int, ax: float, ay: float, *, little_endian: bool = True) -> bytes:
    encap = b"\x00\x01\x00\x00" if little_endian else b"\x00\x00\x00\x00"
    endian = "<" if little_endian else ">"
    body = _pad(_cdr_header(sec, nsec, endian=endian), 8) + struct.pack(f"{endian}6d", ax, ay, 0.0, 0.0, 0.0, 0.0)
    return encap + body


def _make_onnx(val: float) -> bytes:
    def _varint(n: int) -> bytes:
        out = bytearray()
        while n >= 0x80:
            out.append((n & 0x7F) | 0x80)
            n >>= 7
        out.append(n)
        return bytes(out)

    def _pb_b(f: int, d: bytes) -> bytes:
        return _varint((f << 3) | 2) + _varint(len(d)) + d

    def _pb_v(f: int, v: int) -> bytes:
        return _varint((f << 3) | 0) + _varint(v)

    t = _pb_v(1, 4) + _pb_v(2, 1) + _pb_b(8, b"w") + _pb_b(9, struct.pack("<4f", val, 1.0, 2.0, 3.0))
    g = _pb_b(1, _pb_b(4, b"MatMul")) + _pb_b(2, b"g") + _pb_b(5, t)
    return _pb_v(1, 8) + _pb_b(7, g)


def test_degree_unit_calibration_p06_p11_normal_vs_spike_and_freeze() -> None:
    """Degree-scale arm motion passes P06 & 1-tick quantization passes P11; true 60-deg spike and 1-deg freeze fail."""
    # Normal smooth degree-scale trajectory (~6.6 deg steps, p99 |action| ~90 deg)
    rows_ok = []
    for i in range(25):
        ang = 60.0 + i * 2.0
        rows_ok.append(
            {
                "episode_index": 0,
                "frame_index": i,
                "timestamp": i / 30.0,
                "action": [ang, -ang, 45.0, 30.0, -25.0, 15.0],
                "observation.state": [ang, -ang, 45.0, 30.0, -25.0, 15.0],
            }
        )
    # Add brisk normal 6.6 deg step + 1-tick (0.088 deg) frozen-state wobble for 5 frames
    base = rows_ok[-1]["action"][0]
    for k in range(5):
        rows_ok.append(
            {
                "episode_index": 0,
                "frame_index": 25 + k,
                "timestamp": (25 + k) / 30.0,
                "action": [base + 0.088 * (k + 1), -base, 45.0, 30.0, -25.0, 15.0],
                "observation.state": [base, -base, 45.0, 30.0, -25.0, 15.0],
            }
        )
    rep_ok = audit_bytes("deg_ok.jsonl", ("\n".join(json.dumps(r) for r in rows_ok) + "\n").encode())
    assert rep_ok.passed is True, rep_ok.failed_axioms
    assert rep_ok.lerobot_kinematics["spike_count"] == 0

    # True 60-degree single-step spike MUST fail P06
    rows_spike = [dict(r) for r in rows_ok]
    rows_spike[10] = dict(rows_spike[10], action=[160.0, -100.0, 45.0, 30.0, -25.0, 15.0])
    rep_spike = audit_bytes("deg_spike.jsonl", ("\n".join(json.dumps(r) for r in rows_spike) + "\n").encode())
    assert "P06" in rep_spike.failed_axioms

    # True >=4-frame frozen state with 1.5 deg/step leader command (>0.573 deg) MUST fail P11
    rows_freeze = [dict(r) for r in rows_ok]
    for k in range(5):
        rows_freeze[15 + k] = dict(
            rows_freeze[15 + k],
            action=[90.0 + 1.5 * k, -90.0, 45.0, 30.0, -25.0, 15.0],
        )
        rows_freeze[15 + k]["observation.state"] = [90.0, -90.0, 45.0, 30.0, -25.0, 15.0]
    rep_freeze = audit_bytes("deg_freeze.jsonl", ("\n".join(json.dumps(r) for r in rows_freeze) + "\n").encode())
    assert "P11" in rep_freeze.failed_axioms


def test_sanitize_mcap_output_and_ignore_non_kinematic(tmp_path: Path) -> None:
    """wflux sanitize writes a valid CRC32 MCAP v0 container and skips auxiliary topics with --ignore-non-kinematic."""
    dirty_mcap = tmp_path / "dirty.mcap"
    raw = _build_mcap(
        schemas=[
            (1, "worldflux.state", "jsonschema"),
            (2, "rcl_interfaces/msg/ParameterEvent", "ros2msg"),
        ],
        chans=[
            (1, 1, "/state", "json"),
            (2, 2, "/parameter_events", "cdr"),
        ],
        msgs=[
            (
                1,
                0,
                1_000_000_000,
                1_000_000_000,
                json.dumps(
                    {
                        "timestamp": 1.0,
                        "ego_speed_mps": 0.4,
                        "nearest_human_dist_m": 2.2,
                        "operator_email": "alice@example.com",
                        "observation.images.cam0": "raw_biometric_img",
                    }
                ).encode(),
            ),
            (2, 0, 1_010_000_000, 1_010_000_000, b"\x00\x01\x00\x00\x00\x00\x00\x00"),
        ],
    )
    dirty_mcap.write_bytes(raw)
    clean_mcap = tmp_path / "clean.mcap"
    rc = cli.run_cli(
        ["sanitize", str(dirty_mcap), "--out", str(clean_mcap), "--strict-allowlist", "--ignore-non-kinematic", "--format", "json"]
    )
    assert rc == 0
    clean_bytes = clean_mcap.read_bytes()
    assert clean_bytes.startswith(mcap_parser.MCAP_MAGIC) and clean_bytes.endswith(mcap_parser.MCAP_MAGIC)
    channels = mcap_parser.inspect_mcap_channels(clean_bytes)
    assert list(channels.keys()) == [1] and channels[1].decoded_messages == 1
    parsed = mcap_parser.parse_container_bytes(clean_bytes)
    assert parsed.undecoded_message_count == 0
    dumped = json.dumps(parsed.clean_frames)
    assert "alice@example.com" not in dumped and "observation.images" not in dumped

    # .parquet output stays explicitly rejected
    with pytest.raises(ValueError, match="unsupported output extension"):
        sanitize_file(dirty_mcap, tmp_path / "out.parquet", allow_non_kinematic_topics=True)


def test_new_ros2_cdr_range_accel_and_bag_metadata_schemas(tmp_path: Path) -> None:
    """Range (REP-117), Accel, AccelStamped decode in LE/BE, merge order-invariantly, and fail closed on NaN."""
    for le in (True, False):
        r_ok = mcap_parser._decode_ros2_cdr("sensor_msgs/msg/Range", _cdr_range(1, 0, 0.2, 4.0, 1.5, little_endian=le), 1_000_000_000)
        assert r_ok is not None and r_ok["sensor_state"]["min_clearance_m"] == 1.5 and r_ok["sensor_state"]["lidar_healthy"] is True
        r_neginf = mcap_parser._decode_ros2_cdr("sensor_msgs/msg/Range", _cdr_range(1, 0, 0.2, 4.0, float("-inf"), little_endian=le), 1_000_000_000)
        assert r_neginf is not None and r_neginf["sensor_state"]["min_clearance_m"] == 0.2
        r_posinf = mcap_parser._decode_ros2_cdr("sensor_msgs/msg/Range", _cdr_range(1, 0, 0.2, 4.0, float("inf"), little_endian=le), 1_000_000_000)
        assert r_posinf is not None and r_posinf["sensor_state"]["min_clearance_m"] == 4.0
        r_nan = mcap_parser._decode_ros2_cdr("sensor_msgs/msg/Range", _cdr_range(1, 0, 0.2, 4.0, float("nan"), little_endian=le), 1_000_000_000)
        assert r_nan is not None and math.isnan(r_nan["sensor_state"]["min_clearance_m"]) and r_nan["sensor_state"]["lidar_healthy"] is False

        a_ok = mcap_parser._decode_ros2_cdr("geometry_msgs/msg/Accel", _cdr_accel(3.0, 4.0, little_endian=le), 1_000_000_000)
        assert a_ok is not None and a_ok["dynamics"]["accel_mps2"] == 5.0
        as_ok = mcap_parser._decode_ros2_cdr("geometry_msgs/msg/AccelStamped", _cdr_accel_stamped(1, 0, 3.0, 4.0, little_endian=le), 1_000_000_000)
        assert as_ok is not None and as_ok["dynamics"]["accel_mps2"] == 5.0
        as_nan = mcap_parser._decode_ros2_cdr("geometry_msgs/msg/AccelStamped", _cdr_accel_stamped(1, 0, float("nan"), 1.0, little_endian=le), 1_000_000_000)
        assert as_nan is not None and math.isnan(as_nan["dynamics"]["accel_mps2"])

    # Simultaneous Range(ok) + Range(NaN) + AccelStamped order invariance across all 6 permutations
    schemas = [(1, "sensor_msgs/msg/Range", "ros2msg"), (2, "geometry_msgs/msg/AccelStamped", "ros2msg")]
    chans = [(1, 1, "/sonar", "cdr"), (2, 1, "/rear_sonar", "cdr"), (3, 2, "/accel", "cdr")]
    msgs = [
        (1, 0, 1_000_000_000, 1_000_000_000, _cdr_range(1, 0, 0.2, 4.0, 1.5)),
        (2, 0, 1_000_000_000, 1_000_000_000, _cdr_range(1, 0, 0.2, 4.0, float("nan"))),
        (3, 0, 1_000_000_000, 1_000_000_000, _cdr_accel_stamped(1, 0, 3.0, 4.0)),
    ]
    for i, perm in enumerate(itertools.permutations(msgs)):
        p = tmp_path / f"range_perm_{i}.mcap"
        p.write_bytes(_build_mcap(schemas, chans, list(perm)))
        parsed = mcap_parser.parse_container_bytes(p.read_bytes())
        fr = parsed.clean_frames[0]
        assert math.isnan(fr["sensor_state"]["min_clearance_m"]) and fr["sensor_state"]["lidar_healthy"] is False
        assert fr["dynamics"]["accel_mps2"] == 5.0

    # WriteSplitEvent / ParameterEvent are opt-in skippable
    assert "rcl_interfaces/msg/parameterevent" in mcap_parser.NON_KINEMATIC_ROS2_SCHEMAS
    assert "rosbag2_interfaces/msg/writesplitevent" in mcap_parser.NON_KINEMATIC_ROS2_SCHEMAS


def test_check_onnx_budget_measure_mode(tmp_path: Path, monkeypatch, capsys) -> None:
    """check-onnx-budget --measure fails closed when onnxruntime missing/NaN and measures live p50/p95 when available."""
    good = tmp_path / "good.onnx"
    bad = tmp_path / "bad.onnx"
    good.write_bytes(_make_onnx(1.0))
    bad.write_bytes(_make_onnx(float("nan")))

    # 1. NaN ONNX fails closed BEFORE running inference
    assert cli.run_cli(["check-onnx-budget", str(bad), "--hardware", "orin-nano", "--hz", "20", "--measure", "--fail-on", "over-budget", "--format", "json"]) == 2
    j_bad = json.loads(capsys.readouterr().out)
    assert j_bad["heuristic_estimate"] is False and j_bad["integrity_ok"] is False and j_bad["within_budget"] is False

    # 2. Missing onnxruntime fails closed (rc=2), NEVER falls back to heuristic
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    assert cli.run_cli(["check-onnx-budget", str(good), "--hardware", "orin-nano", "--hz", "20", "--measure", "--fail-on", "over-budget", "--format", "json"]) == 2
    assert "onnxruntime" in capsys.readouterr().err

    # 3. Mocked onnxruntime returns live measured p50/p95/mean with heuristic_estimate=False
    class _FakeInput:
        name = "x"
        shape = [1, 4]
        type = "tensor(float)"

    class _FakeSession:
        def __init__(self, _path: str) -> None:
            self.calls = 0

        def get_inputs(self) -> list[_FakeInput]:
            return [_FakeInput()]

        def get_providers(self) -> list[str]:
            return ["CPUExecutionProvider"]

        def run(self, _out, _feed):
            self.calls += 1
            return [None]

    fake_ort = types.SimpleNamespace(InferenceSession=_FakeSession)
    fake_np = types.SimpleNamespace(
        float32="f32", float16="f16", float64="f64", int64="i64", int32="i32", int16="i16", int8="i8", uint8="u8", bool_="b",
        zeros=lambda shape, dtype=None: [[0.0] * shape[-1]],
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    monkeypatch.setitem(sys.modules, "numpy", fake_np)
    # v3.7.0 fail-closed contract: unverified target hardware (orin-nano on host CPU)
    # records live measured latency under MEASURED_HOST_ONLY and never certifies within_budget=True.
    assert cli.run_cli(["check-onnx-budget", str(good), "--hardware", "orin-nano", "--hz", "20", "--measure", "--measure-runs", "10", "--fail-on", "over-budget", "--format", "json"]) == 2
    j_ok = json.loads(capsys.readouterr().out)
    assert j_ok["heuristic_estimate"] is False
    assert j_ok["verdict_basis"] == "MEASURED_HOST_ONLY"
    assert j_ok["host_context"]["hardware_matched"] is False
    assert j_ok["execution_provider"] == "CPUExecutionProvider"
    assert j_ok["measure_runs"] == 10
    assert j_ok["measured_p95_ms"] is not None and j_ok["within_budget"] is False
    assert j_ok["static_estimate_ms"] == j_ok["estimated_ms"]


def test_codex_v310_h1_through_h5_regressions() -> None:
    """Regression coverage for Codex Persona B findings H1-H5."""
    # H1: Stationary degree-scale arm with single 60-deg spike on non-gripper joint MUST fail P06
    stat_rows = [
        {
            "episode_index": 0,
            "frame_index": i,
            "timestamp": i / 30.0,
            "action": [90.0 if i == 5 else 30.0, 45.0, -45.0, 30.0, -30.0, 20.0],
            "observation.state": [30.0, 45.0, -45.0, 30.0, -30.0, 20.0],
        }
        for i in range(10)
    ]
    rep_h1 = audit_bytes("h1_stat_spike.jsonl", ("\n".join(json.dumps(r) for r in stat_rows) + "\n").encode())
    assert "P06" in rep_h1.failed_axioms

    # H2: 4 consecutive stale transitions (5 frozen frames, matching state_pairs >= 4 contract) at 1.5 deg/step MUST fail P11
    five_rows = [
        {
            "episode_index": 0,
            "frame_index": i,
            "timestamp": i / 30.0,
            "action": [40.0 + 1.5 * i, 45.0, -45.0, 30.0, -30.0, 20.0],
            "observation.state": [40.0, 45.0, -45.0, 30.0, -30.0, 20.0],
        }
        for i in range(5)
    ]
    rep_h2 = audit_bytes("h2_five_freeze.jsonl", ("\n".join(json.dumps(r) for r in five_rows) + "\n").encode())
    assert "P11" in rep_h2.failed_axioms

    # H3: Range with max_range=NaN (even with range=+Inf) MUST fail closed (NaN, lidar_healthy=False)
    r_bad_meta = mcap_parser._decode_ros2_cdr(
        "sensor_msgs/msg/Range",
        _cdr_range(1, 0, 0.2, float("nan"), float("inf")),
        1_000_000_000,
    )
    assert r_bad_meta is not None
    assert math.isnan(r_bad_meta["sensor_state"]["min_clearance_m"])
    assert r_bad_meta["sensor_state"]["lidar_healthy"] is False

    # H4: Accel / AccelStamped with NaN in Z-linear or angular components MUST yield NaN accel_mps2
    bad_accel = b"\x00\x01\x00\x00" + struct.pack("<6d", 1.0, 2.0, float("nan"), 0.0, 0.0, 0.0)
    a_bad = mcap_parser._decode_ros2_cdr("geometry_msgs/msg/Accel", bad_accel, 1_000_000_000)
    assert a_bad is not None and math.isnan(a_bad["dynamics"]["accel_mps2"])
    bad_ang = b"\x00\x01\x00\x00" + _pad(_cdr_header(1, 0), 8) + struct.pack("<6d", 1.0, 2.0, 0.0, 0.0, 0.0, float("inf"))
    as_bad = mcap_parser._decode_ros2_cdr("geometry_msgs/msg/AccelStamped", bad_ang, 1_000_000_000)
    assert as_bad is not None and math.isnan(as_bad["dynamics"]["accel_mps2"])


def test_codex_v310_h5_measure_nan_default_rc2(tmp_path: Path, capsys) -> None:
    """H5: check-onnx-budget --measure returns rc=2 on NaN weights even WITHOUT --fail-on over-budget."""
    bad = tmp_path / "bad_default.onnx"
    bad.write_bytes(_make_onnx(float("nan")))
    assert cli.run_cli(["check-onnx-budget", str(bad), "--hardware", "orin-nano", "--hz", "20", "--measure", "--format", "json"]) == 2
    j = json.loads(capsys.readouterr().out)
    assert j["integrity_ok"] is False and j["within_budget"] is False


def test_codex_v310_round2_high1_high2_regressions() -> None:
    """Regression coverage for Codex Persona B Round 2 HIGH-1 & HIGH-2."""
    base_deg = [30.0, 45.0, -45.0, 30.0, -30.0, 20.0]

    # HIGH-1a: Stationary 6-DOF degree-scale arm with single 60-deg spike on joint 5 (last joint)
    last_joint_rows = [
        {
            "episode_index": 0,
            "frame_index": i,
            "timestamp": i / 30.0,
            "action": base_deg[:5] + [base_deg[5] + (60.0 if i == 5 else 0.0)],
            "observation.state": base_deg,
        }
        for i in range(10)
    ]
    rep_last = audit_bytes("r2_high1_last.jsonl", ("\n".join(json.dumps(r) for r in last_joint_rows) + "\n").encode())
    assert rep_last.lerobot_kinematics["gripper_dims"] == []
    assert "P06" in rep_last.failed_axioms
    assert rep_last.lerobot_kinematics["spike_count"] == 2

    # HIGH-2: Two independent 60-deg spikes (frames 3 and 7 of 10) on joint 0 and joint 5
    for j in (0, 5):
        two_spike_rows = [
            {
                "episode_index": 0,
                "frame_index": i,
                "timestamp": i / 30.0,
                "action": [base_deg[k] + (60.0 if (k == j and i in (3, 7)) else 0.0) for k in range(6)],
                "observation.state": base_deg,
            }
            for i in range(10)
        ]
        rep_two = audit_bytes(f"r2_high2_j{j}.jsonl", ("\n".join(json.dumps(r) for r in two_spike_rows) + "\n").encode())
        assert rep_two.lerobot_kinematics["gripper_dims"] == []
        assert "P06" in rep_two.failed_axioms
        assert rep_two.lerobot_kinematics["spike_count"] == 4

    # HIGH-1b: With p90 > 15.0 & median > 2*pi, [0,0,0,4,4,20] stays in radian mode (med=4.0 <= 2*pi)
    # and +2.0 rad spike on joint 3 is NOT masked as a gripper -> P06 FAIL (spike_count == 2).
    base_nonnorm = [0.0, 0.0, 0.0, 4.0, 4.0, 20.0]
    nonnorm_rows = [
        {
            "episode_index": 0,
            "frame_index": i,
            "timestamp": i / 30.0,
            "action": [base_nonnorm[k] + (2.0 if (k == 3 and i == 5) else 0.0) for k in range(6)],
            "observation.state": base_nonnorm,
        }
        for i in range(10)
    ]
    rep_nn = audit_bytes("r2_high1_nonnorm_rad_hi.jsonl", ("\n".join(json.dumps(r) for r in nonnorm_rows) + "\n").encode())
    assert rep_nn.lerobot_kinematics["gripper_dims"] == []
    assert "P06" in rep_nn.failed_axioms
    assert rep_nn.lerobot_kinematics["spike_count"] == 2

    # HIGH-1c: Non-normalized radian-scale stationary arm [0,0,0,4,4,2] with +2.0 rad spike on joint 3
    base_rad_nn = [0.0, 0.0, 0.0, 4.0, 4.0, 2.0]
    rad_nn_rows = [
        {
            "episode_index": 0,
            "frame_index": i,
            "timestamp": i / 30.0,
            "action": [base_rad_nn[k] + (2.0 if (k == 3 and i == 5) else 0.0) for k in range(6)],
            "observation.state": base_rad_nn,
        }
        for i in range(10)
    ]
    rep_rnn = audit_bytes("r2_high1_nonnorm_rad.jsonl", ("\n".join(json.dumps(r) for r in rad_nn_rows) + "\n").encode())
    assert rep_rnn.lerobot_kinematics["gripper_dims"] == []
    assert "P06" in rep_rnn.failed_axioms
    assert rep_rnn.lerobot_kinematics["spike_count"] == 2


def test_codex_v310_round3_regressions() -> None:
    """Regression coverage for Codex Persona B Round 3 HIGH-1, HIGH-2, HIGH-3."""
    base_rad = [0.0, 0.0, 0.0, 4.0, 4.0, 2.0]

    # R3 HIGH-1: Trailing non-gripper joint with +1.0 / +2.0 rad spike or 2->3->4->5->6 stale freeze
    for delta in (1.0, 2.0):
        rows = [
            {
                "episode_index": 0,
                "frame_index": i,
                "timestamp": i / 30.0,
                "action": base_rad[:5] + [base_rad[5] + (delta if i == 5 else 0.0)],
                "observation.state": base_rad,
            }
            for i in range(10)
        ]
        rep = audit_bytes(f"r3_h1_{delta}.jsonl", ("\n".join(json.dumps(r) for r in rows) + "\n").encode())
        assert rep.lerobot_kinematics["gripper_dims"] == []
        assert "P06" in rep.failed_axioms
        assert rep.lerobot_kinematics["spike_count"] == 2

    freeze_rows = [
        {
            "episode_index": 0,
            "frame_index": i,
            "timestamp": i / 30.0,
            "action": base_rad[:5] + [2.0 + float(i)],
            "observation.state": base_rad,
        }
        for i in range(5)
    ]
    rep_frz = audit_bytes("r3_h1_freeze.jsonl", ("\n".join(json.dumps(r) for r in freeze_rows) + "\n").encode())
    assert "P11" in rep_frz.failed_axioms

    # R3 HIGH-2: Isolated repeated +1.0 rad spikes must NOT be treated as held gripper states
    iso_rows = [
        {
            "episode_index": 0,
            "frame_index": i,
            "timestamp": i / 30.0,
            "action": [1.0 if i in (3, 7) else 0.0] + base_rad[1:],
            "observation.state": base_rad,
        }
        for i in range(10)
    ]
    rep_iso = audit_bytes("r3_h2_iso.jsonl", ("\n".join(json.dumps(r) for r in iso_rows) + "\n").encode())
    assert rep_iso.lerobot_kinematics["gripper_dims"] == []
    assert "P06" in rep_iso.failed_axioms
    assert rep_iso.lerobot_kinematics["spike_count"] == 4

    seq_vals = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.01, 0.01, 0.01]
    three_val_rows = [
        {
            "episode_index": 0,
            "frame_index": i,
            "timestamp": i / 30.0,
            "action": [seq_vals[i]] + base_rad[1:],
            "observation.state": base_rad,
        }
        for i in range(10)
    ]
    rep_3v = audit_bytes("r3_h2_3v.jsonl", ("\n".join(json.dumps(r) for r in three_val_rows) + "\n").encode())
    assert rep_3v.lerobot_kinematics["gripper_dims"] == []
    assert "P06" in rep_3v.failed_axioms
    assert rep_3v.lerobot_kinematics["spike_count"] == 2

    # R3 HIGH-3: Two +12.0 rad spikes on [4,4,4,4,4,4] must NOT trigger degree scaling
    base_fours = [4.0] * 6
    out_rows = [
        {
            "episode_index": 0,
            "frame_index": i,
            "timestamp": i / 30.0,
            "action": [4.0 + (12.0 if (k == 3 and i in (3, 7)) else 0.0) for k in range(6)],
            "observation.state": base_fours,
        }
        for i in range(10)
    ]
    rep_out = audit_bytes("r3_h3_outlier.jsonl", ("\n".join(json.dumps(r) for r in out_rows) + "\n").encode())
    assert "P06" in rep_out.failed_axioms
    assert rep_out.lerobot_kinematics["spike_count"] == 4


def test_codex_v310_round4_regressions() -> None:
    """Regression coverage for Codex Persona B Round 4 HIGH-1, HIGH-2, HIGH-3."""
    # R4 HIGH-1: Even-length median on [0,0,0,7,7,20] is 3.5 <= 2*pi (stays radian mode)
    base_seven = [0.0, 0.0, 0.0, 7.0, 7.0, 20.0]
    med_rows = [
        {
            "episode_index": 0,
            "frame_index": i,
            "timestamp": i / 30.0,
            "action": [base_seven[k] + (2.0 if (k == 3 and i == 5) else 0.0) for k in range(6)],
            "observation.state": base_seven,
        }
        for i in range(10)
    ]
    rep_med = audit_bytes("r4_h1_med.jsonl", ("\n".join(json.dumps(r) for r in med_rows) + "\n").encode())
    assert "P06" in rep_med.failed_axioms
    assert rep_med.lerobot_kinematics["spike_count"] == 2

    med_frz_rows = [
        {
            "episode_index": 0,
            "frame_index": i,
            "timestamp": i / 30.0,
            "action": [base_seven[k] + (0.1 * i if k == 3 else 0.0) for k in range(6)],
            "observation.state": base_seven,
        }
        for i in range(5)
    ]
    rep_mfrz = audit_bytes("r4_h1_frz.jsonl", ("\n".join(json.dumps(r) for r in med_frz_rows) + "\n").encode())
    assert "P11" in rep_mfrz.failed_axioms

    # R4 HIGH-2: frame_index gap splits two 1.0 values into two isolated 1-frame runs
    base_rad = [0.0, 0.0, 0.0, 4.0, 4.0, 2.0]
    gap_fidx = [0, 1, 2, 3, 4, 6, 7, 8, 9, 10]
    gap_vals = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    gap_rows = [
        {
            "episode_index": 0,
            "frame_index": gap_fidx[i],
            "timestamp": gap_fidx[i] / 30.0,
            "action": [gap_vals[i]] + base_rad[1:],
            "observation.state": base_rad,
        }
        for i in range(10)
    ]
    rep_gap = audit_bytes("r4_h2_gap.jsonl", ("\n".join(json.dumps(r) for r in gap_rows) + "\n").encode())
    assert rep_gap.lerobot_kinematics["gripper_dims"] == []
    assert "P06" in rep_gap.failed_axioms
    assert rep_gap.lerobot_kinematics["spike_count"] == 2

    # R4 HIGH-3: Isolated spike after an earlier held run must NOT be masked as a gripper
    later_iso = [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]
    later_rows = [
        {
            "episode_index": 0,
            "frame_index": i,
            "timestamp": i / 30.0,
            "action": [later_iso[i]] + base_rad[1:],
            "observation.state": base_rad,
        }
        for i in range(10)
    ]
    rep_later = audit_bytes("r4_h3_later.jsonl", ("\n".join(json.dumps(r) for r in later_rows) + "\n").encode())
    assert rep_later.lerobot_kinematics["gripper_dims"] == []
    assert "P06" in rep_later.failed_axioms
    assert rep_later.lerobot_kinematics["spike_count"] >= 2

    alt_vals = [0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0]
    alt_rows = [
        {
            "episode_index": 0,
            "frame_index": i,
            "timestamp": i / 30.0,
            "action": [alt_vals[i]] + base_rad[1:],
            "observation.state": base_rad,
        }
        for i in range(len(alt_vals))
    ]
    rep_alt = audit_bytes("r4_h3_alt.jsonl", ("\n".join(json.dumps(r) for r in alt_rows) + "\n").encode())
    assert rep_alt.lerobot_kinematics["gripper_dims"] == []
    assert "P11" in rep_alt.failed_axioms


def test_codex_v310_round5_canonical_gripper_regressions() -> None:
    """Regression coverage for Codex Persona B Round 5 HIGH-1 & MEDIUM-1."""
    # R5 HIGH-1: 6-DoF joint 0 holding [0,0,0,0,1,1,0,0,0,0] or [-1,-1,1,1,-1,-1,1,1] MUST fail P06
    base6 = [0.0] * 6
    hold_seq = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    rows_h1a = [
        {
            "episode_index": 0,
            "frame_index": i,
            "timestamp": i / 30.0,
            "action": [hold_seq[i]] + base6[1:],
            "observation.state": base6,
        }
        for i in range(len(hold_seq))
    ]
    rep_h1a = audit_bytes("r5_h1_6dof_hold.jsonl", ("\n".join(json.dumps(r) for r in rows_h1a) + "\n").encode())
    assert rep_h1a.lerobot_kinematics["gripper_dims"] == []
    assert "P06" in rep_h1a.failed_axioms
    assert rep_h1a.lerobot_kinematics["spike_count"] == 2

    alt2 = [-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0]
    rows_h1b = [
        {
            "episode_index": 0,
            "frame_index": i,
            "timestamp": i / 30.0,
            "action": [alt2[i]] + base6[1:],
            "observation.state": base6,
        }
        for i in range(len(alt2))
    ]
    rep_h1b = audit_bytes("r5_h1_6dof_2rad.jsonl", ("\n".join(json.dumps(r) for r in rows_h1b) + "\n").encode())
    assert rep_h1b.lerobot_kinematics["gripper_dims"] == []
    assert "P06" in rep_h1b.failed_axioms
    assert rep_h1b.lerobot_kinematics["spike_count"] == 2

    # R5 MEDIUM-1: Canonical 7-DoF gripper dim 6 detects [6] on full & leading-sliced window
    for name, seq in (
        ("full", [0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        ("sliced", [0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    ):
        rows_g = [
            {
                "episode_index": 0,
                "frame_index": i,
                "timestamp": i / 30.0,
                "action": [0.0] * 6 + [seq[i]],
                "observation.state": [0.0] * 7,
            }
            for i in range(len(seq))
        ]
        rep_g = audit_bytes(f"r5_m1_{name}.jsonl", ("\n".join(json.dumps(r) for r in rows_g) + "\n").encode())
        assert rep_g.lerobot_kinematics["gripper_dims"] == [6]
        assert rep_g.lerobot_kinematics["spike_count"] == 0
        assert rep_g.passed is True

    # Boundary and interior single-frame spikes on 7-DoF dim 6 MUST still be rejected
    for name, seq in (
        ("last_spike", [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
        ("interior_spike", [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]),
    ):
        rows_b = [
            {
                "episode_index": 0,
                "frame_index": i,
                "timestamp": i / 30.0,
                "action": [0.0] * 6 + [seq[i]],
                "observation.state": [0.0] * 7,
            }
            for i in range(len(seq))
        ]
        rep_b = audit_bytes(f"r5_d6_{name}.jsonl", ("\n".join(json.dumps(r) for r in rows_b) + "\n").encode())
        assert rep_b.lerobot_kinematics["gripper_dims"] == []
        assert "P06" in rep_b.failed_axioms


def test_codex_v310_round6_ragged_action_dim_regressions() -> None:
    """Regression coverage for Codex Persona B Round 6 HIGH-1 (ragged action dimensions)."""
    seq = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]

    # 7-DoF arm with spike on joint 5, final frame truncated to 6 dims
    rows_7_6 = [
        {
            "episode_index": 0,
            "frame_index": i,
            "timestamp": i / 30.0,
            "action": ([0.0] * 5 + [seq[i]] + ([] if i == 9 else [0.0])),
            "observation.state": [0.0] * (6 if i == 9 else 7),
        }
        for i in range(10)
    ]
    rep_76 = audit_bytes("r6_7to6_j5.jsonl", ("\n".join(json.dumps(r) for r in rows_7_6) + "\n").encode())
    assert rep_76.lerobot_kinematics["gripper_dims"] == []
    assert rep_76.lerobot_kinematics["dim_mismatch"] == 1
    assert rep_76.lerobot_kinematics["spike_count"] == 2
    assert "P06" in rep_76.failed_axioms

    # 14-DoF arm with spike on joints 7 and 12, final frame truncated to 6 dims
    for j in (7, 12):
        rows_14_6 = [
            {
                "episode_index": 0,
                "frame_index": i,
                "timestamp": i / 30.0,
                "action": ([0.0] * 6 if i == 9 else [seq[i] if k == j else 0.0 for k in range(14)]),
                "observation.state": [0.0] * (6 if i == 9 else 14),
            }
            for i in range(10)
        ]
        rep_146 = audit_bytes(f"r6_14to6_j{j}.jsonl", ("\n".join(json.dumps(r) for r in rows_14_6) + "\n").encode())
        assert rep_146.lerobot_kinematics["gripper_dims"] == []
        assert rep_146.lerobot_kinematics["dim_mismatch"] == 1
        assert rep_146.lerobot_kinematics["spike_count"] == 2
        assert "P06" in rep_146.failed_axioms

    # Zero-motion ragged 7-DoF -> 6-DoF MUST still fail closed on P06
    rows_zero_ragged = [
        {
            "episode_index": 0,
            "frame_index": i,
            "timestamp": i / 30.0,
            "action": [0.0] * (6 if i == 9 else 7),
            "observation.state": [0.0] * (6 if i == 9 else 7),
        }
        for i in range(10)
    ]
    rep_zr = audit_bytes("r6_zero_ragged.jsonl", ("\n".join(json.dumps(r) for r in rows_zero_ragged) + "\n").encode())
    assert rep_zr.lerobot_kinematics["dim_mismatch"] == 1
    assert "P06" in rep_zr.failed_axioms


def test_codex_v310_round7_empty_action_and_rounding_parity() -> None:
    """Regression coverage for Codex Persona B Round 7 HIGH-1 & MEDIUM-1."""
    # R7 HIGH-1: Explicit empty action: [] MUST fail closed on P06
    for n in (3, 10):
        rows_empty_last = [
            {
                "episode_index": 0,
                "frame_index": i,
                "timestamp": i / 30.0,
                "action": ([] if i == n - 1 else [0.0] * 7),
                "observation.state": [0.0] * 7,
            }
            for i in range(n)
        ]
        rep_e = audit_bytes(f"r7_empty_{n}.jsonl", ("\n".join(json.dumps(r) for r in rows_empty_last) + "\n").encode())
        assert rep_e.lerobot_kinematics["dim_mismatch"] == 1
        assert "P06" in rep_e.failed_axioms

    rows_all_empty = [
        {"episode_index": 0, "frame_index": i, "timestamp": i / 30.0, "action": [], "observation.state": [0.0] * 7}
        for i in range(3)
    ]
    rep_ae = audit_bytes("r7_all_empty.jsonl", ("\n".join(json.dumps(r) for r in rows_all_empty) + "\n").encode())
    assert rep_ae.lerobot_kinematics["dim_mismatch"] == 3
    assert "P06" in rep_ae.failed_axioms

    pulse_seq = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]
    rows_pulse_empty = [
        {
            "episode_index": 0,
            "frame_index": i,
            "timestamp": i / 30.0,
            "action": ([] if i == 9 else [0.0] * 6 + [pulse_seq[i]]),
            "observation.state": [0.0] * 7,
        }
        for i in range(10)
    ]
    rep_pe = audit_bytes("r7_pulse_empty.jsonl", ("\n".join(json.dumps(r) for r in rows_pulse_empty) + "\n").encode())
    assert rep_pe.lerobot_kinematics["dim_mismatch"] == 1
    assert rep_pe.lerobot_kinematics["gripper_dims"] == []
    assert "P06" in rep_pe.failed_axioms

    # R7 MEDIUM-1: Half-up IEEE-754 rounding matches Browser TS Math.floor(x*1000+0.5)/1000
    rnd_seq = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0005, 0.0, 0.0, 0.0, 0.0]
    rows_rnd = [
        {
            "episode_index": 0,
            "frame_index": i,
            "timestamp": i / 30.0,
            "action": [0.0] * 6 + [rnd_seq[i]],
            "observation.state": [0.0] * 7,
        }
        for i in range(10)
    ]
    rep_rnd = audit_bytes("r7_rounding.jsonl", ("\n".join(json.dumps(r) for r in rows_rnd) + "\n").encode())
    assert rep_rnd.lerobot_kinematics["gripper_dims"] == []
    assert rep_rnd.lerobot_kinematics["spike_count"] == 2
    assert "P06" in rep_rnd.failed_axioms


def test_codex_v310_round8_short_clip_sum_and_rounding_parity() -> None:
    """Regression coverage for Codex Persona B Round 8 HIGH-1, MEDIUM-1, LOW-1."""
    # R8 HIGH-1: Short 3/4/5-frame stationary clips with single +1.0 rad spike MUST fail P06
    for name, seq in (
        ("3f", [0.0, 1.0, 0.0]),
        ("4f", [0.0, 0.0, 1.0, 0.0]),
        ("5f", [0.0, 0.0, 1.0, 0.0, 0.0]),
    ):
        rows_s = [
            {
                "episode_index": 0,
                "frame_index": i,
                "timestamp": i / 30.0,
                "action": [0.0, 0.0, seq[i], 0.0, 0.0, 0.0, 0.0],
                "observation.state": [0.0] * 7,
            }
            for i in range(len(seq))
        ]
        rep_s = audit_bytes(f"r8_h1_{name}.jsonl", ("\n".join(json.dumps(r) for r in rows_s) + "\n").encode())
        assert rep_s.lerobot_kinematics["spike_count"] == 2
        assert "P06" in rep_s.failed_axioms

    # R8 MEDIUM-1: Sequential IEEE-754 summation matches JS V8 (0.75, not 0.7500000000000001)
    rows_m1 = [
        {
            "episode_index": 0,
            "frame_index": i,
            "timestamp": i / 30.0,
            "action": ([0.044, 0.508, 0.55, 0.0, 0.0, 0.0, 0.0] if i == 5 else [0.0] * 7),
            "observation.state": [0.0] * 7,
        }
        for i in range(10)
    ]
    rep_m1 = audit_bytes("r8_m1_exact_075.jsonl", ("\n".join(json.dumps(r) for r in rows_m1) + "\n").encode())
    assert rep_m1.lerobot_kinematics["max_step_l2"] == 0.75
    assert rep_m1.lerobot_kinematics["spike_count"] == 0
    assert rep_m1.passed is True

    # R8 LOW-1: Half-up display rounding matches Browser TS (0.03125 -> 0.0313)
    rows_l1 = [
        {
            "episode_index": 0,
            "frame_index": i,
            "timestamp": i / 30.0,
            "action": ([0.03125] + [0.0] * 6 if i == 1 else [0.0] * 7),
            "observation.state": [0.0] * 7,
        }
        for i in range(4)
    ]
    rep_l1 = audit_bytes("r8_l1_halfup.jsonl", ("\n".join(json.dumps(r) for r in rows_l1) + "\n").encode())
    assert rep_l1.lerobot_kinematics["max_step_l2"] == 0.0313

