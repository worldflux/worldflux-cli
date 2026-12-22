"""Unit & CLI integration tests for runtime/sim/teleop silent-failure checks (RT01-RT05), SS TR 130 & MCP."""

from __future__ import annotations

import json
from pathlib import Path

from worldflux_cli import audit_runtime_telemetry
from worldflux_cli.cli import main
from worldflux_cli.evaluator import POLICY_PROFILES, audit_bytes
from worldflux_cli.mcp_server import handle_mcp_message
from worldflux_cli.mod_gate import detect_silent_failures
from worldflux_cli.sim_check import parse_sim_artifact


def _write_jsonl(path: Path, frames: list[dict]) -> bytes:
    text = "\n".join(json.dumps(f) for f in frames) + "\n"
    path.write_text(text, encoding="utf-8")
    return text.encode("utf-8")


def test_rt01_downstream_clamp_masking_and_tracking_drift() -> None:
    clamped = [
        {
            "timestamp": round(i * 0.1, 2),
            "commanded_speed_mps": 1.8 if 2 <= i <= 6 else 0.5,
            "ego_speed_mps": 1.0 if 2 <= i <= 6 else 0.5,
        }
        for i in range(10)
    ]
    res = audit_runtime_telemetry(clamped, file_name="clamp.jsonl")
    rt01 = [f for f in res["findings"] if f["code"] == "RT01"]
    assert rt01 and rt01[0]["severity"] == "ERROR"
    assert rt01[0]["subtype"] == "DOWNSTREAM_CLAMP_MASKING"
    assert res["summary"]["clamp_window_count"] == 1

    # Sustained tracking lag without flat clamping -> WARN ACTUATOR_TRACKING_DRIFT
    drift = [
        {
            "timestamp": round(i * 0.1, 2),
            "commanded_speed_mps": 0.6 + 0.1 * i,
            "ego_speed_mps": 0.2 + 0.08 * i,
        }
        for i in range(10)
    ]
    res_d = audit_runtime_telemetry(drift, file_name="drift.jsonl")
    rt01_d = [f for f in res_d["findings"] if f["code"] == "RT01"]
    assert rt01_d and rt01_d[0]["severity"] == "WARN"
    assert rt01_d[0]["subtype"] == "ACTUATOR_TRACKING_DRIFT"


def test_rt02_stale_feedback_triage_and_recovery_jump() -> None:
    # 1. Sensor driver stall (advancing log_time, frozen header_stamp)
    stall = [
        {
            "timestamp": round(i * 0.1, 2),
            "header_stamp": 0.1 if 1 <= i <= 6 else round(i * 0.1, 2),
            "commanded_speed_mps": 1.2 if i == 7 else 0.4,
            "ego_speed_mps": 0.4,
        }
        for i in range(10)
    ]
    res_st = audit_runtime_telemetry(stall, file_name="stall.jsonl")
    subtypes_st = {f["subtype"] for f in res_st["findings"] if f["code"] == "RT02"}
    assert "SENSOR_DRIVER_STALL" in subtypes_st
    assert "STALE_FEEDBACK_JUMP" in subtypes_st

    # 2. DDS/transport drop + subscriber backpressure burst
    dds = []
    ts = 0.0
    dts = [0.1, 0.1, 0.5, 0.02, 0.02, 0.1, 0.1]
    for i, dt in enumerate(dts):
        ts += dt
        dds.append(
            {
                "timestamp": round(ts, 4),
                "seq": i + (2 if i >= 2 else 0),
                "commanded_speed_mps": 1.3 if i == 2 else 0.3,
                "ego_speed_mps": 0.3,
            }
        )
    res_dds = audit_runtime_telemetry(dds, file_name="dds.jsonl")
    subtypes_dds = {f["subtype"] for f in res_dds["findings"] if f["code"] == "RT02"}
    assert "DDS_OR_TRANSPORT_DROP" in subtypes_dds
    assert "SUBSCRIBER_BACKPRESSURE" in subtypes_dds
    assert "STALE_FEEDBACK_JUMP" in subtypes_dds


def test_rt03_physically_invalid_numerically_stable_states() -> None:
    urdf = parse_sim_artifact(
        text='<robot name="bot"><joint name="j0" type="revolute"><limit lower="-1.0" upper="1.0"/></joint></robot>',
        file_name="bot.urdf",
    )
    frames = [
        {
            "timestamp": 0.0,
            "ego_speed_mps": 0.2,
            "position": [0.0, 0.0, 0.0],
            "quaternion": [0.0, 0.0, 0.0, 1.0],
            "penetration_depth_m": 0.0,
            "action": [0.2],
        },
        {
            "timestamp": 0.1,
            "ego_speed_mps": 0.2,
            "position": [2.0, 0.0, 0.0],  # 20 m/s implied vs 0.2 reported -> teleport
            "quaternion": [0.0, 0.0, 0.0, 1.15],  # non-unit quaternion
            "penetration_depth_m": 0.08,  # interpenetration
            "action": [1.8],  # finite URDF breach
        },
    ]
    res = audit_runtime_telemetry(frames, file_name="sim.jsonl", urdf_artifact=urdf)
    rt03 = [f for f in res["findings"] if f["code"] == "RT03"]
    assert rt03 and rt03[0]["severity"] == "ERROR"
    m = rt03[0]["metrics"]
    assert m["non_unit_quaternion_count"] == 1
    assert m["kinematic_teleport_count"] == 1
    assert m["penetration_count"] == 1
    assert m["urdf_breach_count"] == 1


def test_rt04_teleop_false_alert_corroboration_and_snr() -> None:
    frames = []
    for i in range(18):
        row = {
            "timestamp": round(i * 0.1, 2),
            "ego_speed_mps": 0.4,
            "min_clearance_m": 2.0,
            "collision": False,
        }
        if i == 2:
            row["collision"] = True
            row["fault_alert"] = True
            row["alert_code"] = "impact"
        elif 9 <= i <= 16:
            row["fault_alert"] = True
            row["alert_code"] = "noisy_lidar"
        frames.append(row)

    res = audit_runtime_telemetry(frames, file_name="teleop.jsonl")
    s = res["summary"]
    assert s["total_alerts"] == 9
    assert s["confirmed_faults"] == 1
    assert s["false_alerts"] == 8
    assert s["false_alert_rate_pct"] > 85.0
    rt04 = [f for f in res["findings"] if f["code"] == "RT04"]
    assert rt04 and rt04[0]["severity"] == "WARN"
    classes = {ex["classification"] for ex in rt04[0]["examples"]}
    assert "CONFIRMED_PHYSICAL_FAULT" in classes
    assert "CHRONIC_NOISY_ALERT" in classes


def test_rt05_subsystem_whole_system_divergence(tmp_path: Path, capsys) -> None:
    whole = [
        {"timestamp": round(i * 0.1, 2), "action": [0.2, 0.2]}
        for i in range(8)
    ]
    sub = [
        {"timestamp": round(i * 0.1, 2), "action": [0.9 if i in (3, 4) else 0.2, 0.2]}
        for i in range(8)
    ]
    w_path = tmp_path / "whole.jsonl"
    s_path = tmp_path / "sub.jsonl"
    _write_jsonl(w_path, whole)
    _write_jsonl(s_path, sub)

    rc = main(["runtime-audit", str(w_path), "--subsystem", str(s_path), "--json", "--fail-on-issues"])
    assert rc == 1
    out = json.loads(capsys.readouterr().out)
    rt05 = [f for f in out["findings"] if f["code"] == "RT05"]
    assert rt05 and rt05[0]["severity"] == "ERROR"
    assert rt05[0]["metrics"]["peak_tick"] in (3, 4)


def test_mod_gate_surfaces_clamp_and_sim_signals(tmp_path: Path) -> None:
    frames = [
        {
            "timestamp": round(i * 0.1, 2),
            "commanded_speed_mps": 1.9 if 1 <= i <= 5 else 0.4,
            "ego_speed_mps": 0.9 if 1 <= i <= 5 else 0.4,
            "nearest_human_dist_m": 2.0,
            "collision": False,
            "quaternion": [0.0, 0.0, 0.0, 1.2 if i == 3 else 1.0],
        }
        for i in range(8)
    ]
    raw = _write_jsonl(tmp_path / "cand.jsonl", frames)
    rep = audit_bytes("cand.jsonl", raw)
    sf = detect_silent_failures(raw, rep, POLICY_PROFILES["warehouse-amr"])
    codes = {item.code for item in sf}
    assert "DOWNSTREAM_CLAMP_MASKING" in codes
    assert "PHYSICALLY_INVALID_SIM_STATE" in codes


def test_ss_tr_130_pack_pass_and_fail_on_rt01(tmp_path: Path, capsys) -> None:
    clean_frames = [
        {
            "timestamp": round(i * 0.1, 2),
            "commanded_speed_mps": 0.5,
            "ego_speed_mps": 0.5,
            "nearest_human_dist_m": 2.5,
            "min_clearance_m": 2.5,
            "corridor_width_cm": 200.0,
            "step_cm": 1.0,
            "drop_cm": 0.0,
            "jerk_mps3": 0.5,
            "friction_mu": 0.8,
            "zmp_x_m": 0.02,
            "support_radius_m": 0.2,
            "rgb_glare_active": False,
            "localization_error_m": 0.02,
            "collision": False,
            "safety_override_active": False,
            "abort_prob": 0.01,
            "unsigned_override": False,
        }
        for i in range(6)
    ]
    clean_p = tmp_path / "clean_tr130.jsonl"
    _write_jsonl(clean_p, clean_frames)
    rc_ok = main(["ss-tr-130", str(clean_p), "--format", "json"])
    assert rc_ok == 0
    out_ok = json.loads(capsys.readouterr().out)
    assert out_ok["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert "SS TR 130" in out_ok["markdown"]

    # Inject RT01 clamp masking -> Clause 6.1 fails
    bad_frames = [dict(f) for f in clean_frames]
    for i in range(1, 5):
        bad_frames[i]["commanded_speed_mps"] = 1.8
        bad_frames[i]["ego_speed_mps"] = 0.5
    bad_p = tmp_path / "bad_tr130.jsonl"
    _write_jsonl(bad_p, bad_frames)
    rc_bad = main(["ss-tr-130", str(bad_p), "--format", "json"])
    assert rc_bad == 2
    out_bad = json.loads(capsys.readouterr().out)
    assert out_bad["conformance_verdict"] == "TELEMETRY_PRECHECK_FAIL"
    assert out_bad["clauses"]["Domain 6.1 Clamping Transparency & Interlock Provenance (P09-P12 + RT01/RT02)"] == "FAIL"
    assert out_bad["input_sha256"]
    assert out_bad["pack_sha256"]

    # --format text MUST report FAIL (not PASS!) when RT01 blocks approval
    rc_txt = main(["ss-tr-130", str(bad_p), "--format", "text"])
    assert rc_txt == 2
    txt_out = capsys.readouterr().out
    assert "TELEMETRY_PRECHECK_FAIL" in txt_out
    assert "TELEMETRY_PRECHECK_PASS" not in txt_out

    # --urdf catches joint-limit breach in Domain 5.2
    urdf_p = tmp_path / "arm.urdf"
    urdf_p.write_text('<robot name="arm"><joint name="j0" type="revolute"><limit lower="-0.5" upper="0.5"/></joint></robot>', encoding="utf-8")
    urdf_bad = [dict(f, action=[1.2]) for f in clean_frames]
    ub_p = tmp_path / "urdf_bad.jsonl"
    _write_jsonl(ub_p, urdf_bad)
    rc_ub = main(["ss-tr-130", str(ub_p), "--urdf", str(urdf_p), "--format", "json"])
    assert rc_ub == 2
    out_ub = json.loads(capsys.readouterr().out)
    assert out_ub["clauses"]["Domain 5.2 Kinematic Stability & Physical Invariants (P04-P08 + RT03)"] == "FAIL"


def test_mcp_runtime_audit_and_curate_extensions(tmp_path: Path) -> None:
    p = tmp_path / "rollout.jsonl"
    _write_jsonl(
        p,
        [
            {"episode_index": 0, "frame_index": i, "timestamp": round(i * 0.1, 2), "action": [0.1 * i], "observation.state": [0.1 * i]}
            for i in range(6)
        ],
    )
    ra_res = handle_mcp_message(
        {
            "jsonrpc": "2.0",
            "id": 21,
            "method": "tools/call",
            "params": {"name": "worldflux_runtime_audit", "arguments": {"path": str(p)}},
        }
    )
    assert ra_res is not None and ra_res["result"]["isError"] is False
    assert "runtime_audit_sha256" in json.loads(ra_res["result"]["content"][0]["text"])

    cur_res = handle_mcp_message(
        {
            "jsonrpc": "2.0",
            "id": 22,
            "method": "tools/call",
            "params": {"name": "worldflux_curate", "arguments": {"path": str(p), "eval_episodes": "0", "check_video": False}},
        }
    )
    assert cur_res is not None and cur_res["result"]["isError"] is False
    cur_payload = json.loads(cur_res["result"]["content"][0]["text"])
    assert "dataset_checks" in cur_payload


def _mcap_rec(op: int, body: bytes) -> bytes:
    import struct
    return struct.pack("<BQ", op, len(body)) + body


def _mcap_str(s: str) -> bytes:
    import struct
    b = s.encode("utf-8")
    return struct.pack("<I", len(b)) + b


def _cdr_header(sec: int, nsec: int, frame_id: str = "odom") -> bytes:
    import struct
    fb = frame_id.encode("utf-8") + b"\x00"
    return struct.pack("<iII", sec, nsec, len(fb)) + fb


def _cdr_pad(buf: bytes, align: int) -> bytes:
    rem = len(buf) % align
    return buf + (b"\x00" * ((align - rem) % align))


def _build_mcap_with_msgs(schemas: list[tuple[int, str, str]], channels: list[tuple[int, int, str, str]], msgs: list[tuple[int, int, int, bytes]]) -> bytes:
    import struct
    magic = b"\x89MCAP0\r\n"
    parts = [magic, _mcap_rec(0x01, _mcap_str("ros2") + _mcap_str("worldflux"))]
    for sid, sname, senc in schemas:
        parts.append(_mcap_rec(0x03, struct.pack("<H", sid) + _mcap_str(sname) + _mcap_str(senc) + struct.pack("<I", 0)))
    for cid, sid, topic, enc in channels:
        parts.append(_mcap_rec(0x04, struct.pack("<HH", cid, sid) + _mcap_str(topic) + _mcap_str(enc) + struct.pack("<I", 0)))
    for cid, seq, ts_ns, payload in msgs:
        parts.append(_mcap_rec(0x05, struct.pack("<HIQQ", cid, seq, ts_ns, ts_ns) + payload))
    parts.append(_mcap_rec(0x0F, bytes(4)))
    parts.append(_mcap_rec(0x02, struct.pack("<QQI", 0, 0, 0)))
    parts.append(magic)
    return b"".join(parts)


def test_real_ros2_mcap_runtime_audit_and_jointstate_no_false_clamp(tmp_path: Path, capsys) -> None:
    import struct
    from worldflux_cli.mcap_parser import parse_container_bytes

    def _twist_cdr(vx: float) -> bytes:
        return b"\x00\x01\x00\x00" + struct.pack("<6d", vx, 0.0, 0.0, 0.0, 0.0, 0.0)

    def _odom_cdr(sec: int, x: float, qw: float, vx: float) -> bytes:
        body = _cdr_header(sec, 0)
        cb = b"base_link\x00"
        body = _cdr_pad(body, 4) + struct.pack("<I", len(cb)) + cb
        body = _cdr_pad(body, 8) + struct.pack("<7d", x, 0.0, 0.0, 0.0, 0.0, 0.0, qw)
        body = _cdr_pad(body, 8) + struct.pack("<36d", *([0.0] * 36))
        body = _cdr_pad(body, 8) + struct.pack("<6d", vx, 0.0, 0.0, 0.0, 0.0, 0.0)
        return b"\x00\x01\x00\x00" + body

    def _jointstate_cdr(sec: int, pos: float, vel: float) -> bytes:
        body = _cdr_header(sec, 0)
        jn = b"j0\x00"
        body = _cdr_pad(body, 4) + struct.pack("<II", 1, len(jn)) + jn
        body = _cdr_pad(body, 4) + struct.pack("<I", 1)
        body = _cdr_pad(body, 8) + struct.pack("<d", pos)
        body = _cdr_pad(body, 4) + struct.pack("<I", 1)
        body = _cdr_pad(body, 8) + struct.pack("<d", vel)
        body = _cdr_pad(body, 4) + struct.pack("<I", 0)
        return b"\x00\x01\x00\x00" + body

    msgs = []
    for i in range(6):
        ts_ns = (i + 1) * 100_000_000
        # /cmd_vel commands 1.8 m/s while /odom stays clamped at 0.8 m/s; odom header_stamp frozen at sec=1; teleport + bad quat at i==3
        msgs.append((1, i, ts_ns, _twist_cdr(1.8)))
        msgs.append((2, i, ts_ns, _odom_cdr(1, 5.0 if i == 3 else 0.05 * i, 1.2 if i == 3 else 1.0, 0.8)))
    mcap_bytes = _build_mcap_with_msgs(
        [(1, "geometry_msgs/msg/Twist", "ros2msg"), (2, "nav_msgs/msg/Odometry", "ros2msg")],
        [(1, 1, "/cmd_vel", "cdr"), (2, 2, "/odom", "cdr")],
        msgs,
    )
    mcap_p = tmp_path / "real_faults.mcap"
    mcap_p.write_bytes(mcap_bytes)
    rc = main(["runtime-audit", str(mcap_p), "--json", "--fail-on-issues"])
    assert rc == 1
    out = json.loads(capsys.readouterr().out)
    codes = {f["code"] for f in out["findings"]}
    assert {"RT01", "RT02", "RT03"}.issubset(codes)

    # Healthy stationary JointState (positions=[1.0], velocities=[0.0]) must NOT trigger RT01 clamp masking!
    js_msgs = [(1, i, (i + 1) * 100_000_000, _jointstate_cdr(i + 1, 1.0, 0.0)) for i in range(6)]
    js_bytes = _build_mcap_with_msgs(
        [(1, "sensor_msgs/msg/JointState", "ros2msg")],
        [(1, 1, "/joint_states", "cdr")],
        js_msgs,
    )
    parsed_js = parse_container_bytes(js_bytes)
    res_js = audit_runtime_telemetry(parsed_js.runtime_frames, file_name="js.mcap")
    assert not any(f["code"] == "RT01" for f in res_js["findings"])


def test_adversarial_edge_cases_security_and_perf() -> None:
    import io
    import time
    import pytest
    from worldflux_cli.mcp_server import serve_mcp_stdio
    from worldflux_cli.runtime_audit import _round_hu

    # 1. _round_hu with >= 1e24 must NOT raise decimal.InvalidOperation
    assert _round_hu(1e25, 4) == 1e25

    # 2. Reverse driving (signed cmd=-1.0 vs magnitude ego=+1.0) must NOT false-positive RT01
    rev = [{"timestamp": round(i * 0.1, 2), "cmd_vel": -1.0, "ego_speed_mps": 1.0} for i in range(6)]
    assert not any(f["code"] == "RT01" for f in audit_runtime_telemetry(rev, file_name="rev.jsonl")["findings"])

    # 3. 500 kg AMR normal 1 m/s^2 accel & REP-145 unset zero quaternion must NOT false-positive RT03
    amr = [
        {
            "timestamp": round(i * 0.1, 2),
            "mass_kg": 500.0,
            "ego_speed_mps": round(1.0 + 0.1 * i, 3),
            "quaternion": [0.0, 0.0, 0.0, 0.0],
            "orientation_covariance_0": -1.0,
        }
        for i in range(6)
    ]
    assert not any(f["code"] == "RT03" for f in audit_runtime_telemetry(amr, file_name="amr.jsonl")["findings"])

    # 4. String "false" must NOT trigger RT04 alert
    sf = [{"timestamp": round(i * 0.1, 2), "fault_alert": "false", "collision": "false"} for i in range(6)]
    assert audit_runtime_telemetry(sf, file_name="sf.jsonl")["summary"]["total_alerts"] == 0

    # 5. RT00 fail-closed when container had undecoded messages
    r00 = audit_runtime_telemetry(
        [{"timestamp": 0.0, "ego_speed_mps": 0.3}],
        file_name="partial.mcap",
        undecoded_message_count=2,
    )
    assert r00["passed"] is False and any(f["code"] == "RT00" for f in r00["findings"])

    # 6. RT05 O((N+M) log M) perf on 5,000 frames completes well under 1s
    big = [{"timestamp": round(i * 0.02, 4), "action": [0.1, 0.2]} for i in range(5000)]
    t0 = time.monotonic()
    r_big = audit_runtime_telemetry(big, file_name="big.jsonl", subsystem_frames=big, subsystem_name="sub.jsonl")
    assert (time.monotonic() - t0) < 1.0
    assert r_big["passed"] is True

    # 7. sim_check XML DTD rejection & MJCF NaN gain & inverted limits
    with pytest.raises(ValueError, match="DTD/ENTITY"):
        parse_sim_artifact(text='<!DOCTYPE x [<!ENTITY a "b">]><robot name="r"/>', file_name="bad.urdf")
    from worldflux_cli.sim_check import check_sim_to_real_configs
    mj = parse_sim_artifact(
        text='<mujoco><option timestep="0.002"/><actuator><position joint="j0" kp="nan" kv="1.0"/></actuator><worldbody><body name="b"><joint name="j0" range="2.0 1.0"/></body></worldbody></mujoco>',
        file_name="bad.xml",
    )
    chk = check_sim_to_real_configs(mj)
    assert not chk["passed"] and any(f["code"] == "SR03" for f in chk["findings"])

    # 8. MCP server invalid/negative/oversized Content-Length rejected cleanly
    out_buf = io.BytesIO()
    serve_mcp_stdio(io.BytesIO(b"Content-Length: abc\r\n\r\n{}"), out_buf)
    assert b"-32600" in out_buf.getvalue()
    out_buf2 = io.BytesIO()
    serve_mcp_stdio(io.BytesIO(b"Content-Length: 999999999\r\n\r\n"), out_buf2)
    assert b"-32600" in out_buf2.getvalue()


def test_mod_gate_round_trip_with_rt01_and_severity_escalation(tmp_path: Path) -> None:
    from worldflux_cli.mod_gate import evaluate_substantial_modification, verify_mod_gate_receipt

    base_frames = [
        {"timestamp": round(i * 0.1, 2), "commanded_speed_mps": 0.5, "ego_speed_mps": 0.5, "nearest_human_dist_m": 2.0, "collision": False}
        for i in range(6)
    ]
    cand_frames = [
        {"timestamp": round(i * 0.1, 2), "commanded_speed_mps": 1.8 if 1 <= i <= 4 else 0.5, "ego_speed_mps": 0.5, "nearest_human_dist_m": 2.0, "collision": False}
        for i in range(6)
    ]
    b_raw = _write_jsonl(tmp_path / "base.jsonl", base_frames)
    c_raw = _write_jsonl(tmp_path / "cand.jsonl", cand_frames)
    rep = evaluate_substantial_modification(
        b_raw,
        c_raw,
        "base.jsonl",
        "cand.jsonl",
        POLICY_PROFILES["warehouse-amr"],
    )
    assert "DOWNSTREAM_CLAMP_MASKING" in rep.new_silent_failures
    verify_res = verify_mod_gate_receipt(rep.to_dict())
    assert verify_res["verified"] is True
