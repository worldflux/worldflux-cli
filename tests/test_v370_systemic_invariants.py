"""Meta-invariant contract tests for WorldFlux CLI v3.7.0 systemic hardening."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys

import pytest

from worldflux_cli import cli, cli_parser
from worldflux_cli.evaluator import (
    _audit_lerobot_kinematics,
    audit_bytes,
    diff_reports,
)
from worldflux_cli.mcap_integrity import (
    MCAP_MAGIC,
    OP_CHANNEL,
    OP_DATA_END,
    OP_FOOTER,
    OP_HEADER,
    OP_MESSAGE,
    OP_SCHEMA,
)
from worldflux_cli.protobuf_schema_decoder import decode_protobuf_with_schema, parse_protobuf_schema
from worldflux_cli.ros2_schema_cdr import decode_ros2_cdr_with_schema, parse_embedded_ros2_schema


def _lp_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<I", len(b)) + b


def _lp_bytes(b: bytes) -> bytes:
    return struct.pack("<I", len(b)) + b


def _mcap_rec(op: int, body: bytes) -> bytes:
    return bytes([op]) + struct.pack("<Q", len(body)) + body


def _build_mcap_with_schema(
    schema_name: str,
    schema_enc: str,
    schema_data: bytes,
    msg_enc: str,
    topic: str,
    payloads: list[tuple[int, bytes]],
) -> bytes:
    hdr = _mcap_rec(OP_HEADER, _lp_str("ros2") + _lp_str("test"))
    sch = _mcap_rec(OP_SCHEMA, struct.pack("<H", 1) + _lp_str(schema_name) + _lp_str(schema_enc) + _lp_bytes(schema_data))
    chn = _mcap_rec(OP_CHANNEL, struct.pack("<HH", 1, 1) + _lp_str(topic) + _lp_str(msg_enc) + struct.pack("<I", 0))
    msgs = b"".join(
        _mcap_rec(OP_MESSAGE, struct.pack("<HIQQ", 1, i, ts, ts) + p)
        for i, (ts, p) in enumerate(payloads)
    )
    data_end = _mcap_rec(OP_DATA_END, struct.pack("<I", 0))
    ftr = _mcap_rec(OP_FOOTER, struct.pack("<QQI", 0, 0, 0))
    return MCAP_MAGIC + hdr + sch + chn + msgs + data_end + ftr + MCAP_MAGIC


def _cdr_str(s: str) -> bytes:
    b = s.encode("utf-8") + b"\x00"
    return struct.pack("<I", len(b)) + b


def test_universal_format_json_flag_across_audit_subcommands() -> None:
    parser = cli_parser.build_parser_from_cli(cli)
    sub = next(a for a in parser._actions if a.dest == "command" or hasattr(a, "_name_parser_map"))
    names = sub._name_parser_map
    required_cmds = (
        "audit",
        "inspect",
        "inspect-onnx",
        "check-onnx-budget",
        "diff",
        "batch",
        "sanitize",
        "curate",
        "runtime-audit",
        "chunk-audit",
        "sim-check",
        "check-input",
        "mod-gate",
    )
    for cmd in required_cmds:
        assert cmd in names, f"missing command {cmd}"
        opts = {opt for act in names[cmd]._actions for opt in act.option_strings}
        assert "--format" in opts, f"{cmd} missing --format"


def test_ros2_schema_cdr_custom_msg_nan_pii_and_fail_closed() -> None:
    schema_txt = (
        "std_msgs/Header header\n"
        "float32[] pressures\n"
        "string note\n"
        "string operator_email\n"
        "================================================================================\n"
        "MSG: std_msgs/Header\n"
        "builtin_interfaces/Time stamp\n"
        "string frame_id\n"
        "================================================================================\n"
        "MSG: builtin_interfaces/Time\n"
        "int32 sec\n"
        "uint32 nanosec\n"
    ).encode("utf-8")
    parsed = parse_embedded_ros2_schema("vendor_pkg/msg/TactileArray", "ros2msg", schema_txt)
    assert parsed is not None

    body = bytearray()
    body += struct.pack("<iI", 10, 500_000_000)
    body += _cdr_str("hand_frame")
    while len(body) % 4:
        body += b"\x00"
    body += struct.pack("<Ifff", 3, 1.0, float("nan"), 2.5)
    body += _cdr_str("contact alice@example.com")
    while len(body) % 4:
        body += b"\x00"
    body += _cdr_str("bob@corp.com")
    msg = b"\x00\x01\x00\x00" + bytes(body)

    res = decode_ros2_cdr_with_schema(parsed, msg, 10_500_000_000, topic="/hand/tactile")
    assert res is not None
    frame, nf, pii = res
    assert nf == 1
    assert pii >= 2  # scrubbed email + dropped operator_email field
    assert frame["header_stamp"] == pytest.approx(10.5)

    # Truncated CDR fails closed.
    assert decode_ros2_cdr_with_schema(parsed, msg[:-3], 10_500_000_000) is None
    # Non-zero trailing garbage fails closed.
    assert decode_ros2_cdr_with_schema(parsed, msg + b"\x01", 10_500_000_000) is None
    # Cyclic schema fails closed.
    cyc = b"pkg/Node next\n"
    ps_cyc = parse_embedded_ros2_schema("pkg/Node", "ros2msg", cyc)
    assert ps_cyc is not None
    assert decode_ros2_cdr_with_schema(ps_cyc, b"\x00\x01\x00\x00", 0) is None
    # Oversized schema rejected.
    assert parse_embedded_ros2_schema("pkg/Big", "ros2msg", b"float32 x\n" * 40000) is None


def test_ros2_idl_typedef_and_fixed_array() -> None:
    idl = b"""
    module custom_pkg {
      module msg {
        typedef float float__3[3];
        struct Sensor {
          float__3 accel;
          sequence<double, 8> vals;
        };
      };
    };
    """
    parsed = parse_embedded_ros2_schema("custom_pkg/msg/Sensor", "ros2idl", idl)
    assert parsed is not None
    body = bytearray(struct.pack("<fff", 1.0, 2.0, 3.0))
    body += struct.pack("<I", 2)
    while len(body) % 8:
        body += b"\x00"
    body += struct.pack("<dd", 4.0, 5.0)
    res = decode_ros2_cdr_with_schema(parsed, b"\x00\x01\x00\x00" + bytes(body), 123456)
    assert res is not None
    assert res[1] == 0


def _pb_varint(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _pb_ld(field: int, payload: bytes) -> bytes:
    return _pb_varint((field << 3) | 2) + _pb_varint(len(payload)) + payload


def _pb_f(field: int, name: str, num: int, ftype: int, label: int = 1, type_name: str = "") -> bytes:
    b = _pb_ld(1, name.encode()) + _pb_varint((3 << 3) | 0) + _pb_varint(num)
    b += _pb_varint((4 << 3) | 0) + _pb_varint(label)
    b += _pb_varint((5 << 3) | 0) + _pb_varint(ftype)
    if type_name:
        b += _pb_ld(6, type_name.encode())
    return _pb_ld(2, b)


def test_protobuf_schema_decoder_jointstate_packed_nan_and_fail_closed() -> None:
    msg_desc = (
        _pb_ld(1, b"JointState")
        + _pb_f(2, "joint_names", 1, 9, label=3)
        + _pb_f(2, "joint_positions", 2, 1, label=3)
        + _pb_f(2, "raw_video", 3, 12, label=1)
    )
    file_desc = _pb_ld(2, b"vendor.proto") + _pb_ld(4, msg_desc)
    fds = _pb_ld(1, file_desc)
    ps = parse_protobuf_schema("vendor.proto.JointState", fds)
    assert ps is not None

    packed = struct.pack("<dd", 0.1, float("nan"))
    payload = _pb_ld(1, b"j0") + _pb_ld(1, b"j1") + _pb_ld(2, packed) + _pb_ld(3, b"\xde\xad\xbe\xef" * 8)
    res = decode_protobuf_with_schema(ps, payload, 1_000_000_000, topic="/robot/js")
    assert res is not None
    frame, nf, _pii = res
    assert nf == 1
    assert len(frame["action"]) == 2
    assert math.isnan(frame["action"][1])
    assert frame["omitted_bytes"] == 32
    # Reject deprecated proto2 group wire type (3).
    assert decode_protobuf_with_schema(ps, b"\x0b", 0) is None


def _run_kin_in_subprocess(rows: list[dict], *, disable_native: bool) -> tuple[bool, bool, dict]:
    env = os.environ.copy()
    if disable_native:
        env["WORLDFLUX_DISABLE_NATIVE"] = "1"
        env.pop("WORLDFLUX_REQUIRE_NATIVE", None)
    else:
        env.pop("WORLDFLUX_DISABLE_NATIVE", None)
        if os.environ.get("WORLDFLUX_REQUIRE_NATIVE") == "1":
            env["WORLDFLUX_REQUIRE_NATIVE"] = "1"
        else:
            env.pop("WORLDFLUX_REQUIRE_NATIVE", None)
    code = """
import json, sys
from worldflux_cli import _native
from worldflux_cli.evaluator import _audit_lerobot_kinematics
orig = _native.lerobot_kinematics_json
obs = {"adopted": False, "val": None}
req = ("median_step_l2", "sign_reversal_rate", "bang_bang_detected", "unit_basis_norm_step")
def spy(*a, **kw):
    r = orig(*a, **kw)
    obs["adopted"] = isinstance(r, dict) and all(k in r for k in req)
    obs["val"] = r
    return r
_native.lerobot_kinematics_json = spy
rows = json.loads(sys.stdin.read())
kin = _audit_lerobot_kinematics(rows)
print(json.dumps({"native": _native.is_native_available(), "adopted": obs["adopted"], "native_res": obs["val"], "kin": kin}))
"""
    proc = subprocess.run([sys.executable, "-c", code], input=json.dumps(rows), capture_output=True, text=True, env=env, check=True)
    obj = json.loads(proc.stdout)
    return bool(obj["native"]), bool(obj["adopted"]), obj["kin"]


def test_bang_bang_detection_native_and_fallback_parity() -> None:
    # Mimics normalized [-1, 1] bang-bang control oscillation (like xarm_lift_medium).
    rows = []
    for i in range(60):
        sign = 1.0 if (i % 2 == 0) else -1.0
        rows.append({
            "episode_index": 0,
            "frame_index": i,
            "timestamp": i / 15.0,
            "action": [sign, -sign, sign * 0.9, -sign * 0.9],
            "observation.state": [0.0, 0.0, 0.0, 0.0],
        })
    nat_py, adopt_py, kin_py = _run_kin_in_subprocess(rows, disable_native=True)
    nat_rs, adopt_rs, kin_nat = _run_kin_in_subprocess(rows, disable_native=False)
    assert nat_py is False and adopt_py is False
    has_native = (os.environ.get("WORLDFLUX_REQUIRE_NATIVE") == "1") or nat_rs
    if has_native:
        assert nat_rs is True and adopt_rs is True

    assert kin_py["bang_bang_detected"] is True
    assert kin_py["unit_basis"] == "NORMALIZED_OR_DELTA"
    assert kin_py["median_step_l2"] > 1.0
    assert kin_py["sign_reversal_rate"] >= 0.9
    for key in ("spike_count", "max_step_l2", "median_step_l2", "sign_reversal_rate", "bang_bang_detected", "unit_basis", "p99_arm_jerk_rad_s3"):
        assert kin_py[key] == kin_nat[key], f"parity mismatch on {key}: py={kin_py[key]} nat={kin_nat[key]}"

    # M02 regression: unrounded median_step_l2=0.39997 must match unit_basis across Rust & Python.
    m02_rows = [
        {"episode_index": 0, "frame_index": i, "timestamp": i / 30.0, "action": [0.0 if i % 2 == 0 else 0.39997], "observation.state": [0.0]}
        for i in range(34)
    ]
    _, m02_adopt_py, m02_py = _run_kin_in_subprocess(m02_rows, disable_native=True)
    _, m02_adopt_rs, m02_nat = _run_kin_in_subprocess(m02_rows, disable_native=False)
    assert m02_adopt_py is False
    if has_native:
        assert m02_adopt_rs is True
    assert m02_py["unit_basis"] == m02_nat["unit_basis"] == "UNSPECIFIED_SI_ASSUMED"

    # M03 regression: zero-transition (gapped frame_index) retains full schema keys AND uses native directly.
    gap_rows = [
        {"episode_index": 0, "frame_index": i * 2, "timestamp": i / 30.0, "action": [0.1 * i, 0.2 * i], "observation.state": [0.0, 0.0]}
        for i in range(34)
    ]
    nat_gap_py, gap_adopt_py, gap_py = _run_kin_in_subprocess(gap_rows, disable_native=True)
    nat_gap_rs, gap_adopt_rs, gap_nat = _run_kin_in_subprocess(gap_rows, disable_native=False)
    assert nat_gap_py is False and gap_adopt_py is False
    if has_native:
        assert nat_gap_rs is True and gap_adopt_rs is True
    for k in ("median_step_l2", "sign_reversal_rate", "bang_bang_detected", "unit_basis"):
        assert k in gap_py and k in gap_nat
        assert gap_py[k] == gap_nat[k]

    # B01 regression: canceling dot-product across Rust sequential sum and Python 3.12.
    b01_rows = []
    for i in range(34):
        if i % 3 == 0:
            act = [0.0, 0.0, 0.0]
        elif i % 3 == 1:
            act = [1.0, 1e-16, 1.0]
        else:
            act = [0.0, 1e-16 + 1e-16, 2.0]
        b01_rows.append({"episode_index": 0, "frame_index": i, "timestamp": i / 30.0, "action": act, "observation.state": [0.0, 0.0, 0.0]})
    _, _, b01_py = _run_kin_in_subprocess(b01_rows, disable_native=True)
    _, b01_adopt_rs, b01_nat = _run_kin_in_subprocess(b01_rows, disable_native=False)
    if has_native:
        assert b01_adopt_rs is True
    for k in ("sign_reversal_rate", "bang_bang_detected", "unit_basis"):
        assert b01_py[k] == b01_nat[k], f"B01 parity mismatch on {k}: py={b01_py[k]} nat={b01_nat[k]}"

    # P06 MUST fail on bang-bang oscillation even when spike_count == 0.
    jsonl_bytes = ("\n".join(json.dumps(r) for r in rows) + "\n").encode("utf-8")
    rep = audit_bytes("bangbang.jsonl", jsonl_bytes)
    p06 = next(a for a in rep.axioms if a.code == "P06")
    assert p06.status == "FAIL"
    assert "bang_bang=True" in p06.metric


def test_incomplete_native_kinematics_falls_back_cleanly(monkeypatch) -> None:
    from worldflux_cli import _native

    # First verify native output values are ACTUALLY adopted into the returned dict (R4-L01).
    rows = [
        {"episode_index": 0, "frame_index": i, "timestamp": i / 30.0, "action": [0.02 * i], "observation.state": [0.0]}
        for i in range(36)
    ]
    marker_res = {
        "transitions_compared": 35,
        "spike_count": 7,
        "max_step_l2": 3.333,
        "median_step_l2": 0.777,
        "sign_reversal_rate": 0.666,
        "bang_bang_detected": True,
        "unit_basis_norm_step": True,
        "stale_runs": 2,
        "state_pairs": 35,
        "max_pos_err_rad": 0.123,
        "p99_arm_jerk_rad_s3": 12345.6789,
        "duplicate_frame_pct": 0.0,
        "flagged_steps": [],
        "step_series": [],
    }
    monkeypatch.setattr(_native, "lerobot_kinematics_json", lambda *a, **kw: marker_res)
    adopted = _audit_lerobot_kinematics(rows)
    if _native.is_native_available():
        assert adopted["p99_arm_jerk_rad_s3"] == 12345.6789
        assert adopted["median_step_l2"] == 0.777
        assert adopted["sign_reversal_rate"] == 0.666
        assert adopted["bang_bang_detected"] is True
        assert adopted["unit_basis"] == "NORMALIZED_OR_DELTA"
    else:
        assert adopted["p99_arm_jerk_rad_s3"] != 12345.6789

    # Now verify incomplete native response falls back cleanly to Python.
    monkeypatch.setattr(_native, "lerobot_kinematics_json", lambda *a, **kw: {"transitions_compared": 10})
    res = _audit_lerobot_kinematics(rows)
    for req_k in ("median_step_l2", "sign_reversal_rate", "bang_bang_detected", "unit_basis"):
        assert req_k in res
    assert res["p99_arm_jerk_rad_s3"] != 12345.6789


def test_diff_partial_coverage_never_claims_unconditional_clean() -> None:
    # Build two MCAPs containing a JointState channel + an undecoded schema-less custom channel.
    js_schema = b"std_msgs/Header header\nstring[] name\nfloat64[] position\nfloat64[] velocity\nfloat64[] effort\n" \
                b"===\nMSG: std_msgs/Header\nbuiltin_interfaces/Time stamp\nstring frame_id\n" \
                b"===\nMSG: builtin_interfaces/Time\nint32 sec\nuint32 nanosec\n"
    hdr = _mcap_rec(OP_HEADER, _lp_str("ros2") + _lp_str("test"))
    sch_js = _mcap_rec(OP_SCHEMA, struct.pack("<H", 1) + _lp_str("sensor_msgs/msg/JointState") + _lp_str("ros2msg") + _lp_bytes(js_schema))
    sch_unk = _mcap_rec(OP_SCHEMA, struct.pack("<H", 2) + _lp_str("mystery/Raw") + _lp_str("custom_bin") + _lp_bytes(b""))
    chn_js = _mcap_rec(OP_CHANNEL, struct.pack("<HH", 1, 1) + _lp_str("/joint_states") + _lp_str("cdr") + struct.pack("<I", 0))
    chn_unk = _mcap_rec(OP_CHANNEL, struct.pack("<HH", 2, 2) + _lp_str("/mystery") + _lp_str("custom_bin") + struct.pack("<I", 0))
    msgs = bytearray()
    for i in range(10):
        ts = i * 50_000_000
        js_body = bytearray(struct.pack("<iI", i // 20, ts % 1_000_000_000) + _cdr_str("base"))
        while len(js_body) % 4:
            js_body += b"\x00"
        js_body += struct.pack("<I", 1) + _cdr_str("j0")
        while len(js_body) % 8:
            js_body += b"\x00"
        js_body += struct.pack("<Id", 1, 0.1 * i)
        js_body += struct.pack("<I", 0)
        js_body += struct.pack("<I", 0)
        msgs += _mcap_rec(OP_MESSAGE, struct.pack("<HIQQ", 1, i, ts, ts) + b"\x00\x01\x00\x00" + bytes(js_body))
    msgs += _mcap_rec(OP_MESSAGE, struct.pack("<HIQQ", 2, 0, 0, 0) + b"\x01\x02\x03")
    data_end = _mcap_rec(OP_DATA_END, struct.pack("<I", 0))
    ftr = _mcap_rec(OP_FOOTER, struct.pack("<QQI", 0, 0, 0))
    raw = MCAP_MAGIC + hdr + sch_js + sch_unk + chn_js + chn_unk + bytes(msgs) + data_end + ftr + MCAP_MAGIC

    base = audit_bytes("a.mcap", raw)
    cand = audit_bytes("b.mcap", raw)
    assert base.undecoded_message_count == 1
    # Without assume_comparable, undecoded baseline still blocks.
    d_strict = diff_reports(base, cand, assume_comparable=False)
    assert d_strict.verdict == "INCOMPARABLE"
    # With assume_comparable, partial comparison proceeds WITHOUT claiming unconditional CLEAN.
    d_part = diff_reports(base, cand, assume_comparable=True)
    assert d_part.comparability is not None
    assert d_part.comparability.coverage_grade == "PARTIAL_COVERAGE"
    assert d_part.verdict == "PARTIAL_CLEAN_INCOMPLETE_COVERAGE"


def test_onnx_budget_immutable_provenance_and_curate_findings(tmp_path: Path) -> None:
    # Build minimal valid ONNX ModelProto with initializer also listed in graph.input.
    def _vint(n: int) -> bytes:
        out = bytearray()
        while True:
            b = n & 0x7F
            n >>= 7
            out.append(b | (0x80 if n else 0))
            if not n:
                return bytes(out)

    def _f2(f: int, b: bytes) -> bytes:
        return _vint((f << 3) | 2) + _vint(len(b)) + b

    def _f0(f: int, v: int) -> bytes:
        return _vint((f << 3) | 0) + _vint(v)

    shape = _f2(1, _f0(1, 1)) + _f2(1, _f0(1, 4))
    tt = _f0(1, 1) + _f2(2, shape)
    vi_x = _f2(1, b"x") + _f2(2, _f2(1, tt))
    vi_w = _f2(1, b"w") + _f2(2, _f2(1, tt))
    init_w = _f0(1, 1) + _f0(1, 4) + _f0(2, 1) + _f2(8, b"w") + _f2(9, struct.pack("<4f", 1.0, 2.0, 3.0, 4.0))
    node = _f2(1, b"x") + _f2(1, b"w") + _f2(2, b"y") + _f2(4, b"Add")
    graph = _f2(1, node) + _f2(2, b"g") + _f2(5, init_w) + _f2(11, vi_x) + _f2(11, vi_w) + _f2(12, vi_x)
    opset = _f0(2, 13)
    model = _f0(1, 7) + _f2(7, graph) + _f2(8, opset)
    onnx_path = tmp_path / "mini.onnx"
    onnx_path.write_bytes(model)

    stat = cli._estimate_onnx_latency(onnx_path, "x86-cpu", 50)
    assert stat["estimator_model"] == "roofline-macs-v3"
    assert stat["static_estimate_ms"] == stat["estimated_ms"] == stat["effective_ms"]
    assert stat["verdict_basis"] == "STATIC_HEURISTIC_ONLY"
    assert stat["initializers_in_graph_inputs_count"] == 1

    # Curate FAIL dataset must have non-empty top-level findings & verdict_reasons.
    bad_rows = [
        {"episode_index": 0, "frame_index": i, "timestamp": i / 30.0, "action": [0.0, 0.0], "observation.state": [0.0, 0.0]}
        for i in range(20)
    ]
    bad_rows[5]["action"] = [float("nan"), 0.0]
    bad_jsonl = tmp_path / "bad_curate.jsonl"
    bad_jsonl.write_text("\n".join(json.dumps(r) for r in bad_rows) + "\n")
    wflux_path = Path(sys.executable).parent / "wflux"
    wflux_cmd = [str(wflux_path)] if wflux_path.exists() else [sys.executable, "-m", "worldflux_cli.cli"]
    proc = subprocess.run(
        [*wflux_cmd, "curate", str(bad_jsonl), "--format", "json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    cur = json.loads(proc.stdout)
    assert cur["verdict"] != "PASS"
    assert len(cur["findings"]) >= 1
    assert len(cur["verdict_reasons"]) >= 1


def test_mcp_all_10_tools_and_valid_check_input_and_perturb(tmp_path: Path) -> None:
    # Build a tiny valid MCAP with JointState for check-input + MCP checks.
    js_schema = b"std_msgs/Header header\nstring[] name\nfloat64[] position\nfloat64[] velocity\nfloat64[] effort\n" \
                b"===\nMSG: std_msgs/Header\nbuiltin_interfaces/Time stamp\nstring frame_id\n" \
                b"===\nMSG: builtin_interfaces/Time\nint32 sec\nuint32 nanosec\n"
    payloads = []
    for i in range(10):
        ts = 1_000_000_000 + i * 50_000_000
        js_body = bytearray(struct.pack("<iI", ts // 1_000_000_000, ts % 1_000_000_000) + _cdr_str("base"))
        while len(js_body) % 4:
            js_body += b"\x00"
        js_body += struct.pack("<I", 1) + _cdr_str("j0")
        while len(js_body) % 8:
            js_body += b"\x00"
        js_body += struct.pack("<IdII", 1, 0.05 * i, 0, 0)
        payloads.append((ts, b"\x00\x01\x00\x00" + bytes(js_body)))
    mcap_p = tmp_path / "valid.mcap"
    mcap_p.write_bytes(_build_mcap_with_schema("sensor_msgs/msg/JointState", "ros2msg", js_schema, "cdr", "/joint_states", payloads))

    contract_p = tmp_path / "contract.json"
    contract_p.write_text(json.dumps({
        "schemaVersion": "wf-mcap-input-contract-v1",
        "required": {
            "/joint_states": {
                "schema": "sensor_msgs/msg/JointState",
                "encoding": "cdr",
                "clock": "log_time",
                "min_messages": 5,
                "min_rate_hz": 10,
                "max_gap_ms": 100,
            }
        },
        "optional": {},
    }))
    wflux_path = Path(sys.executable).parent / "wflux"
    wflux_cmd = [str(wflux_path)] if wflux_path.exists() else [sys.executable, "-m", "worldflux_cli.cli"]
    ci_proc = subprocess.run(
        [*wflux_cmd, "check-input", str(mcap_p), "--contract", str(contract_p), "--format", "json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ci_proc.returncode == 0, ci_proc.stdout + ci_proc.stderr
    assert json.loads(ci_proc.stdout)["status"] == "PASS"

    # All 4 valid --perturb options must succeed on a sample rollout.
    sample_p = tmp_path / "sample.jsonl"
    subprocess.run([*wflux_cmd, "sample", "--out", str(sample_p)], check=True, capture_output=True)
    for pt in ("blind-corner", "wet-floor", "sun-glare", "stale-lag"):
        p_pt = subprocess.run(
            [*wflux_cmd, "inspect", str(sample_p), "--perturb", pt, "--format", "json"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert p_pt.returncode == 0, f"--perturb {pt} failed: {p_pt.stderr}"

    # Build minimal JSONL, ONNX, and sim XML fixtures so ALL 10/10 MCP tools are exercised.
    lr_p = tmp_path / "lr.jsonl"
    lr_rows = [
        {"episode_index": 0, "frame_index": i, "timestamp": i / 30.0, "action": [0.1 * i, 0.05 * i], "observation.state": [0.1 * i, 0.05 * i]}
        for i in range(20)
    ]
    lr_p.write_text("\n".join(json.dumps(r) for r in lr_rows) + "\n")
    sim_xml = tmp_path / "bot.xml"
    sim_xml.write_text('<mujoco model="b"><actuator><position name="j0" joint="j0"/></actuator></mujoco>')
    target_cfg = tmp_path / "target.json"
    target_cfg.write_text(json.dumps({"joint_names": ["j0"]}))

    def _vint(n: int) -> bytes:
        out = bytearray()
        while True:
            b = n & 0x7F
            n >>= 7
            out.append(b | (0x80 if n else 0))
            if not n:
                return bytes(out)

    def _f2(f: int, b: bytes) -> bytes:
        return _vint((f << 3) | 2) + _vint(len(b)) + b

    def _f0(f: int, v: int) -> bytes:
        return _vint((f << 3) | 0) + _vint(v)

    shape = _f2(1, _f0(1, 1)) + _f2(1, _f0(1, 2))
    tt = _f0(1, 1) + _f2(2, shape)
    vi_x = _f2(1, b"x") + _f2(2, _f2(1, tt))
    init_w = _f0(1, 1) + _f0(1, 2) + _f0(2, 1) + _f2(8, b"w") + _f2(9, struct.pack("<2f", 1.0, 2.0))
    graph = _f2(1, _f2(1, b"x") + _f2(1, b"w") + _f2(2, b"y") + _f2(4, b"Add")) + _f2(2, b"g") + _f2(5, init_w) + _f2(11, vi_x) + _f2(12, vi_x)
    mini_onnx = tmp_path / "mcp_mini.onnx"
    mini_onnx.write_bytes(_f0(1, 7) + _f2(7, graph) + _f2(8, _f0(2, 13)))

    mcp_calls = [
        ("worldflux_audit", {"path": str(sample_p)}),
        ("worldflux_diff", {"baseline_path": str(sample_p), "candidate_path": str(sample_p)}),
        ("worldflux_curate", {"path": str(lr_p)}),
        ("worldflux_chunk_audit", {"path": str(lr_p)}),
        ("worldflux_sim_check", {"sim_config_path": str(sim_xml), "target_path": str(target_cfg)}),
        ("worldflux_runtime_audit", {"path": str(mcap_p)}),
        ("worldflux_inspect_onnx", {"model_path": str(mini_onnx)}),
        ("worldflux_mod_gate", {"baseline_path": str(sample_p), "candidate_path": str(sample_p), "mass_kg": 50.0}),
        ("worldflux_explain", {"rule_id": "P06"}),
        ("worldflux_doctor", {}),
    ]
    # Send in two batches of 5 to respect MCP's bounded concurrent tool queue.
    msgs: list[dict] = []
    for chunk in (mcp_calls[:5], mcp_calls[5:]):
        reqs = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        ]
        for idx, (tname, targs) in enumerate(chunk, start=10):
            reqs.append({"jsonrpc": "2.0", "id": idx, "method": "tools/call", "params": {"name": tname, "arguments": targs}})
        mcp_proc = subprocess.run(
            [*wflux_cmd, "mcp"],
            input="\n".join(json.dumps(r) for r in reqs) + "\n",
            capture_output=True,
            text=True,
            check=False,
        )
        batch_msgs = [json.loads(line) for line in mcp_proc.stdout.splitlines() if line.strip().startswith("{")]
        tools_msg = next(m for m in batch_msgs if m.get("id") == 2)
        advertised = {t["name"] for t in tools_msg["result"]["tools"]}
        assert len(advertised) == 10
        for idx, (tname, _) in enumerate(chunk, start=10):
            m = next(x for x in batch_msgs if x.get("id") == idx)
            assert "error" not in m, f"{tname} JSON-RPC error: {m}"
            assert not m["result"].get("isError", False), f"{tname} returned isError: {m['result']}"
            msgs.append(m)
    assert len(msgs) == 10
    assert {name for name, _ in mcp_calls} == advertised

    # R2-L03 / R3-L02: verify MCP curate compact AND full_details match CLI on FAIL/INCOMPLETE input.
    bad_lr_p = tmp_path / "bad_mcp_lr.jsonl"
    bad_lr_rows = [
        {"episode_index": 0, "frame_index": i, "timestamp": i / 30.0, "action": [0.1 * i, 0.05 * i], "observation.state": [0.1 * i, 0.05 * i]}
        for i in range(20)
    ]
    bad_lr_rows[4]["action"] = [float("nan"), 0.0]
    bad_lr_p.write_text("\n".join(json.dumps(r) for r in bad_lr_rows) + "\n")
    cli_cur = json.loads(
        subprocess.run([*wflux_cmd, "curate", str(bad_lr_p), "--format", "json"], capture_output=True, text=True, check=True).stdout
    )
    cmp_reqs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 20, "method": "tools/call", "params": {"name": "worldflux_curate", "arguments": {"path": str(bad_lr_p), "full_details": False}}},
        {"jsonrpc": "2.0", "id": 21, "method": "tools/call", "params": {"name": "worldflux_curate", "arguments": {"path": str(bad_lr_p), "full_details": True}}},
    ]
    cmp_proc = subprocess.run(
        [*wflux_cmd, "mcp"],
        input="\n".join(json.dumps(r) for r in cmp_reqs) + "\n",
        capture_output=True,
        text=True,
        check=True,
    )
    cmp_msgs = [json.loads(line) for line in cmp_proc.stdout.splitlines() if line.strip().startswith("{")]
    mcp_compact = json.loads(next(m for m in cmp_msgs if m.get("id") == 20)["result"]["content"][0]["text"])
    mcp_full = json.loads(next(m for m in cmp_msgs if m.get("id") == 21)["result"]["content"][0]["text"])
    assert cli_cur["verdict"] != "PASS"
    for view in (mcp_compact, mcp_full):
        assert view["verdict"] == cli_cur["verdict"]
        assert view["curation_sha256"] == cli_cur["curation_sha256"]
        assert view["curation_sha256_scope"] == cli_cur["curation_sha256_scope"]
        assert view["coverage"]["status"] == cli_cur["coverage"]["status"]
        assert view["coverage"]["reasons"] == cli_cur["coverage"]["reasons"]
        assert view["verdict_reasons"] == cli_cur["verdict_reasons"]
        if cli_cur["findings"]:
            assert view["findings"][0]["code"] == cli_cur["findings"][0]["code"]
            assert view["findings"][0]["severity"] == cli_cur["findings"][0]["severity"]
    assert mcp_full["findings"] == cli_cur["findings"]


def test_r3_round3_regressions(tmp_path: Path, monkeypatch) -> None:
    from worldflux_cli import mcap_parser
    from worldflux_cli.ros2_schema_cdr import parse_ros2msg_schema, parse_ros2idl_schema
    from worldflux_cli.protobuf_schema_decoder import parse_protobuf_schema, decode_protobuf_with_schema

    # R3-B01: duplicate field names in ROS 2 MSG and IDL, duplicate IDL structs, typedef/struct collisions rejected.
    assert parse_ros2msg_schema("pkg/msg/Dup", b"float32[2] position\nfloat32[1] position\n") is None
    assert parse_ros2idl_schema("pkg::msg::Dup", b"module pkg { module msg { struct Dup { float position[2]; float position[1]; }; }; };") is None
    assert parse_ros2idl_schema("pkg::msg::Dup", b"module pkg { module msg { struct Dup { float position; }; struct Dup { float position; }; }; };") is None
    assert parse_ros2idl_schema("pkg::msg::Dup", b"module pkg { module msg { typedef float V[1]; struct V { float a; }; }; };") is None

    # R3-H03: relative qualified IDL typedef B::V resolves in current module ::A::B::V before ::B::V.
    idl_rel = (
        b"module B { typedef float V[1]; };\n"
        b"module A { module B { typedef float V[2]; }; struct X { B::V position; }; };\n"
    )
    ps_rel = parse_ros2idl_schema("A::X", idl_rel)
    assert ps_rel is not None
    assert ps_rel.types["A/X"][0].fixed_len == 2
    idl_abs = (
        b"module B { typedef float V[1]; };\n"
        b"module A { module B { typedef float V[2]; }; struct X { ::B::V position; }; };\n"
    )
    ps_abs = parse_ros2idl_schema("A::X", idl_abs)
    assert ps_abs is not None
    assert ps_abs.types["A/X"][0].fixed_len == 1

    # R3-H02: Protobuf oneof enforces mutual exclusion / last-one-wins replacement.
    def _vint(n: int) -> bytes:
        out = bytearray()
        while True:
            b = n & 0x7F
            n >>= 7
            out.append(b | (0x80 if n else 0))
            if not n:
                return bytes(out)

    def _f2(f: int, b: bytes) -> bytes:
        return _vint((f << 3) | 2) + _vint(len(b)) + b

    def _f0(f: int, v: int) -> bytes:
        return _vint((f << 3) | 0) + _vint(v)

    vec_fx = _f2(1, b"x") + _f0(3, 1) + _f0(4, 1) + _f0(5, 2)
    vec_fz = _f2(1, b"z") + _f0(3, 3) + _f0(4, 1) + _f0(5, 2)
    vec_msg = _f2(1, b"Vec") + _f2(2, vec_fx) + _f2(2, vec_fz)
    twist_f1 = _f2(1, b"linear") + _f0(3, 1) + _f0(4, 1) + _f0(5, 11) + _f2(6, b".demo.Vec") + _f0(9, 0)
    twist_f2 = _f2(1, b"angular") + _f0(3, 2) + _f0(4, 1) + _f0(5, 11) + _f2(6, b".demo.Vec") + _f0(9, 0)
    oneof_d = _f2(1, b"cmd")
    twist_msg = _f2(1, b"Twist") + _f2(2, twist_f1) + _f2(2, twist_f2) + _f2(8, oneof_d)
    fdp = _f2(1, b"t.proto") + _f2(2, b"demo") + _f2(4, vec_msg) + _f2(4, twist_msg)
    fds = _f2(1, fdp)
    ps_pb = parse_protobuf_schema("demo.Twist", fds)
    assert ps_pb is not None
    vec_lin = struct.pack("<Bf", (1 << 3) | 5, 5.0)
    vec_ang = struct.pack("<Bf", (3 << 3) | 5, 1.0)
    pb_msg = _f2(1, vec_lin) + _f2(2, vec_ang)
    from worldflux_cli.protobuf_schema_decoder import _PbDecodeState, _decode_proto_msg
    st_pb = _PbDecodeState()
    raw_dec = _decode_proto_msg(ps_pb, ps_pb.root_type, memoryview(pb_msg), st_pb, 0)
    assert raw_dec is not None
    assert "linear" not in raw_dec
    assert raw_dec["angular"]["z"] == 1.0
    dec = decode_protobuf_with_schema(ps_pb, pb_msg, 1_000_000_000, topic="/cmd")
    assert dec is not None
    frame, _, _ = dec
    assert "navigation" not in frame

    # Also verify a bytes field inside a oneof still evicts a previously set sibling.
    pb_bytes_f1 = _f2(1, b"text") + _f0(3, 1) + _f0(4, 1) + _f0(5, 9) + _f0(9, 0)
    pb_bytes_f2 = _f2(1, b"blob") + _f0(3, 2) + _f0(4, 1) + _f0(5, 12) + _f0(9, 0)
    pb_bytes_msg = _f2(1, b"Box") + _f2(2, pb_bytes_f1) + _f2(2, pb_bytes_f2) + _f2(8, _f2(1, b"v"))
    pb_bytes_fds = _f2(1, _f2(1, b"b.proto") + _f2(2, b"demo") + _f2(4, pb_bytes_msg))
    ps_box = parse_protobuf_schema("demo.Box", pb_bytes_fds)
    assert ps_box is not None
    box_dec = _decode_proto_msg(ps_box, ps_box.root_type, memoryview(_f2(1, b"hello") + _f2(2, b"\x01\x02")), _PbDecodeState(), 0)
    assert box_dec is not None
    assert "text" not in box_dec

    # R3-H04: ONNX measurement refuses huge tensor allocation before np.zeros.
    import types

    class _FakeInput:
        name = "huge"
        shape = [1048576, 1048576]
        type = "tensor(float)"

    class _FakeSession:
        def __init__(self, _path: str) -> None:
            pass

        def get_inputs(self):
            return [_FakeInput()]

    zeros_called = {"n": 0}

    def _guard_zeros(*_a, **_kw):
        zeros_called["n"] += 1
        return []

    fake_ort = types.SimpleNamespace(InferenceSession=_FakeSession)
    fake_np = types.SimpleNamespace(
        float32="f32",
        float16="f16",
        float64="f64",
        int64="i64",
        int32="i32",
        int16="i16",
        int8="i8",
        uint8="u8",
        bool_="b",
        zeros=_guard_zeros,
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    monkeypatch.setitem(sys.modules, "numpy", fake_np)
    shape = _f2(1, _f0(1, 1)) + _f2(1, _f0(1, 2))
    tt = _f0(1, 1) + _f2(2, shape)
    vi_x = _f2(1, b"x") + _f2(2, _f2(1, tt))
    init_w = _f0(1, 1) + _f0(1, 2) + _f0(2, 1) + _f2(8, b"w") + _f2(9, struct.pack("<2f", 1.0, 2.0))
    graph = _f2(1, _f2(1, b"x") + _f2(1, b"w") + _f2(2, b"y") + _f2(4, b"Add")) + _f2(2, b"g") + _f2(5, init_w) + _f2(11, vi_x) + _f2(12, vi_x)
    tiny_onnx = tmp_path / "tiny.onnx"
    tiny_onnx.write_bytes(_f0(1, 7) + _f2(7, graph) + _f2(8, _f0(2, 13)))
    rep_onnx = cli.inspect_onnx_file(tiny_onnx)
    with pytest.raises(ValueError, match="measurement safety limit"):
        cli._measure_onnx_latency(tiny_onnx, rep_onnx, "orin-nano", 30, 1)
    assert zeros_called["n"] == 0

    # R3-M01: ONNX terminal + GitHub + JSON share budget_status=INCONCLUSIVE_HOST_ONLY.
    gh_out = tmp_path / "onnx_gh.txt"
    with monkeypatch.context() as mp_m01:
        mp_m01.setenv("GITHUB_OUTPUT", str(gh_out))
        mp_m01.setattr(
            cli,
            "_measure_onnx_latency",
            lambda *_a, **_kw: {
                "file_name": "m.onnx",
                "estimated_ms": 5.0,
                "static_estimate_ms": 5.0,
                "effective_ms": 0.2,
                "budget_ms": 10.0,
                "utilization_pct": 2.0,
                "verdict_basis": "MEASURED_HOST_ONLY",
                "budget_status": "INCONCLUSIVE_HOST_ONLY",
                "integrity_ok": True,
                "within_budget": False,
                "file_sha256": "a" * 64,
            },
        )
        ns = types.SimpleNamespace(
            input=tiny_onnx, hardware="orin-nano", hz=100, measure=True, measure_runs=1,
            json=None, format="text", fail_on="none", github_summary=True,
        )
        import io
        import contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc_b = cli._cmd_check_onnx_budget(ns)
        assert rc_b == 0
        assert "INCONCLUSIVE (HOST ONLY)" in buf.getvalue()
        assert "OVER BUDGET" not in buf.getvalue()
        assert "verdict=INCONCLUSIVE_HOST_ONLY" in gh_out.read_text(encoding="utf-8")

    # R4-H01: same singular message oneof member merges across multiple occurrences.
    pb_merge = _f2(1, struct.pack("<Bf", (1 << 3) | 5, 5.0)) + _f2(1, struct.pack("<Bf", (3 << 3) | 5, 1.0))
    merge_dec = _decode_proto_msg(ps_pb, ps_pb.root_type, memoryview(pb_merge), _PbDecodeState(), 0)
    assert merge_dec is not None
    assert merge_dec["linear"] == {"x": 5.0, "z": 1.0}

    # R5-H01: proto2 required fields split across repeated occurrences of the same oneof member merge cleanly.
    rvec_fx = _f2(1, b"x") + _f0(3, 1) + _f0(4, 2) + _f0(5, 2)
    rvec_fz = _f2(1, b"z") + _f0(3, 3) + _f0(4, 2) + _f0(5, 2)
    rvec_msg = _f2(1, b"Vec") + _f2(2, rvec_fx) + _f2(2, rvec_fz)
    rtwist_f1 = _f2(1, b"linear") + _f0(3, 1) + _f0(4, 1) + _f0(5, 11) + _f2(6, b".demo.Vec") + _f0(9, 0)
    rtwist_f2 = _f2(1, b"angular") + _f0(3, 2) + _f0(4, 1) + _f0(5, 11) + _f2(6, b".demo.Vec") + _f0(9, 0)
    rtwist_msg = _f2(1, b"Twist") + _f2(2, rtwist_f1) + _f2(2, rtwist_f2) + _f2(8, _f2(1, b"cmd"))
    rfdp = _f2(1, b"r.proto") + _f2(2, b"demo") + _f2(4, rvec_msg) + _f2(4, rtwist_msg)
    ps_req = parse_protobuf_schema("demo.Twist", _f2(1, rfdp))
    assert ps_req is not None
    req_split_ok = _decode_proto_msg(ps_req, ps_req.root_type, memoryview(pb_merge), _PbDecodeState(), 0)
    assert req_split_ok == {"linear": {"x": 5.0, "z": 1.0}}
    req_missing = _decode_proto_msg(
        ps_req,
        ps_req.root_type,
        memoryview(_f2(1, struct.pack("<Bf", (1 << 3) | 5, 5.0))),
        _PbDecodeState(),
        0,
    )
    assert req_missing is None

    # R6-H01: switching oneof linear{x,z} -> angular{x,z} -> linear{x} must NOT reuse stale seen state.
    xz_both = struct.pack("<BfBf", (1 << 3) | 5, 1.0, (3 << 3) | 5, 2.0)
    x_only = struct.pack("<Bf", (1 << 3) | 5, 3.0)
    pb_switch_incomplete = _f2(1, xz_both) + _f2(2, xz_both) + _f2(1, x_only)
    for _ in range(5):
        assert _decode_proto_msg(ps_req, ps_req.root_type, memoryview(pb_switch_incomplete), _PbDecodeState(), 0) is None

    # R6-H02: PII-named singular and repeated child messages still enforce required fields before redaction.
    pii_f1 = _f2(1, b"email") + _f0(3, 1) + _f0(4, 1) + _f0(5, 11) + _f2(6, b".demo.Vec")
    pii_msg = _f2(1, b"Wrap") + _f2(2, pii_f1)
    ps_pii = parse_protobuf_schema("demo.Wrap", _f2(1, _f2(1, b"p.proto") + _f2(2, b"demo") + _f2(4, rvec_msg) + _f2(4, pii_msg)))
    assert ps_pii is not None
    assert _decode_proto_msg(ps_pii, ps_pii.root_type, memoryview(_f2(1, x_only)), _PbDecodeState(), 0) is None
    st_ok = _PbDecodeState()
    assert _decode_proto_msg(ps_pii, ps_pii.root_type, memoryview(_f2(1, xz_both)), st_ok, 0) == {}
    assert st_ok.stripped_pii == 1

    rpii_f1 = _f2(1, b"email") + _f0(3, 1) + _f0(4, 3) + _f0(5, 11) + _f2(6, b".demo.Vec")
    rpii_msg = _f2(1, b"WrapR") + _f2(2, rpii_f1)
    ps_rpii = parse_protobuf_schema("demo.WrapR", _f2(1, _f2(1, b"pr.proto") + _f2(2, b"demo") + _f2(4, rvec_msg) + _f2(4, rpii_msg)))
    assert ps_rpii is not None
    assert _decode_proto_msg(ps_rpii, ps_rpii.root_type, memoryview(_f2(1, x_only)), _PbDecodeState(), 0) is None
    st_rok = _PbDecodeState()
    assert _decode_proto_msg(ps_rpii, ps_rpii.root_type, memoryview(_f2(1, xz_both)), st_rok, 0) == {}
    assert st_rok.stripped_pii == 1

    # R5-M01: Linux x86-cpu physical core count (4c/8t rejected, 8c/16t accepted).
    def _fake_cpuinfo(n_phys: int, n_threads_per_core: int) -> str:
        blocks = []
        for c in range(n_phys):
            for _t in range(n_threads_per_core):
                blocks.append(f"physical id\t: 0\ncore id\t\t: {c}\nflags\t\t: fpu sse avx512f\n")
        return "\n".join(blocks)

    orig_read_text = Path.read_text
    with monkeypatch.context() as mp_cpu:
        mp_cpu.setattr(
            Path,
            "read_text",
            lambda self, *a, **kw: _fake_cpuinfo(4, 2) if str(self) == "/proc/cpuinfo" else orig_read_text(self, *a, **kw),
        )
        assert cli._match_target_hardware("x86-cpu", "x86_64", "Linux", "CPUExecutionProvider") is False
        mp_cpu.setattr(
            Path,
            "read_text",
            lambda self, *a, **kw: _fake_cpuinfo(8, 2) if str(self) == "/proc/cpuinfo" else orig_read_text(self, *a, **kw),
        )
        assert cli._match_target_hardware("x86-cpu", "x86_64", "Linux", "CPUExecutionProvider") is True

    # R4-H02: ONNX measurement enforces deadline even when run() itself exceeds 30s.
    import time as _time
    tick = {"t": 0.0}

    class _SlowSession:
        def __init__(self, _path: str) -> None:
            pass

        def get_inputs(self):
            class _I:
                name = "x"
                shape = [1, 2]
                type = "tensor(float)"
            return [_I()]

        def run(self, _out, _feed):
            tick["t"] += 31.0
            return [None]

        def get_providers(self):
            return ["CPUExecutionProvider"]

    monkeypatch.setattr(_time, "perf_counter", lambda: tick["t"])
    monkeypatch.setitem(sys.modules, "onnxruntime", types.SimpleNamespace(InferenceSession=_SlowSession))
    with pytest.raises(TimeoutError, match="wall-clock safety limit"):
        cli._measure_onnx_latency(tiny_onnx, rep_onnx, "orin-nano", 30, 1)
    monkeypatch.undo()

    # R4-M01: AGX Orin model string order & strict x86-cpu guard.
    assert cli._match_target_hardware("x86-cpu", "arm64", "Darwin", "CPUExecutionProvider") is False
    assert cli._match_target_hardware("x86-cpu", "x86_64", "Darwin", "CPUExecutionProvider") is False

    # R4-L02: MCP compact summary preserves exact count/sample/omitted for 13 ERROR findings.
    from worldflux_cli.mcp_server import _compact_curation_report
    many_findings = [
        {"code": f"E{i:02d}", "severity": "ERROR", "message": f"err {i}"}
        for i in range(13)
    ]
    comp = _compact_curation_report({"verdict": "FAIL", "findings": many_findings, "coverage": {"status": "partial", "reasons": []}})
    assert comp["findings"]["count"] == 13
    assert len(comp["findings"]["sample"]) == 12
    assert comp["findings"]["omitted"] == 1

    # R3-M02: decoded_messages and structurally_decoded_messages increment independently of clock cap.
    monkeypatch.setattr(mcap_parser, "MAX_MCAP_TIMING_MESSAGES", 1)
    custom_schema = b"float32[1] position\n"
    p0 = b"\x00\x01\x00\x00" + struct.pack("<f", 0.1)
    p1 = b"\x00\x01\x00\x00" + struct.pack("<f", 0.2)
    mcap_bytes = _build_mcap_with_schema("vendor/CustomJoint", "ros2msg", custom_schema, "cdr", "/custom", [(1_000_000_000, p0), (1_050_000_000, p1)])
    chans = mcap_parser.inspect_mcap_channels(mcap_bytes)
    assert len(chans) == 1
    chan = next(iter(chans.values()))
    assert len(chan.log_time_ns) == 1
    assert chan.decoded_messages == 2
    assert chan.structurally_decoded_messages == 2
    parsed_mcap = mcap_parser.parse_container_bytes(mcap_bytes, capture_mcap_timing=True)
    assert parsed_mcap.mcap_channels is not None and len(parsed_mcap.mcap_channels) == 1
    pchan = next(iter(parsed_mcap.mcap_channels.values()))
    assert len(pchan.log_time_ns) == 1
    assert pchan.decoded_messages == chan.decoded_messages == 2
    assert pchan.structurally_decoded_messages == chan.structurally_decoded_messages == 2
