"""Comprehensive regression & parity tests for WorldFlux CLI v3.2.0 structural hardening."""

from __future__ import annotations

import os
import json
import struct
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from worldflux_cli import __version__
from worldflux_cli.cli import _estimate_onnx_latency, _format_cli_error, build_parser, run_cli
from worldflux_cli.mcap_parser import (
    NON_KINEMATIC_ROS2_SCHEMAS,
    MissingCodecDependencyError,
    UnsupportedCompressionError,
    _coalesce_runtime_frames,
    _decode_ros2_cdr,
    _decode_ros2_runtime_cdr,
)
from worldflux_cli.onnx_inspector import inspect_onnx_bytes
from worldflux_cli.sim_check import check_sim_to_real_configs, parse_sim_artifact

TS_PARSER = Path(__file__).resolve().parents[3] / "landing-page" / "app" / "audit" / "mcap-browser-parser.ts"


# ---------------------------------------------------------------------------
# Protobuf builders for synthetic ONNX tests
# ---------------------------------------------------------------------------


def _pb_varint(val: int) -> bytes:
    out = bytearray()
    v = val & ((1 << 64) - 1)
    while v >= 0x80:
        out.append((v & 0x7F) | 0x80)
        v >>= 7
    out.append(v)
    return bytes(out)


def _pb_field_varint(num: int, val: int) -> bytes:
    return _pb_varint((num << 3) | 0) + _pb_varint(val)


def _pb_field_ld(num: int, data: bytes) -> bytes:
    return _pb_varint((num << 3) | 2) + _pb_varint(len(data)) + data


def _pb_str(num: int, text: str) -> bytes:
    return _pb_field_ld(num, text.encode("utf-8"))


def _pb_value_info(name: str, elem_type: int, dims: list[int | str]) -> bytes:
    shape_bytes = b""
    for d in dims:
        dim_msg = _pb_field_varint(1, d) if isinstance(d, int) else _pb_str(2, d)
        shape_bytes += _pb_field_ld(1, dim_msg)
    tensor_type = _pb_field_varint(1, elem_type) + _pb_field_ld(2, shape_bytes)
    type_proto = _pb_field_ld(1, tensor_type)
    return _pb_str(1, name) + _pb_field_ld(2, type_proto)


def _pb_tensor_proto(name: str, elem_type: int, dims: list[int], raw: bytes) -> bytes:
    out = b""
    for d in dims:
        out += _pb_field_varint(1, d)
    out += _pb_field_varint(2, elem_type)
    out += _pb_str(8, name)
    out += _pb_field_ld(9, raw)
    return out


def _pb_attr_ints(name: str, vals: list[int]) -> bytes:
    out = _pb_str(1, name)
    for v in vals:
        out += _pb_field_varint(8, v)
    out += _pb_field_varint(20, 7)
    return out


def _pb_attr_int(name: str, val: int) -> bytes:
    return _pb_str(1, name) + _pb_field_varint(3, val) + _pb_field_varint(20, 2)


def _pb_node(op: str, inputs: list[str], outputs: list[str], attrs: list[bytes] = ()) -> bytes:
    out = b"".join(_pb_str(1, x) for x in inputs)
    out += b"".join(_pb_str(2, x) for x in outputs)
    out += _pb_str(4, op)
    out += b"".join(_pb_field_ld(5, a) for a in attrs)
    return out


def _build_conv_onnx(
    *,
    in_h: int,
    in_w: int,
    c_in: int,
    c_out: int,
    k: int = 3,
    quantized: bool = False,
    elem_type: int = 1,
    depth_to_space_block: int | None = None,
    follow_conv_out: int | None = None,
    strides: list[int] | None = None,
    pads: list[int] | None = None,
) -> bytes:
    w_numel = c_out * c_in * k * k
    w_raw = (b"\x01" * w_numel) if elem_type in (2, 3) else struct.pack(f"<{w_numel}f", *([0.01] * w_numel))
    inits = [_pb_tensor_proto("W", elem_type, [c_out, c_in, k, k], w_raw)]
    nodes: list[bytes] = []
    use_pads = [1, 1, 1, 1] if pads is None else pads
    use_strides = [1, 1] if strides is None else strides
    if quantized:
        # Match INT8 X/Y zero point dtypes cleanly (L-03).
        zp_type = elem_type
        inits.append(_pb_tensor_proto("xs", 1, [], struct.pack("<f", 0.05)))
        inits.append(_pb_tensor_proto("xz", zp_type, [], b"\x00"))
        inits.append(_pb_tensor_proto("ws", 1, [], struct.pack("<f", 0.05)))
        inits.append(_pb_tensor_proto("wz", elem_type, [], b"\x00"))
        inits.append(_pb_tensor_proto("ys", 1, [], struct.pack("<f", 0.05)))
        inits.append(_pb_tensor_proto("yz", zp_type, [], b"\x00"))
        nodes.append(
            _pb_node(
                "QLinearConv",
                ["X", "xs", "xz", "W", "ws", "wz", "ys", "yz"],
                ["Y"],
                [_pb_attr_ints("pads", use_pads), _pb_attr_ints("strides", use_strides)],
            )
        )
    else:
        nodes.append(
            _pb_node(
                "Conv",
                ["X", "W"],
                ["Y"],
                [_pb_attr_ints("pads", use_pads), _pb_attr_ints("strides", use_strides)],
            )
        )
    last_out = "Y"
    out_dims = [1, c_out, in_h, in_w]
    if depth_to_space_block is not None:
        b = depth_to_space_block
        nodes.append(_pb_node("DepthToSpace", ["Y"], ["Z"], [_pb_attr_int("blocksize", b)]))
        last_out = "Z"
        out_dims = [1, c_out // (b * b), in_h * b, in_w * b]
    if follow_conv_out is not None:
        c2_in = out_dims[1]
        w2_numel = follow_conv_out * c2_in
        inits.append(_pb_tensor_proto("W2", 1, [follow_conv_out, c2_in, 1, 1], struct.pack(f"<{w2_numel}f", *([0.01] * w2_numel))))
        nodes.append(_pb_node("Conv", [last_out, "W2"], ["Z2"]))
        last_out = "Z2"
        out_dims = [1, follow_conv_out, out_dims[2], out_dims[3]]
    graph = _pb_str(2, "test_graph")
    graph += b"".join(_pb_field_ld(1, n) for n in nodes)
    graph += b"".join(_pb_field_ld(5, init) for init in inits)
    graph += _pb_field_ld(11, _pb_value_info("X", elem_type, [1, c_in, in_h, in_w]))
    graph += _pb_field_ld(12, _pb_value_info(last_out, elem_type, out_dims))
    return _pb_field_varint(1, 7) + _pb_field_ld(7, graph) + _pb_field_ld(8, _pb_field_varint(2, 12))


# ---------------------------------------------------------------------------
# CDR builders
# ---------------------------------------------------------------------------


def _cdr_pad(buf: bytearray, align: int) -> None:
    rem = len(buf) % align
    if rem:
        buf.extend(b"\x00" * (align - rem))


def _cdr_str(buf: bytearray, s: str, *, little_endian: bool = True, extra_nul: bool = False) -> None:
    _cdr_pad(buf, 4)
    raw = s.encode("utf-8") + (b"\x00\x00" if extra_nul else b"\x00")
    enc = "<" if little_endian else ">"
    buf.extend(struct.pack(f"{enc}I", len(raw)))
    buf.extend(raw)


def _build_dynamic_joint_state_cdr(
    *,
    sec: int,
    nsec: int,
    joint_names: list[str],
    interfaces: list[tuple[list[str], list[float]]],
    little_endian: bool = True,
    extra_nul_on_iface: bool = False,
) -> bytes:
    enc = "<" if little_endian else ">"
    hdr = b"\x00\x01\x00\x00" if little_endian else b"\x00\x00\x00\x00"
    body = bytearray()
    body.extend(struct.pack(f"{enc}iI", sec, nsec))
    _cdr_str(body, "base_link", little_endian=little_endian)
    _cdr_pad(body, 4)
    body.extend(struct.pack(f"{enc}I", len(joint_names)))
    for jn in joint_names:
        _cdr_str(body, jn, little_endian=little_endian)
    _cdr_pad(body, 4)
    body.extend(struct.pack(f"{enc}I", len(interfaces)))
    for inames, vals in interfaces:
        _cdr_pad(body, 4)
        body.extend(struct.pack(f"{enc}I", len(inames)))
        for nm in inames:
            _cdr_str(body, nm, little_endian=little_endian, extra_nul=extra_nul_on_iface)
        _cdr_pad(body, 4)
        body.extend(struct.pack(f"{enc}I", len(vals)))
        if vals:
            _cdr_pad(body, 8)
            for v in vals:
                body.extend(struct.pack(f"{enc}d", v))
    return hdr + bytes(body)


def _build_joint_trajectory_cdr(
    *,
    sec: int,
    nsec: int,
    joint_names: list[str],
    points: list[tuple[list[float], list[float], list[float], list[float], int, int]],
    little_endian: bool = True,
) -> bytes:
    enc = "<" if little_endian else ">"
    hdr = b"\x00\x01\x00\x00" if little_endian else b"\x00\x00\x00\x00"
    body = bytearray()
    body.extend(struct.pack(f"{enc}iI", sec, nsec))
    _cdr_str(body, "base_link", little_endian=little_endian)
    _cdr_pad(body, 4)
    body.extend(struct.pack(f"{enc}I", len(joint_names)))
    for jn in joint_names:
        _cdr_str(body, jn, little_endian=little_endian)
    _cdr_pad(body, 4)
    body.extend(struct.pack(f"{enc}I", len(points)))
    for pos, vel, acc, eff, dsec, dnsec in points:
        for arr in (pos, vel, acc, eff):
            _cdr_pad(body, 4)
            body.extend(struct.pack(f"{enc}I", len(arr)))
            if arr:
                _cdr_pad(body, 8)
                for v in arr:
                    body.extend(struct.pack(f"{enc}d", v))
        _cdr_pad(body, 4)
        body.extend(struct.pack(f"{enc}iI", dsec, dnsec))
    return hdr + bytes(body)


# ---------------------------------------------------------------------------
# MJCF fixes (H-01..H-04, M-01..M-03)
# ---------------------------------------------------------------------------


def test_mjcf_single_shared_default_object_and_per_joint_damping() -> None:
    xml = """<mujoco model="test_arm">
      <compiler angle="radian"/>
      <option timestep="0.002"/>
      <default>
        <general biastype="affine" gainprm="100" biasprm="0 -100 -10"/>
        <default class="large_act">
          <joint damping="2.5" range="-3.0 3.0"/>
          <position kp="2000" kv="100" forcerange="-105 105"/>
        </default>
        <default class="affine_lift">
          <joint type="slide" range="0.0 1.1"/>
          <general gainprm="400" biasprm="0 -200 -55"/>
        </default>
        <default class="pure_motor">
          <motor gear="50"/>
        </default>
      </default>
      <worldbody>
        <body name="link1" childclass="large_act">
          <joint name="j1"/>
          <body name="link2" childclass="affine_lift">
            <joint name="j2"/>
            <body name="link3"><joint name="j3"/></body>
          </body>
        </body>
      </worldbody>
      <actuator>
        <position class="large_act" name="a1" joint="j1"/>
        <general class="affine_lift" name="a2" joint="j2"/>
        <motor class="pure_motor" name="a3" joint="j3"/>
      </actuator>
    </mujoco>"""
    parsed = parse_sim_artifact(xml, file_name="test_arm.xml")
    assert parsed["issues"] == []
    # H-01: motor shortcut resets inherited affine bias/gain — NO phantom kp/kd on a3!
    by_joint = {r["joint"]: r for r in parsed["actuators"]}
    assert by_joint["j1"]["kp"] == 2000.0 and by_joint["j1"]["kv"] == 100.0 and by_joint["j1"]["passive_damping"] == 2.5
    # R2-H02: affine position stiffness is -biasprm[1]=200.0 (not ctrl gainprm[0]=400.0).
    assert by_joint["j2"]["kp"] == 200.0 and by_joint["j2"]["kv"] == 55.0
    assert by_joint["j3"]["kp"] is None and by_joint["j3"]["kv"] is None
    assert parsed["non_finite_gains"] == 0


def test_mjcf_catches_second_actuator_section_unstable_affine_and_unpaired_damping() -> None:
    # H-02: second <actuator> section scanned
    xml_sec2 = """<mujoco><worldbody><body name="b"><joint name="j1"/></body></worldbody>
      <actuator><motor joint="j1"/></actuator>
      <actuator><position joint="z" kp="nan"/></actuator>
    </mujoco>"""
    p2 = parse_sim_artifact(xml_sec2, file_name="sec2.xml")
    assert p2["non_finite_gains"] >= 1
    assert any(code == "SR02" for code, _, _ in p2["issues"])

    # H-03: non-affine gainprm="nan" AND unstable positive affine biasprm
    xml_nan = """<mujoco><worldbody><body name="b"><joint name="j1"/></body></worldbody>
      <actuator><general joint="j1" gainprm="nan"/></actuator></mujoco>"""
    assert parse_sim_artifact(xml_nan, file_name="nan.xml")["non_finite_gains"] >= 1

    xml_pos_fb = """<mujoco><worldbody><body name="b"><joint name="j1"/></body></worldbody>
      <actuator><general joint="j1" biastype="affine" gainprm="10" biasprm="0 1 2"/></actuator></mujoco>"""
    assert any(code == "SR03" for code, _, _ in parse_sim_artifact(xml_pos_fb, file_name="posfb.xml")["issues"])

    # H-04: undamped j1 MUST fail SR03 even if j2 has kv=10
    xml_cross = """<mujoco><worldbody><body name="b"><joint name="j1"/><joint name="j2"/></body></worldbody>
      <actuator><position joint="j1" kp="100"/><velocity joint="j2" kv="10"/></actuator></mujoco>"""
    p_cross = parse_sim_artifact(xml_cross, file_name="cross.xml")
    sim_ok = {
        "file_name": "s.yaml", "format": "YAML Config", "physics_dt": 0.002, "decimation": None, "control_hz": None,
        "joints": ["j1", "j2"], "joint_limits": [], "invalid_joint_limits": [], "non_finite_gains": 0,
        "issues": [], "kp": [], "kd": [], "action_scale": None, "angle_unit": "rad",
        "obs_dim": None, "action_dim": 2, "max_limit": None,
    }
    res_cross = check_sim_to_real_configs(sim_ok, target_cfg=p_cross)
    assert any(f["code"] == "SR03" and "j1" in f["detail"] for f in res_cross["findings"])


def test_mjcf_rejects_renamed_root_default_tendon_only_and_deep_nesting() -> None:
    # M-01: top-level default renamed from main
    p_ren = parse_sim_artifact('<mujoco><default class="foo"/><worldbody/></mujoco>', file_name="ren.xml")
    assert any(code == "SR00" and field == "default.class" for code, field, _ in p_ren["issues"])

    # M-02: tendon-only actuator does NOT fabricate action_dim = len(all_joints)
    xml_tendon = """<mujoco><worldbody><body name="b"><joint name="j1"/><joint name="j2"/><joint name="j3"/></body></worldbody>
      <actuator><motor tendon="t1"/></actuator></mujoco>"""
    p_ten = parse_sim_artifact(xml_tendon, file_name="ten.xml")
    assert p_ten["joints"] == []

    # M-03: deep XML emits SR00 instead of RecursionError
    deep = "<mujoco><worldbody>" + ("<body>" * 80) + ("</body>" * 80) + "</worldbody></mujoco>"
    p_deep = parse_sim_artifact(deep, file_name="deep.xml")
    assert any(code == "SR00" and field == "xml.depth" for code, field, _ in p_deep["issues"])


# ---------------------------------------------------------------------------
# ONNX roofline fixes (H-05..H-08, M-04..M-10)
# ---------------------------------------------------------------------------


def test_onnx_roofline_depth_to_space_propagation_and_quantization(tmp_path: Path) -> None:
    small_sp = _build_conv_onnx(in_h=16, in_w=16, c_in=3, c_out=16, k=3)
    # DepthToSpace 16ch -> 4ch at 448x448 followed by 1x1 Conv to verify downstream propagation (L-03)!
    large_sp = _build_conv_onnx(in_h=224, in_w=224, c_in=3, c_out=16, k=3, depth_to_space_block=2, follow_conv_out=8)
    rep_small = inspect_onnx_bytes("small.onnx", small_sp)
    rep_large = inspect_onnx_bytes("large.onnx", large_sp)
    assert rep_small.estimated_macs == 16 * 16 * 16 * 3 * 9
    expected_large = (224 * 224 * 16 * 3 * 9) + (448 * 448 * 8 * 4 * 1)
    assert rep_large.estimated_macs == expected_large
    assert rep_large.macs_status == "COMPLETE"

    p_fp32 = tmp_path / "fp32.onnx"
    p_int8 = tmp_path / "int8.onnx"
    p_fp32.write_bytes(_build_conv_onnx(in_h=224, in_w=224, c_in=32, c_out=64, k=3, quantized=False, elem_type=1))
    p_int8.write_bytes(_build_conv_onnx(in_h=224, in_w=224, c_in=32, c_out=64, k=3, quantized=True, elem_type=3))
    lat_fp32 = _estimate_onnx_latency(p_fp32, "orin-nano", 30)
    lat_int8 = _estimate_onnx_latency(p_int8, "orin-nano", 30)
    assert lat_int8["macs_by_precision"]["int8"] > 0
    assert float(lat_int8["estimated_ms"]) < float(lat_fp32["estimated_ms"])


def test_onnx_overflow_invalid_stride_and_blanket_qdq_fail_closed(tmp_path: Path) -> None:
    # H-05: huge spatial conv sets overflow=True & within_budget=False (never 1 MAC!)
    huge = _build_conv_onnx(in_h=134_217_728, in_w=134_217_728, c_in=1, c_out=1, k=1, pads=[0, 0, 0, 0])
    p_huge = tmp_path / "huge.onnx"
    p_huge.write_bytes(huge)
    lat_huge = _estimate_onnx_latency(p_huge, "l4-cloud", 1000)
    assert lat_huge["macs_overflow"] is True
    assert lat_huge["within_budget"] is False

    # M-06: invalid stride=[0, 1] marks macs_status=PARTIAL and within_budget=False
    bad_stride = _build_conv_onnx(in_h=16, in_w=16, c_in=3, c_out=8, k=3, strides=[0, 1])
    p_bad = tmp_path / "bad_stride.onnx"
    p_bad.write_bytes(bad_stride)
    lat_bad = _estimate_onnx_latency(p_bad, "l4-cloud", 30)
    assert lat_bad["macs_status"] == "PARTIAL"
    assert lat_bad["within_budget"] is False


# ---------------------------------------------------------------------------
# CDR DynamicJointState + JointTrajectory + Python/TS Cross-Runtime Parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("little_endian", [True, False])
def test_dynamic_joint_state_and_joint_trajectory_le_be(little_endian: bool) -> None:
    djs = _build_dynamic_joint_state_cdr(
        sec=100,
        nsec=250_000_000,
        joint_names=["leg_fl", "leg_fr"],
        interfaces=[
            (["position", "velocity", "effort"], [0.1, -0.5, 1.2]),
            (["position", "velocity", "effort"], [0.2, 0.7, -0.4]),
        ],
        little_endian=little_endian,
    )
    dec = _decode_ros2_cdr("control_msgs/msg/DynamicJointState", djs, 100_250_000_000)
    assert dec is not None
    assert dec["observation.state"] == [0.1, 0.2]
    assert dec["action"] == [-0.5, 0.7]

    rt = _decode_ros2_runtime_cdr("control_msgs/msg/DynamicJointState", djs, 100_250_000_000, topic="/djs")
    assert rt is not None and rt["joint_efforts"] == [1.2, -0.4]

    jt = _build_joint_trajectory_cdr(
        sec=50,
        nsec=100_000_000,
        joint_names=["j1", "j2"],
        points=[([0.5, -0.5], [1.0, -1.0], [0.0, 0.0], [0.2, 0.3], 0, 50_000_000)],
        little_endian=little_endian,
    )
    dec_jt = _decode_ros2_cdr("trajectory_msgs/msg/JointTrajectory", jt, 50_100_000_000)
    assert dec_jt is not None
    assert dec_jt["observation.state"] == [0.5, -0.5]
    assert dec_jt["action"] == [1.0, -1.0]


def test_dynamic_joint_state_rejects_outer_mismatch_nan_effort_sparse_and_double_nul() -> None:
    # H-09: outer mismatch (joint_names=[] vs 1 interface)
    bad_outer = _build_dynamic_joint_state_cdr(sec=1, nsec=0, joint_names=[], interfaces=[(["velocity"], [3.0])])
    with pytest.raises(ValueError, match="must match"):
        _decode_ros2_cdr("control_msgs/msg/DynamicJointState", bad_outer, 1_000_000_000)

    # H-12: NaN inside unselected effort interface fails closed
    bad_nan = _build_dynamic_joint_state_cdr(sec=1, nsec=0, joint_names=["j1"], interfaces=[(["effort"], [float("nan")])])
    with pytest.raises(ValueError, match="non-finite"):
        _decode_ros2_cdr("control_msgs/msg/DynamicJointState", bad_nan, 1_000_000_000)
    assert _decode_ros2_runtime_cdr("control_msgs/msg/DynamicJointState", bad_nan, 1_000_000_000) is None

    # M-13: double-NUL rejected
    bad_nul = _build_dynamic_joint_state_cdr(
        sec=1, nsec=0, joint_names=["j1"], interfaces=[(["position"], [1.0])], extra_nul_on_iface=True
    )
    with pytest.raises(ValueError, match="embedded NUL"):
        _decode_ros2_cdr("control_msgs/msg/DynamicJointState", bad_nul, 1_000_000_000)

    # H-10: sparse interface does NOT misalign j2's position onto j1
    sparse = _build_dynamic_joint_state_cdr(
        sec=1, nsec=0, joint_names=["a", "b"], interfaces=[([], []), (["position"], [7.0])]
    )
    dec_sp = _decode_ros2_cdr("control_msgs/msg/DynamicJointState", sparse, 1_000_000_000)
    assert dec_sp is not None and "observation.state" not in dec_sp and "action" not in dec_sp


def test_python_and_browser_ts_full_schema_and_cdr_parity() -> None:
    if not TS_PARSER.exists():
        if os.environ.get("WORLDFLUX_REQUIRE_TS_PARITY") == "1":
            raise AssertionError(f"Required browser TS parser not found: {TS_PARSER}")
        pytest.skip("Browser TS parser sibling checkout not present")
    import re

    ts_src = TS_PARSER.read_text(encoding="utf-8")
    m = re.search(r"const NON_KINEMATIC_ROS2_SCHEMAS = new Set\(\[(.*?)\]\);", ts_src, re.S)
    assert m is not None
    ts_set = set(re.findall(r"'([^']+)'", m.group(1)))
    assert ts_set == set(NON_KINEMATIC_ROS2_SCHEMAS)
    assert "std_msgs/msg/bool" not in ts_set and "sensor_msgs/msg/pointcloud2" not in ts_set

    if subprocess.run(["which", "node"], capture_output=True).returncode != 0:
        if os.environ.get("WORLDFLUX_REQUIRE_TS_PARITY") == "1":
            raise AssertionError("Node.js required when WORLDFLUX_REQUIRE_TS_PARITY=1")
        pytest.skip("Node.js not available for live TS parity execution")

    # Build real fixtures covering LE/BE, log_time_ns=0, ns precision, Header NUL, nanosec=1e9, negative/reversed JointTrajectory, NaN effort, double-NUL, sparse.
    djs_ok = list(_build_dynamic_joint_state_cdr(sec=9, nsec=1000, joint_names=["a", "b"], interfaces=[(["position"], [1.0]), (["position"], [2.0])]))
    djs_be = list(_build_dynamic_joint_state_cdr(sec=9, nsec=1000, joint_names=["a", "b"], interfaces=[(["position"], [1.0]), (["position"], [2.0])], little_endian=False))
    djs_bad_ns = list(_build_dynamic_joint_state_cdr(sec=1, nsec=1_000_000_000, joint_names=["a"], interfaces=[(["position"], [1.0])]))
    djs_bad_nul = list(_build_dynamic_joint_state_cdr(sec=1, nsec=0, joint_names=["a"], interfaces=[(["position"], [1.0])], extra_nul_on_iface=True))
    djs_hdr_nul = bytearray(_build_dynamic_joint_state_cdr(sec=1, nsec=0, joint_names=["a"], interfaces=[(["position"], [1.0])]))
    djs_hdr_nul[16] = 0x00  # embed NUL directly inside Header frame_id "base_link"
    djs_nan_eff = list(_build_dynamic_joint_state_cdr(sec=1, nsec=0, joint_names=["a"], interfaces=[(["effort"], [float("nan")])]))
    djs_sparse = list(_build_dynamic_joint_state_cdr(sec=1, nsec=0, joint_names=["a", "b"], interfaces=[([], []), (["position"], [7.0])]))
    jt_ok = list(_build_joint_trajectory_cdr(sec=5, nsec=0, joint_names=["j1"], points=[([1.0], [2.0], [], [], 0, 0), ([3.0], [999.0], [], [], 1, 0)]))
    jt_neg = list(_build_joint_trajectory_cdr(sec=5, nsec=0, joint_names=["j1"], points=[([1.0], [2.0], [], [], -1, 0)]))
    jt_rev = list(_build_joint_trajectory_cdr(sec=5, nsec=0, joint_names=["j1"], points=[([1.0], [2.0], [], [], 2, 0), ([3.0], [4.0], [], [], 1, 0)]))

    cases = [
        ("djs_ok_zero_logtime", "control_msgs/msg/DynamicJointState", djs_ok, 0),
        ("djs_ns_1", "control_msgs/msg/DynamicJointState", djs_ok, 1_000_000_001),
        ("djs_ns_2", "control_msgs/msg/DynamicJointState", djs_ok, 1_000_000_002),
        ("djs_be", "control_msgs/msg/DynamicJointState", djs_be, 10_000_000_000),
        ("djs_bad_ns", "control_msgs/msg/DynamicJointState", djs_bad_ns, 1_000_000_000),
        ("djs_bad_nul", "control_msgs/msg/DynamicJointState", djs_bad_nul, 1_000_000_000),
        ("djs_hdr_nul", "control_msgs/msg/DynamicJointState", list(djs_hdr_nul), 1_000_000_000),
        ("djs_nan_eff", "control_msgs/msg/DynamicJointState", djs_nan_eff, 1_000_000_000),
        ("djs_sparse", "control_msgs/msg/DynamicJointState", djs_sparse, 1_000_000_000),
        ("jt_ok", "trajectory_msgs/msg/JointTrajectory", jt_ok, 5_000_000_000),
        ("jt_neg", "trajectory_msgs/msg/JointTrajectory", jt_neg, 5_000_000_000),
        ("jt_rev", "trajectory_msgs/msg/JointTrajectory", jt_rev, 5_000_000_000),
    ]

    # R3-H04: exact nanosecond precision > MAX_SAFE_INTEGER preserved as decimal string in JointTrajectory
    jt_big_ns = list(_build_joint_trajectory_cdr(sec=1, nsec=0, joint_names=["j1"], points=[([1.0], [2.0], [], [], 10_000_000, 1)]))
    cases.append(("jt_big_ns", "trajectory_msgs/msg/JointTrajectory", jt_big_ns, 1_000_000_000))

    # Extract actual TypeScript decoder slice & run directly in Node v24!
    s_align = ts_src.index("function cdrAlign(")
    s_end = ts_src.index("function ros1ReadStr(")
    ts_snippet = (
        "const textDecoder = new TextDecoder();\n"
        + ts_src[s_align:s_end]
        + "\nconst CASES = "
        + json.dumps(cases)
        + ";\n"
        + "const out = CASES.map(([name, schema, bytes, logNs]) => {\n"
        + "  let res = null;\n"
        + "  try { res = decodeRos2Cdr(schema, new Uint8Array(bytes), logNs, '/t'); } catch { res = null; }\n"
        + "  return [name, res];\n"
        + "});\n"
        + "console.log(JSON.stringify(out));\n"
    )
    proc = subprocess.run(
        ["node", "--experimental-strip-types", "--input-type=module-typescript", "-e", ts_snippet],
        capture_output=True,
        text=True,
        timeout=20,
        check=True,
    )
    ts_results = dict(json.loads(proc.stdout.strip()))
    for name, schema, raw_list, log_ns in cases:
        try:
            py_res = _decode_ros2_cdr(schema, bytes(raw_list), log_ns)
        except ValueError:
            py_res = None
        ts_res = ts_results[name]
        if py_res is None:
            assert ts_res is None, f"Parity mismatch on {name}: Python rejected, TS returned {ts_res}"
        else:
            assert ts_res is not None, f"Parity mismatch on {name}: Python accepted {py_res}, TS rejected"
            assert ts_res.get("header_stamp") == py_res.get("header_stamp"), f"header_stamp mismatch on {name}"
            assert ts_res.get("observation.state") == py_res.get("observation.state"), f"state mismatch on {name}"
            assert ts_res.get("action") == py_res.get("action"), f"action mismatch on {name}"
            if name == "djs_ok_zero_logtime":
                assert ts_res["timestamp"] == 0.0, f"TS must honor logTimeNs=0, got {ts_res}"
                assert ts_res["joint_names"] == ["a", "b"]
            if name == "djs_sparse":
                assert ts_res["interface_values"] == {"b": {"position": 7.0}}
                assert py_res["interface_values"] == {"b": {"position": 7.0}}
            if name == "jt_ok":
                assert ts_res["joint_names"] == ["j1"] and py_res["joint_names"] == ["j1"]
                assert ts_res["points"][1]["velocities"] == [999.0]
                assert py_res["points"][1]["velocities"] == [999.0]
    assert ts_results["djs_ns_1"]["timestamp_ns"] == 1_000_000_001
    assert ts_results["djs_ns_2"]["timestamp_ns"] == 1_000_000_002
    assert ts_results["jt_big_ns"]["points"][0]["time_from_start_ns"] == "10000000000000001"
    # R3-H03: position-only DynamicJointState never flips action units to velocity.
    assert "action" not in ts_results["djs_ok_zero_logtime"]
    # R3-M05: verify ALL 3 mergeSimultaneousRos2Frames call sites pass rawActionSnapshot and expose nominal.rawActionSnapshot!
    merge_calls = re.findall(r"(?<!function\s)mergeSimultaneousRos2Frames\([^)]+\)", ts_src)
    assert len(merge_calls) == 3 and all("rawActionSnapshot" in c for c in merge_calls)
    assert "nominal.rawActionSnapshot =" in ts_src

    # R3-H04: live Node test for readU64BigInt epoch-ns precision, Twist timestamp_ns, and recording-order snapshot!
    import struct as _struct

    twist_bytes = list(b"\x00\x01\x00\x00" + _struct.pack("<6d", 1.0, 0.0, 0.0, 0.0, 0.0, 0.5))
    u64_hi = list(_struct.pack("<Q", 1_700_000_000_000_000_002))
    u64_lo = list(_struct.pack("<Q", 1_700_000_000_000_000_001))
    s_u32 = ts_src.index("function readU32LE(")
    s_pref = ts_src.index("function readPrefixedString(")
    ts_ns_snippet = (
        "const textDecoder = new TextDecoder();\n"
        "function asObj(v: unknown): Record<string, unknown> { return v && typeof v === 'object' && !Array.isArray(v) ? (v as Record<string, unknown>) : {}; }\n"
        + ts_src[s_u32:s_pref]
        + "\n"
        + ts_src[s_align:s_end]
        + f"\nconst hiNs = readU64BigInt(new Uint8Array({u64_hi}), 0);\n"
        + f"const loNs = readU64BigInt(new Uint8Array({u64_lo}), 0);\n"
        + f"const t1 = decodeRos2Cdr('geometry_msgs/msg/Twist', new Uint8Array({twist_bytes}), 1000000001n, '/cmd');\n"
        + f"const t2 = decodeRos2Cdr('geometry_msgs/msg/Twist', new Uint8Array({twist_bytes}), 1000000002n, '/cmd');\n"
        + f"const d2 = decodeRos2Cdr('control_msgs/msg/DynamicJointState', new Uint8Array({djs_ok}), hiNs, '/js');\n"
        + f"const d1 = decodeRos2Cdr('control_msgs/msg/DynamicJointState', new Uint8Array({djs_ok}), loNs, '/js');\n"
        + "const snap: Record<string, unknown>[] = [];\n"
        + "const merged = mergeSimultaneousRos2Frames([d2!, d1!], new Set([0, 1]), { speed: [], clearance: [] }, snap);\n"
        + "console.log(JSON.stringify({ t1: t1?.timestamp_ns, t2: t2?.timestamp_ns, mergedNs: merged.map((x) => x.timestamp_ns), snapNs: snap.map((x) => x.timestamp_ns) }));\n"
    )
    proc_ns = subprocess.run(
        ["node", "--experimental-strip-types", "--input-type=module-typescript", "-e", ts_ns_snippet],
        capture_output=True,
        text=True,
        timeout=20,
        check=True,
    )
    ns_out = json.loads(proc_ns.stdout.strip())
    assert ns_out["t1"] == 1_000_000_001 and ns_out["t2"] == 1_000_000_002
    assert ns_out["mergedNs"] == ["1700000000000000001", "1700000000000000002"]
    assert ns_out["snapNs"] == ["1700000000000000002", "1700000000000000001"]

    # R3-M05: real SQLite .db3 with reversed timestamps (id=1 ts=...002, id=2 ts=...001) preserves msgId recording order in rawActionSnapshot!
    import sqlite3 as _sqlite3
    import tempfile as _tempfile

    with _tempfile.NamedTemporaryFile(suffix=".db3") as _tf:
        _con = _sqlite3.connect(_tf.name)
        _con.execute("CREATE TABLE topics (id INTEGER PRIMARY KEY, name TEXT, type TEXT, serialization_format TEXT, offered_qos_profiles TEXT)")
        _con.execute("CREATE TABLE messages (id INTEGER PRIMARY KEY, topic_id INTEGER, timestamp INTEGER, data BLOB)")
        _con.execute("INSERT INTO topics VALUES (1, '/js', 'control_msgs/msg/DynamicJointState', 'cdr', '')")
        _d2_db = _build_dynamic_joint_state_cdr(sec=1, nsec=0, joint_names=["a"], interfaces=[(["velocity"], [2.0])])
        _d1_db = _build_dynamic_joint_state_cdr(sec=1, nsec=0, joint_names=["a"], interfaces=[(["velocity"], [1.0])])
        _con.execute("INSERT INTO messages VALUES (1, 1, ?, ?)", (1_700_000_000_000_000_002, _d2_db))
        _con.execute("INSERT INTO messages VALUES (2, 1, ?, ?)", (1_700_000_000_000_000_001, _d1_db))
        _con.commit()
        _con.close()
        _db_bytes = list(Path(_tf.name).read_bytes())
    ts_db_snippet = (
        "const textDecoder = new TextDecoder();\n"
        "const MAX_FRAMES = 50000;\n"
        "const MAX_TOTAL_UNCOMPRESSED_BYTES = 268435456;\n"
        "const INTERLOCK_TOPIC_KEYWORDS = ['estop', 'safety', 'override', 'interlock'];\n"
        "const NON_KINEMATIC_ROS2_SCHEMAS = new Set<string>();\n"
        "function asObj(v: unknown): Record<string, unknown> { return v && typeof v === 'object' && !Array.isArray(v) ? (v as Record<string, unknown>) : {}; }\n"
        + ts_src[s_u32:s_pref]
        + "\n"
        + ts_src[s_align:s_end]
        + f"\nconst dbBytes = new Uint8Array({_db_bytes});\n"
        + "const schemas = new Map<number, { name: string; encoding: string }>();\n"
        + "const channels = new Map<number, { topic: string; encoding: string; schemaId: number }>();\n"
        + "const rawFrames: Record<string, unknown>[] = [];\n"
        + "const ros2Indices = new Set<number>();\n"
        + "const stats: any = { binaryUndecoded: 0, skippedNonKinematic: 0, hasSkippableNonKinematic: false, undecodedCounts: new Map(), unsupportedEncodings: new Set(), evaluatedTopics: new Set(), truncatedFrames: false, allowNonKinematicTopics: false, totalBudget: { bytes: 0 }, depth: 0 };\n"
        + "parseRos2Db3Bytes(dbBytes, schemas, channels, rawFrames, ros2Indices, stats);\n"
        + "const dbSnap: Record<string, unknown>[] = [];\n"
        + "const dbMerged = mergeSimultaneousRos2Frames(rawFrames, ros2Indices, { speed: [], clearance: [] }, dbSnap);\n"
        + "console.log(JSON.stringify({ snap: dbSnap.map((f) => [f.timestamp_ns, f.action]), merged: dbMerged.map((f) => [f.timestamp_ns, f.action]) }));\n"
    )
    proc_db = subprocess.run(
        ["node", "--experimental-strip-types", "--input-type=module-typescript", "-e", ts_db_snippet],
        capture_output=True,
        text=True,
        timeout=20,
        check=True,
    )
    db_out = json.loads(proc_db.stdout.strip())
    assert db_out["snap"] == [["1700000000000000002", [2.0]], ["1700000000000000001", [1.0]]]
    assert db_out["merged"] == [["1700000000000000001", [1.0]], ["1700000000000000002", [2.0]]]


def test_round2_structural_regressions(tmp_path: Path) -> None:
    # R2-H01: stale kv from <position> MUST NOT hide explicit biasprm="0 -50 0" on <general>
    xml_stale = """<mujoco><default><position kp="50" kv="5"/></default>
      <worldbody><body name="b"><joint name="j"/></body></worldbody>
      <actuator><general joint="j" biasprm="0 -50 0"/></actuator></mujoco>"""
    p_stale = parse_sim_artifact(xml_stale, file_name="stale.xml")
    assert p_stale["actuators"][0]["kv"] == 0.0 and p_stale["actuators"][0]["kp"] == 50.0

    # R2-H02: muscle force="nan" flagged as non-finite
    xml_muscle = """<mujoco><worldbody><body name="b"><joint name="j"/></body></worldbody>
      <actuator><muscle joint="j" force="nan"/></actuator></mujoco>"""
    assert parse_sim_artifact(xml_muscle, file_name="m.xml")["non_finite_gains"] >= 1

    # R2-M01: position + velocity actuators on same joint pass SR03 cleanly
    xml_pair = """<mujoco><worldbody><body name="b"><joint name="j"/></body></worldbody>
      <actuator><position joint="j" kp="20"/><velocity joint="j" kv="4"/></actuator></mujoco>"""
    p_pair = parse_sim_artifact(xml_pair, file_name="pair.xml")
    assert p_pair["joints"] == ["j"] and p_pair["action_dim"] == 2
    sim_pair = {
        "file_name": "s.yaml", "format": "YAML Config", "physics_dt": 0.002, "decimation": None, "control_hz": None,
        "joints": ["j"], "joint_limits": [], "invalid_joint_limits": [], "non_finite_gains": 0, "issues": [],
        "kp": [], "kd": [], "action_scale": None, "angle_unit": "rad", "obs_dim": None, "action_dim": 2, "max_limit": None,
    }
    assert check_sim_to_real_configs(sim_pair, target_cfg=p_pair)["verdict"] == "PASS"

    # R2-M02: mixed joint + tendon actuators yield action_dim == 2
    xml_mix = """<mujoco><worldbody><body name="b"><joint name="j"/></body></worldbody>
      <actuator><motor joint="j"/><motor tendon="t"/></actuator></mujoco>"""
    assert parse_sim_artifact(xml_mix, file_name="mix.xml")["action_dim"] == 2

    # R2-H10: runtime coalescing MUST NOT mix joint 'b' velocity into joint 'a' state
    merged = _coalesce_runtime_frames([
        {"topic": "/state", "log_time": 1.0, "joint_names": ["a"], "joint_positions": [1.0]},
        {"topic": "/cmd", "log_time": 1.001, "signal_role": "command", "joint_names": ["b"], "command_velocities": [99.0]},
    ])
    assert len(merged) == 2

    # R2-H03: unknown op (Einsum) fails closed as PARTIAL
    g_ein = _pb_str(2, "ein") + _pb_field_ld(1, _pb_node("Einsum", ["X", "X"], ["Y"])) + _pb_field_ld(11, _pb_value_info("X", 1, [4096, 4096]))
    ein_bytes = _pb_field_varint(1, 7) + _pb_field_ld(7, g_ein) + _pb_field_ld(8, _pb_field_varint(2, 12))
    rep_ein = inspect_onnx_bytes("ein.onnx", ein_bytes)
    assert rep_ein.macs_status == "PARTIAL" and rep_ein.unestimated_node_count == 1

    # R2-H04: rank-2 dynamic dim [M, 3] stays unknown (never silently assumed 1!)
    w34 = struct.pack("<12f", *([0.1] * 12))
    g_dyn = (
        _pb_str(2, "dyn")
        + _pb_field_ld(1, _pb_node("MatMul", ["X", "W"], ["Y"]))
        + _pb_field_ld(5, _pb_tensor_proto("W", 1, [3, 4], w34))
        + _pb_field_ld(11, _pb_value_info("X", 1, ["M", 3]))
    )
    rep_dyn = inspect_onnx_bytes("dyn.onnx", _pb_field_varint(1, 7) + _pb_field_ld(7, g_dyn))
    assert rep_dyn.macs_status == "PARTIAL" and rep_dyn.unknown_shape_count >= 1

    # R2-L01: unknown codec does NOT recommend installing Zstandard
    h_unk = _format_cli_error(UnsupportedCompressionError("Unsupported MCAP chunk compression codec: 'zstd_custom'"))
    assert "install Zstandard" not in h_unk
    h_dep = _format_cli_error(MissingCodecDependencyError("MCAP chunk uses 'zstd' compression"))
    assert "worldflux-cli[zstd]" in h_dep

    # R2-M05: simultaneous live activation memory > VRAM budget on Add(4.8GB, 4.8GB)
    g_add = (
        _pb_str(2, "add")
        + _pb_field_ld(1, _pb_node("Add", ["X", "B"], ["Y"]))
        + _pb_field_ld(11, _pb_value_info("X", 1, [1, 200, 1000, 6000]))
        + _pb_field_ld(11, _pb_value_info("B", 1, [1, 200, 1000, 6000]))
    )
    p_add = tmp_path / "add_big.onnx"
    p_add.write_bytes(_pb_field_varint(1, 7) + _pb_field_ld(7, g_add))
    lat_add = _estimate_onnx_latency(p_add, "orin-nano", 1)
    assert lat_add["vram_within_budget"] is False and lat_add["within_budget"] is False


def test_round3_structural_regressions(tmp_path: Path) -> None:
    # R3-H01: custom domain using standard op name MUST fail closed as PARTIAL
    g_dom = (
        _pb_str(2, "dom")
        + _pb_field_ld(1, _pb_node("Relu", ["X"], ["Y"]) + _pb_str(7, "robot.ops"))
        + _pb_field_ld(11, _pb_value_info("X", 1, [2, 4]))
    )
    rep_dom = inspect_onnx_bytes("dom.onnx", _pb_field_varint(1, 7) + _pb_field_ld(7, g_dom))
    assert rep_dom.macs_status == "PARTIAL" and rep_dom.unestimated_node_count == 1

    # R3-H02: rank-4 dynamic leading dim [T,1,2,3] MUST NOT silently become 1
    w34 = struct.pack("<12f", *([0.1] * 12))
    g_r4 = (
        _pb_str(2, "r4")
        + _pb_field_ld(1, _pb_node("MatMul", ["X", "W"], ["Y"]))
        + _pb_field_ld(5, _pb_tensor_proto("W", 1, [3, 4], w34))
        + _pb_field_ld(11, _pb_value_info("X", 1, ["T", 1, 2, 3]))
    )
    rep_r4 = inspect_onnx_bytes("r4.onnx", _pb_field_varint(1, 7) + _pb_field_ld(7, g_r4))
    assert rep_r4.macs_status == "PARTIAL" and rep_r4.unknown_shape_count >= 1

    # R3-H06: two distinct command topics targeting the same joint MUST BOTH be preserved
    merged_cmds = _coalesce_runtime_frames([
        {"topic": "/planner", "log_time": 1.0, "signal_role": "command", "joint_names": ["b"], "command_velocities": [1.0]},
        {"topic": "/command", "log_time": 1.001, "signal_role": "command", "joint_names": ["b"], "command_velocities": [99.0]},
    ])
    assert len(merged_cmds) == 2 and merged_cmds[1]["command_velocities"] == [99.0]

    # R3-M01: fixed tendon damping (direct AND inherited from <default><tendon>) AND tendon position+velocity pair ALL pass SR03
    for tend_xml in (
        '<mujoco><worldbody><body><joint name="j" damping="0"/></body></worldbody>'
        '<tendon><fixed name="t" damping="2"><joint joint="j" coef="1"/></fixed></tendon>'
        '<actuator><position tendon="t" kp="20"/></actuator></mujoco>',
        '<mujoco><default><tendon damping="2"/></default><worldbody><body><joint name="j" damping="0"/></body></worldbody>'
        '<tendon><fixed name="t"><joint joint="j" coef="1"/></fixed></tendon>'
        '<actuator><position tendon="t" kp="20"/></actuator></mujoco>',
        '<mujoco><worldbody><body><joint name="j" damping="0"/></body></worldbody>'
        '<tendon><fixed name="t"><joint joint="j" coef="1"/></fixed></tendon>'
        '<actuator><position tendon="t" kp="20"/><velocity tendon="t" kv="4"/></actuator></mujoco>',
    ):
        pt = parse_sim_artifact(tend_xml, file_name="t.xml")
        sim_t = {
            "file_name": "s.yaml", "format": "YAML Config", "physics_dt": 0.002, "decimation": None, "control_hz": None,
            "joints": [], "joint_limits": [], "invalid_joint_limits": [], "non_finite_gains": 0, "issues": [],
            "kp": [], "kd": [], "action_scale": None, "angle_unit": "rad", "obs_dim": None, "action_dim": pt["action_dim"], "max_limit": None,
        }
        assert check_sim_to_real_configs(sim_t, target_cfg=pt)["verdict"] == "PASS"

    # R3-M02: MatMul input + output live activation VRAM exceeds orin-nano 8 GiB
    g_mm = (
        _pb_str(2, "mm")
        + _pb_field_ld(1, _pb_node("MatMul", ["X", "W"], ["Y"]))
        + _pb_field_ld(5, _pb_tensor_proto("W", 1, [1, 1], struct.pack("<f", 1.0)))
        + _pb_field_ld(11, _pb_value_info("X", 1, [1_200_000_000, 1]))
    )
    p_mm = tmp_path / "mm_big.onnx"
    p_mm.write_bytes(_pb_field_varint(1, 7) + _pb_field_ld(7, g_mm))
    lat_mm = _estimate_onnx_latency(p_mm, "orin-nano", 1)
    assert lat_mm["estimated_activation_bytes"] >= 9_600_000_000 and lat_mm["within_budget"] is False

    # R3-M02: Flatten -> MatMul MUST retain input + output live activation VRAM (> 8 GiB orin-nano)
    g_fm = (
        _pb_str(2, "fm")
        + _pb_field_ld(1, _pb_node("Flatten", ["X"], ["A"], [_pb_attr_int("axis", 1)]))
        + _pb_field_ld(1, _pb_node("MatMul", ["A", "W"], ["Y"]))
        + _pb_field_ld(5, _pb_tensor_proto("W", 1, [1, 1], struct.pack("<f", 1.0)))
        + _pb_field_ld(11, _pb_value_info("X", 1, [1_200_000_000, 1, 1]))
    )
    p_fm = tmp_path / "fm_big.onnx"
    p_fm.write_bytes(_pb_field_varint(1, 7) + _pb_field_ld(7, g_fm))
    lat_fm = _estimate_onnx_latency(p_fm, "orin-nano", 1)
    assert lat_fm["estimated_activation_bytes"] >= 9_600_000_000 and lat_fm["within_budget"] is False

    # R3-M02: Squeeze -> MatMul MUST also retain input + output live activation VRAM (> 8 GiB orin-nano)
    g_sm = (
        _pb_str(2, "sm")
        + _pb_field_ld(1, _pb_node("Squeeze", ["X"], ["A"]))
        + _pb_field_ld(1, _pb_node("MatMul", ["A", "W"], ["Y"]))
        + _pb_field_ld(5, _pb_tensor_proto("W", 1, [1, 1], struct.pack("<f", 1.0)))
        + _pb_field_ld(11, _pb_value_info("X", 1, [1_200_000_000, 1, 1]))
    )
    p_sm = tmp_path / "sm_big.onnx"
    p_sm.write_bytes(_pb_field_varint(1, 11) + _pb_field_ld(7, g_sm))
    lat_sm = _estimate_onnx_latency(p_sm, "orin-nano", 1)
    assert lat_sm["estimated_activation_bytes"] >= 9_600_000_000 and lat_sm["within_budget"] is False

    # R3-H03: Python runtime decoder preserves sparse interface_values!
    sparse_cdr = _build_dynamic_joint_state_cdr(sec=1, nsec=0, joint_names=["a", "b"], interfaces=[([], []), (["position"], [7.0])])
    rt_sp = _decode_ros2_runtime_cdr("control_msgs/msg/DynamicJointState", sparse_cdr, 1_000_000_000, topic="/djs")
    assert rt_sp is not None and rt_sp["interface_values"] == {"b": {"position": 7.0}}

    # R3-M03: Reshape allowzero=1 with [2,3] -> [0,3] MUST fail closed as PARTIAL
    g_rz = (
        _pb_str(2, "rz")
        + _pb_field_ld(1, _pb_node("Reshape", ["X", "S"], ["Y"], [_pb_attr_int("allowzero", 1)]))
        + _pb_field_ld(5, _pb_tensor_proto("S", 7, [2], struct.pack("<2q", 0, 3)))
        + _pb_field_ld(11, _pb_value_info("X", 1, [2, 3]))
    )
    rep_rz = inspect_onnx_bytes("rz.onnx", _pb_field_varint(1, 14) + _pb_field_ld(7, g_rz))
    assert rep_rz.macs_status == "PARTIAL"

    # R3-M04: com.microsoft::QLinearGlobalAveragePool channels_last=1 -> [1,1,1,3] -> MatMul(W[3,4]) = 12 MACs
    w_nhwc = struct.pack("<12f", *([0.1] * 12))
    g_nhwc = (
        _pb_str(2, "nhwc")
        + _pb_field_ld(
            1,
            _pb_node("QLinearGlobalAveragePool", ["X", "xs", "xz", "ys", "yz"], ["P"], [_pb_attr_int("channels_last", 1)])
            + _pb_str(7, "com.microsoft"),
        )
        + _pb_field_ld(1, _pb_node("DequantizeLinear", ["P", "ys", "yz"], ["F"]))
        + _pb_field_ld(1, _pb_node("MatMul", ["F", "W"], ["Y"]))
        + _pb_field_ld(5, _pb_tensor_proto("W", 1, [3, 4], w_nhwc))
        + _pb_field_ld(5, _pb_tensor_proto("xs", 1, [], struct.pack("<f", 1.0)))
        + _pb_field_ld(5, _pb_tensor_proto("xz", 2, [], b"\x00"))
        + _pb_field_ld(5, _pb_tensor_proto("ys", 1, [], struct.pack("<f", 1.0)))
        + _pb_field_ld(5, _pb_tensor_proto("yz", 2, [], b"\x00"))
        + _pb_field_ld(11, _pb_value_info("X", 2, [1, 2, 2, 3]))
    )
    rep_nhwc = inspect_onnx_bytes("nhwc.onnx", _pb_field_varint(1, 7) + _pb_field_ld(7, g_nhwc))
    assert rep_nhwc.macs_status == "COMPLETE" and rep_nhwc.macs_by_precision == {"fp32": 12}

    # R3-L01: supports_force=False NEVER suggests --force
    h_no_force = _format_cli_error(FileExistsError("exists"), supports_force=False)
    assert "--force" not in h_no_force
    h_force = _format_cli_error(FileExistsError("exists"), supports_force=True)
    assert "--force" in h_force


# ---------------------------------------------------------------------------
# Version, CLI --format contract (all 5 commands), and truthful error hints
# ---------------------------------------------------------------------------


def test_version_is_3_4_0() -> None:
    assert __version__ == "3.10.0"


@pytest.mark.parametrize("cmd", ["audit", "diff", "batch", "check-input", "chunk-audit", "curate", "runtime-audit", "sim-check"])
def test_cli_contract_uniform_format_flag(cmd: str) -> None:
    parser = build_parser()
    sub = next(a for a in parser._actions if a.__class__.__name__ == "_SubParsersAction")
    opts = {opt for act in sub.choices[cmd]._actions for opt in act.option_strings}
    assert "--format" in opts, f"{cmd} must accept --format json|text"


@pytest.mark.parametrize(
    ("cmd", "args_tail"),
    [
        ("sim-check", ["{cfg}"]),
        ("curate", ["{jsonl}"]),
        ("chunk-audit", ["{jsonl}"]),
        ("runtime-audit", ["{jsonl}"]),
        ("check-input", ["{mcap}", "--contract", "{contract}"]),
    ],
)
def test_all_five_commands_accept_format_json_and_reject_conflict(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], cmd: str, args_tail: list[str]
) -> None:
    cfg = tmp_path / "env.yaml"
    cfg.write_text("physics_dt: 0.002\ndecimation: 10\njoint_names: [j1, j2]\n", encoding="utf-8")
    jsonl = tmp_path / "r.jsonl"
    jsonl.write_text(
        "\n".join(json.dumps({"timestamp": i * 0.05, "episode_index": 0, "observation.state": [0.1, 0.2], "action": [0.1, 0.2]}) for i in range(6)) + "\n",
        encoding="utf-8",
    )
    # Build a real spec-compliant MCAP v0 containing Header + Schema + Channel + 1 Twist Message + DataEnd + Footer!
    def _mcap_rec(op: int, payload: bytes) -> bytes:
        return bytes([op]) + struct.pack("<Q", len(payload)) + payload

    def _mcap_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<I", len(b)) + b

    mcap_magic = b"\x89MCAP0\r\n"
    hdr_rec = _mcap_rec(0x01, _mcap_str("ros2") + _mcap_str("wflux-test"))
    sch_rec = _mcap_rec(0x03, struct.pack("<H", 1) + _mcap_str("geometry_msgs/msg/Twist") + _mcap_str("ros2msg") + _mcap_str(""))
    ch_rec = _mcap_rec(0x04, struct.pack("<HH", 1, 1) + _mcap_str("/cmd_vel") + _mcap_str("cdr") + struct.pack("<I", 0))
    twist_cdr = b"\x00\x01\x00\x00" + struct.pack("<6d", 0.5, 0.0, 0.0, 0.0, 0.0, 0.0)
    msg_rec = _mcap_rec(0x05, struct.pack("<HIQQ", 1, 0, 1_000_000_000, 1_000_000_000) + twist_cdr)
    data_end = _mcap_rec(0x0F, struct.pack("<I", 0))
    body_mcap = hdr_rec + sch_rec + ch_rec + msg_rec + data_end
    footer_rec = _mcap_rec(0x02, struct.pack("<QQI", 0, 0, 0))
    mcap = tmp_path / "tiny.mcap"
    mcap.write_bytes(mcap_magic + body_mcap + footer_rec + mcap_magic)
    contract = tmp_path / "c.json"
    contract.write_text(
        json.dumps(
            {
                "schemaVersion": "wf-mcap-input-contract-v1",
                "required": {
                    "/cmd_vel": {
                        "schema": "geometry_msgs/msg/Twist",
                        "encoding": "cdr",
                        "clock": "log_time",
                        "min_messages": 1,
                    }
                },
                "optional": {},
            }
        ),
        encoding="utf-8",
    )
    expanded = [a.format(cfg=cfg, jsonl=jsonl, mcap=mcap, contract=contract) for a in args_tail]

    rc_ok = run_cli([cmd, *expanded, "--format", "json"])
    out = capsys.readouterr().out
    parsed_out = json.loads(out)
    assert parsed_out, f"{cmd} --format json did not emit valid JSON"
    if cmd == "check-input":
        # Real valid MCAP + valid contract MUST exit 0 PASS (R3-L02)!
        assert rc_ok == 0 and parsed_out["status"] == "PASS", f"unexpected check-input result: {parsed_out}"
    else:
        assert rc_ok == 0, f"{cmd} --format json returned unexpected rc={rc_ok}"

    rc_conflict = run_cli([cmd, *expanded, "--json", "--format", "text"])
    assert rc_conflict == 2
    assert "cannot be combined" in capsys.readouterr().err


def test_error_hints_typed_and_truthful() -> None:
    # L-01: Zip-bomb zstd error NEVER says install Zstandard
    h_bomb = _format_cli_error(ValueError("MCAP zstd chunk exceeds maximum uncompressed size quota (Zip-bomb guard)."))
    assert "install Zstandard" not in h_bomb and "quota" in h_bomb.lower()

    # L-01: Typed MissingCodecDependencyError DOES recommend install
    h_miss_zstd = _format_cli_error(MissingCodecDependencyError("MCAP chunk uses 'zstd' compression"))
    assert "worldflux-cli[zstd]" in h_miss_zstd

    # L-02: unsupported extension, batch empty, already-installed pyarrow
    h_ext = _format_cli_error(ValueError("Unsupported output extension: .parquet"))
    assert ".jsonl" in h_ext and "install Parquet" not in h_ext

    h_batch = _format_cli_error(ValueError("No .mcap, .db3, .bag, .parquet, .jsonl, .csv, or .json files found for batch audit."))
    assert "regular supported rollout files" in h_batch and "install Parquet" not in h_batch

    with patch("importlib.util.find_spec", return_value=object()):
        h_installed = _format_cli_error(ValueError("Invalid parquet footer magic bytes"))
        assert "install Parquet" not in h_installed

    with patch("importlib.util.find_spec", return_value=None):
        h_missing = _format_cli_error(ModuleNotFoundError("No module named 'pyarrow'"))
        assert "worldflux-cli[parquet]" in h_missing


def test_json_encoded_std_msgs_string_not_skipped_when_allow_non_kinematic() -> None:
    """Explicit JSON telemetry wrapped in std_msgs/String must decode even with allow_non_kinematic_topics=True,
    while CDR std_msgs/msg/String is skipped and CDR sensor_msgs/msg/PointCloud2 remains fail-closed."""
    from worldflux_cli.mcap_parser import parse_container_bytes

    def _mcap_rec(op: int, payload: bytes) -> bytes:
        return bytes([op]) + struct.pack("<Q", len(payload)) + payload

    def _mcap_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<I", len(b)) + b

    magic = b"\x89MCAP0\r\n"
    hdr = _mcap_rec(0x01, _mcap_str("ros2") + _mcap_str("wflux-test"))
    s_json = _mcap_rec(0x03, struct.pack("<H", 1) + _mcap_str("std_msgs/String") + _mcap_str("json") + _mcap_str(""))
    s_pcd = _mcap_rec(0x03, struct.pack("<H", 2) + _mcap_str("sensor_msgs/msg/PointCloud2") + _mcap_str("ros2msg") + _mcap_str(""))
    s_str_cdr = _mcap_rec(0x03, struct.pack("<H", 3) + _mcap_str("std_msgs/msg/String") + _mcap_str("ros2msg") + _mcap_str(""))
    c_json = _mcap_rec(0x04, struct.pack("<HH", 1, 1) + _mcap_str("/hri") + _mcap_str("json") + struct.pack("<I", 0))
    c_pcd = _mcap_rec(0x04, struct.pack("<HH", 2, 2) + _mcap_str("/points") + _mcap_str("cdr") + struct.pack("<I", 0))
    c_str_cdr = _mcap_rec(0x04, struct.pack("<HH", 3, 3) + _mcap_str("/desc") + _mcap_str("cdr") + struct.pack("<I", 0))
    m_json = _mcap_rec(0x05, struct.pack("<HIQQ", 1, 0, 100_000_000, 100_000_000) + b'{"ego_speed_mps":0.4,"nearest_human_dist_m":1.6}')
    m_pcd = _mcap_rec(0x05, struct.pack("<HIQQ", 2, 0, 200_000_000, 200_000_000) + b"\x00\x01\x00\x00\xca\xfe")
    m_str_cdr = _mcap_rec(0x05, struct.pack("<HIQQ", 3, 0, 300_000_000, 300_000_000) + b"\x00\x01\x00\x00\x03\x00\x00\x00hi\x00")
    data_end = _mcap_rec(0x0F, struct.pack("<I", 0))
    footer = _mcap_rec(0x02, struct.pack("<QQI", 0, 0, 0))
    blob = magic + hdr + s_json + s_pcd + s_str_cdr + c_json + c_pcd + c_str_cdr + m_json + m_pcd + m_str_cdr + data_end + footer + magic

    parsed = parse_container_bytes(blob, allow_non_kinematic_topics=True)
    assert len(parsed.clean_frames) == 1
    assert parsed.clean_frames[0]["ego_speed_mps"] == 0.4
    assert parsed.skipped_non_kinematic_count == 1
    assert parsed.undecoded_message_count == 1
    assert parsed.undecoded_topics == ["/points (sensor_msgs/msg/PointCloud2) x1"]

    if TS_PARSER.exists() and subprocess.run(["which", "node"], capture_output=True).returncode == 0:
        ts_src = TS_PARSER.read_text(encoding="utf-8")
        s_align = ts_src.index("function cdrAlign(")
        s_end = ts_src.index("function ros1ReadStr(")
        ts_json_snip = (
            "const textDecoder = new TextDecoder();\n"
            "const MAX_FRAMES = 50000;\n"
            "const INTERLOCK_TOPIC_KEYWORDS = ['estop', 'safety', 'override', 'interlock'];\n"
            "const NON_KINEMATIC_ROS2_SCHEMAS = new Set(['std_msgs/msg/string', 'std_msgs/string']);\n"
            "function asObj(v: unknown): Record<string, unknown> { return v && typeof v === 'object' && !Array.isArray(v) ? (v as Record<string, unknown>) : {}; }\n"
            "function sanitizeNonFiniteJsonWithCount(t: string) { return { text: t, nonFiniteCount: 0 }; }\n"
            + ts_src[s_align:s_end]
            + "\nconst frames: Record<string, unknown>[] = [];\n"
            + "const idx = new Set<number>();\n"
            + "const stats: any = { binaryUndecoded: 0, skippedNonKinematic: 0, hasSkippableNonKinematic: false, undecodedCounts: new Map(), unsupportedEncodings: new Set(), evaluatedTopics: new Set(), truncatedFrames: false, allowNonKinematicTopics: true, totalBudget: { bytes: 0 }, depth: 0 };\n"
            + "ingestRos2Message('/hri', 1, 'std_msgs/String', 'json', new TextEncoder().encode('{\"ego_speed_mps\":0.4,\"nearest_human_dist_m\":1.6}'), 100000000n, frames, idx, stats);\n"
            + "ingestRos2Message('/desc', 3, 'std_msgs/msg/String', 'cdr', new Uint8Array([0,1,0,0,3,0,0,0,104,105,0]), 300000000n, frames, idx, stats);\n"
            + "ingestRos2Message('/points', 2, 'sensor_msgs/msg/PointCloud2', 'cdr', new Uint8Array([0,1,0,0,0xca,0xfe]), 200000000n, frames, idx, stats);\n"
            + "console.log(JSON.stringify({ nFrames: frames.length, speed: frames[0]?.ego_speed_mps, skipped: stats.skippedNonKinematic, undecoded: stats.binaryUndecoded, undecodedTopics: Array.from(stats.undecodedCounts.keys()) }));\n"
        )
        proc = subprocess.run(
            ["node", "--experimental-strip-types", "--input-type=module-typescript", "-e", ts_json_snip],
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        )
        res = json.loads(proc.stdout.strip())
        assert res == {
            "nFrames": 1,
            "speed": 0.4,
            "skipped": 1,
            "undecoded": 1,
            "undecodedTopics": ["/points (sensor_msgs/msg/PointCloud2)"],
        }

