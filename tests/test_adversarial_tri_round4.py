"""Round 4 adversarial regression tests for ROS 2 ZOH/REP-117, gate coverage, ONNX drift, and compliance precision."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys

import pytest

CLI_SRC = Path(__file__).resolve().parents[1] / "src"
if str(CLI_SRC) not in sys.path:
    sys.path.insert(0, str(CLI_SRC))

REPO_ROOT = Path(__file__).resolve().parents[3]
SAMPLES = REPO_ROOT / "landing-page" / "public" / "samples"

from worldflux_cli import (  # noqa: E402
    POLICY_PROFILES,
    audit_bytes,
    evaluate_substantial_modification,
)
from worldflux_cli.cli import main  # noqa: E402
from worldflux_cli.evaluator import diff_reports  # noqa: E402
from worldflux_cli.onnx_inspector import inspect_onnx_bytes  # noqa: E402
from worldflux_cli.samples import PRESETS  # noqa: E402


def _pstr(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<I", len(raw)) + raw


def _pbytes(b: bytes) -> bytes:
    return struct.pack("<I", len(b)) + b


def _rec(op: int, body: bytes) -> bytes:
    return bytes([op]) + struct.pack("<Q", len(body)) + body


def _mcap_envelope(records: list[bytes]) -> bytes:
    magic = b"\x89MCAP0\r\n"
    hdr = _rec(0x01, _pstr("ros2") + _pstr("r4"))
    end = _rec(0x0F, struct.pack("<I", 0)) + _rec(0x02, struct.pack("<QQI", 0, 0, 0)) + magic
    return magic + hdr + b"".join(records) + end


def _cdr_pad(buf: bytearray, align: int) -> None:
    rem = len(buf) % align
    if rem:
        buf.extend(b"\x00" * (align - rem))


def _cdr_str(buf: bytearray, text: str) -> None:
    _cdr_pad(buf, 4)
    raw = text.encode("utf-8") + b"\x00"
    buf.extend(struct.pack("<I", len(raw)))
    buf.extend(raw)


def _cdr_header(buf: bytearray, sec: int, nsec: int, frame_id: str = "base_link") -> None:
    _cdr_pad(buf, 4)
    buf.extend(struct.pack("<iI", sec, nsec))
    _cdr_str(buf, frame_id)


def _cdr_odometry(sec: int, nsec: int, vx: float, px: float = 0.0) -> bytes:
    buf = bytearray()
    _cdr_header(buf, sec, nsec)
    _cdr_str(buf, "base_link")
    _cdr_pad(buf, 8)
    buf.extend(struct.pack("<7d", px, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0))
    buf.extend(struct.pack("<36d", *([0.0] * 36)))
    buf.extend(struct.pack("<6d", vx, 0.0, 0.0, 0.0, 0.0, 0.0))
    return b"\x00\x01\x00\x00" + bytes(buf)


def _cdr_laserscan(sec: int, nsec: int, rmin: float, rmax: float, ranges: list[float]) -> bytes:
    buf = bytearray()
    _cdr_header(buf, sec, nsec, "laser")
    _cdr_pad(buf, 4)
    buf.extend(struct.pack("<7f", -1.5, 1.5, 0.1, 0.0, 0.01, rmin, rmax))
    buf.extend(struct.pack("<I", len(ranges)))
    buf.extend(struct.pack(f"<{len(ranges)}f", *ranges))
    return b"\x00\x01\x00\x00" + bytes(buf)


def _cdr_joint_state_empty_pos(sec: int, nsec: int, velocities: list[float]) -> bytes:
    buf = bytearray()
    _cdr_header(buf, sec, nsec)
    _cdr_pad(buf, 4)
    buf.extend(struct.pack("<I", 0))  # name length = 0
    _cdr_pad(buf, 4)
    buf.extend(struct.pack("<I", 0))  # position length = 0
    _cdr_pad(buf, 4)
    buf.extend(struct.pack("<I", len(velocities)))  # velocity length
    _cdr_pad(buf, 8)
    buf.extend(struct.pack(f"<{len(velocities)}d", *velocities))
    return b"\x00\x01\x00\x00" + bytes(buf)


def _pb_varint(v: int) -> bytes:
    uv = v & ((1 << 64) - 1) if v < 0 else v
    out = bytearray()
    while True:
        b = uv & 0x7F
        uv >>= 7
        if uv:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _pb_ld(fn: int, data: bytes) -> bytes:
    return _pb_varint((fn << 3) | 2) + _pb_varint(len(data)) + data


def _pb_int(fn: int, val: int) -> bytes:
    return _pb_varint((fn << 3) | 0) + _pb_varint(val)


def _wrap_onnx(graph_body: bytes, extra_model_fields: bytes = b"") -> bytes:
    return _pb_int(1, 8) + _pb_ld(2, b"r4_test") + _pb_ld(7, graph_body) + extra_model_fields


def _node(op_type: str = "Relu") -> bytes:
    return _pb_ld(4, op_type.encode("utf-8"))


def _run_node_ts(script: str) -> str:
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    proc = subprocess.run(
        [node, "--experimental-strip-types", "--input-type=module", "-e", script],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"Node TS failed:\n{proc.stderr}\n{proc.stdout}"
    return proc.stdout.strip()


def test_r4_rep117_neginf_laserscan_and_100ms_zoh_fusion_parity() -> None:
    s_odom = _rec(0x03, struct.pack("<H", 1) + _pstr("nav_msgs/msg/Odometry") + _pstr("ros2msg") + _pbytes(b""))
    s_scan = _rec(0x03, struct.pack("<H", 2) + _pstr("sensor_msgs/msg/LaserScan") + _pstr("ros2msg") + _pbytes(b""))
    c_odom = _rec(0x04, struct.pack("<HH", 1, 1) + _pstr("/odom") + _pstr("cdr") + struct.pack("<I", 0))
    c_scan = _rec(0x04, struct.pack("<HH", 2, 2) + _pstr("/scan") + _pstr("cdr") + struct.pack("<I", 0))

    # Out-of-phase 90ms offset (< 100ms ZOH window): Odometry @ 1.000s (1.75 m/s) + LaserScan -Inf @ 1.090s (eff_rmin = 0.25m)
    m_odom = _rec(0x05, struct.pack("<HIQQ", 1, 0, 1_000_000_000, 1_000_000_000) + _cdr_odometry(1, 0, 1.75))
    m_scan = _rec(0x05, struct.pack("<HIQQ", 2, 0, 1_090_000_000, 1_090_000_000) + _cdr_laserscan(1, 90_000_000, 0.25, 10.0, [float("-inf"), 3.2]))
    mcap_bytes = _mcap_envelope([s_odom, s_scan, c_odom, c_scan, m_odom, m_scan])

    rep = audit_bytes("rep117_zoh.mcap", mcap_bytes)
    assert rep.min_clearance_m == pytest.approx(0.25, abs=1e-4)
    p01 = next(a for a in rep.axioms if a.code == "P01")
    p03 = next(a for a in rep.axioms if a.code == "P03")
    assert p01.status == "FAIL"
    assert p03.status == "FAIL"

    # Empty JointState positions with non-empty velocity (TS empty n === 0 fix)
    s_js = _rec(0x03, struct.pack("<H", 3) + _pstr("sensor_msgs/msg/JointState") + _pstr("ros2msg") + _pbytes(b""))
    c_js = _rec(0x04, struct.pack("<HH", 3, 3) + _pstr("/joint_states") + _pstr("cdr") + struct.pack("<I", 0))
    m_js = _rec(0x05, struct.pack("<HIQQ", 3, 0, 1_000_000_000, 1_000_000_000) + _cdr_joint_state_empty_pos(1, 0, [0.4, -0.2]))
    js_mcap = _mcap_envelope([s_js, c_js, m_js])
    rep_js = audit_bytes("js_vel_only.mcap", js_js := js_mcap)
    assert rep_js.frame_count >= 1

    _run_node_ts(
        "import assert from 'node:assert/strict';"
        "import { auditFileBuffer } from './landing-page/app/audit/mcap-browser-parser.ts';"
        f"const rep = await auditFileBuffer('rep117_zoh.mcap', new Uint8Array({list(mcap_bytes)}).buffer);"
        "assert.ok(Math.abs(rep.minClearanceM - 0.25) < 1e-4);"
        "assert.equal(rep.axioms.find((a) => a.code === 'P01').status, 'FAIL');"
        "assert.equal(rep.axioms.find((a) => a.code === 'P03').status, 'FAIL');"
        f"assert.equal(rep.reportSha256, '{rep.report_sha256}');"
        f"const rjs = await auditFileBuffer('js_vel_only.mcap', new Uint8Array({list(js_js)}).buffer);"
        "assert.ok(rjs.frameCount >= 1);"
    )


def test_r4_p06_single_frame_nan_and_diff_modgate_incomplete_decode() -> None:
    nan_single = b'{"episode_index": 0, "frame_index": 0, "timestamp": 0.0, "action": [NaN, 0.2]}\n'
    rep_nan = audit_bytes("nan_single.jsonl", nan_single)
    p06 = next(a for a in rep_nan.axioms if a.code == "P06")
    assert p06.status == "FAIL"
    assert rep_nan.passed is False

    # Base passes cleanly while candidate has 1 corrupt JSONL line -> diff and mod-gate must fail closed
    clean_base = b'{"ego_speed_mps": 0.4, "nearest_human_dist_m": 2.0}\n{"ego_speed_mps": 0.4, "nearest_human_dist_m": 2.0}\n'
    corrupt_cand = clean_base + b"{corrupt json\n"
    rb = audit_bytes("base.jsonl", clean_base)
    rc = audit_bytes("cand.jsonl", corrupt_cand)
    assert rb.passed is True
    assert rc.corrupt_line_count == 1
    assert rc.passed is False

    d = diff_reports(rb, rc)
    assert d.regression_detected is True

    mod = evaluate_substantial_modification(
        baseline_bytes=clean_base,
        candidate_bytes=corrupt_cand,
        baseline_name="base.jsonl",
        candidate_name="cand.jsonl",
        policy=POLICY_PROFILES["iso15066"],
    )
    assert mod.verdict == "SUBSTANTIAL_MODIFICATION_CE_TRIGGER"

    _run_node_ts(
        "import assert from 'node:assert/strict';"
        "import { auditFileBuffer, diffAuditReports, evaluateSubstantialModificationBrowser, SAFETY_POLICY_PRESETS } from './landing-page/app/audit/mcap-browser-parser.ts';"
        f"const rnan = await auditFileBuffer('nan_single.jsonl', new Uint8Array({list(nan_single)}).buffer);"
        "assert.equal(rnan.axioms.find((a) => a.code === 'P06').status, 'FAIL');"
        "assert.equal(rnan.passed, false);"
        f"const rb = await auditFileBuffer('base.jsonl', new Uint8Array({list(clean_base)}).buffer);"
        f"const rc = await auditFileBuffer('cand.jsonl', new Uint8Array({list(corrupt_cand)}).buffer);"
        "assert.equal(rc.corruptLineCount, 1); assert.equal(rc.passed, false);"
        "const diff = diffAuditReports(rb, rc); assert.equal(diff.regressionDetected, true);"
        f"const mod = await evaluateSubstantialModificationBrowser(new Uint8Array({list(clean_base)}).buffer, new Uint8Array({list(corrupt_cand)}).buffer, 'base.jsonl', 'cand.jsonl', SAFETY_POLICY_PRESETS.iso15066);"
        "assert.equal(mod.verdict, 'SUBSTANTIAL_MODIFICATION_CE_TRIGGER');"
    )


def test_r4_audit_gate_coverage_and_inspect_verify_perturb(tmp_path: Path, capsys) -> None:
    # Partial 1/12 log must fail audit-gate with INSUFFICIENT_COVERAGE
    partial_p = tmp_path / "partial_one.jsonl"
    partial_p.write_text('{"timestamp": 0.0, "nearest_human_dist_m": 2.0}\n', encoding="utf-8")
    rc = main(["audit-gate", str(partial_p), "--min-evaluated", "12"])
    assert rc == 2
    gate_out = json.loads(capsys.readouterr().out)
    assert gate_out["verdict"] == "INSUFFICIENT_COVERAGE"

    # inspect --perturb must be rejected on .onnx files (exit 2)
    onnx_p = tmp_path / "policy.onnx"
    onnx_p.write_bytes(_wrap_onnx(_pb_ld(1, _node("MatMul"))))
    assert main(["inspect", str(onnx_p), "--perturb", "blind-corner"]) == 2
    capsys.readouterr()

    # verify --perturb with counterfactual receipt reproduces exact report_sha256
    log_p = tmp_path / "hard.jsonl"
    _, hard_txt = PRESETS["hardened-vla"]
    log_p.write_text(hard_txt, encoding="utf-8")
    receipt_p = tmp_path / "cf_receipt.json"
    assert main(["audit", str(log_p), "--perturb", "blind-corner,wet-floor", "--json", str(receipt_p)]) == 0
    capsys.readouterr()

    assert main(["verify", str(log_p), "--receipt", str(receipt_p)]) == 0
    ver_out = json.loads(capsys.readouterr().out)
    assert ver_out["matched"] is True
    assert set(ver_out["perturbations"]) == {"blind-corner", "wet-floor"}


def test_r4_onnx_field25_function_drift_bf16_int32_fp8_and_round_hu() -> None:
    # Field 25 ModelProto FunctionProto drift
    base_onnx = _wrap_onnx(_pb_ld(1, _node("Relu")))
    fn25 = _pb_ld(25, _pb_ld(1, b"CustomSafetyOp") + _pb_ld(5, _node("Tanh")))
    drift_onnx = _wrap_onnx(_pb_ld(1, _node("Relu")), extra_model_fields=fn25)
    r_base = inspect_onnx_bytes("base.onnx", base_onnx)
    r_drift = inspect_onnx_bytes("drift.onnx", drift_onnx)
    assert r_base.weights_sha256 != r_drift.weights_sha256

    # bfloat16 in int32_data (field 5) NaN check + fp8 e4m3fn NaN raw_data check
    t_bf16_i32 = _pb_ld(1, _pb_int(1, 2)) + _pb_int(2, 16) + _pb_ld(5, _pb_varint(0x3F80) + _pb_varint(0x7FC0))
    onnx_bf16 = _wrap_onnx(_pb_ld(1, _node()) + _pb_ld(5, t_bf16_i32))
    assert inspect_onnx_bytes("bf16_i32.onnx", onnx_bf16).nan_inf_weight_count == 1

    t_fp8 = _pb_ld(1, _pb_int(1, 2)) + _pb_int(2, 17) + _pb_ld(9, bytes([0x38, 0x7F]))
    onnx_fp8 = _wrap_onnx(_pb_ld(1, _node()) + _pb_ld(5, t_fp8))
    assert inspect_onnx_bytes("fp8.onnx", onnx_fp8).nan_inf_weight_count == 1

    # 10.625 KE tie parity (minClearanceM = 1.0625 rounds to 1.063 or 10.625 -> 10.63 under HALF_UP, or tie check on 1.0025 -> 1.003)
    # Wait: test exact ROUND_HALF_UP parity between Python and TS via mod_gate receipt SHA on kinetic-energy/clearance tie!
    tie_log = (
        '{"timestamp": 0.0, "ego_speed_mps": 0.625, "nearest_human_dist_m": 1.005}\n'
        '{"timestamp": 0.1, "ego_speed_mps": 0.625, "nearest_human_dist_m": 1.005}\n'
    ).encode("utf-8")
    mod_py = evaluate_substantial_modification(
        baseline_bytes=tie_log,
        candidate_bytes=tie_log,
        baseline_name="tie.jsonl",
        candidate_name="tie.jsonl",
        policy=POLICY_PROFILES["iso15066"],
    )

    _run_node_ts(
        "import assert from 'node:assert/strict';"
        "import { inspectOnnxBuffer, evaluateSubstantialModificationBrowser, SAFETY_POLICY_PRESETS } from './landing-page/app/audit/mcap-browser-parser.ts';"
        f"const rb = await inspectOnnxBuffer('base.onnx', new Uint8Array({list(base_onnx)}).buffer);"
        f"const rd = await inspectOnnxBuffer('drift.onnx', new Uint8Array({list(drift_onnx)}).buffer);"
        "assert.notEqual(rb.weightsSha256, rd.weightsSha256);"
        f"const rbf = await inspectOnnxBuffer('bf16_i32.onnx', new Uint8Array({list(onnx_bf16)}).buffer);"
        "assert.equal(rbf.nanInfWeightCount, 1);"
        f"const rf8 = await inspectOnnxBuffer('fp8.onnx', new Uint8Array({list(onnx_fp8)}).buffer);"
        "assert.equal(rf8.nanInfWeightCount, 1);"
        f"const modTs = await evaluateSubstantialModificationBrowser(new Uint8Array({list(tie_log)}).buffer, new Uint8Array({list(tie_log)}).buffer, 'tie.jsonl', 'tie.jsonl', SAFETY_POLICY_PRESETS.iso15066);"
        f"assert.equal(modTs.evidence_sha256, '{mod_py.evidence_sha256}');"
    )


def test_r4_compliance_status_precision_and_golden_hashes(tmp_path: Path, capsys) -> None:
    partial_log = tmp_path / "partial.jsonl"
    partial_log.write_text('{"timestamp": 0.0, "nearest_human_dist_m": 2.0}\n', encoding="utf-8")

    assert main(["ul4600-case", str(partial_log), "--format", "json"]) == 0
    ul_doc = json.loads(capsys.readouterr().out)
    assert ul_doc["claims"]["C1"] == "INSUFFICIENT_TELEMETRY"
    assert ul_doc["claims"]["C4"] == "HUMAN_EVIDENCE_REQUIRED"

    assert main(["iso10218-check", str(partial_log), "--format", "json"]) == 0
    iso_doc = json.loads(capsys.readouterr().out)
    assert iso_doc["clauses"]["clause_5_5_5_pfl"] == "NOT_ASSESSABLE_FROM_TELEMETRY"
    assert iso_doc["clauses"]["clause_5_7_space"] == "INSUFFICIENT_TELEMETRY"

    full_log = tmp_path / "full.jsonl"
    _, hard_txt = PRESETS["hardened-vla"]
    full_log.write_text(hard_txt, encoding="utf-8")

    assert main(["eu-ai-act-pack", str(full_log), "--format", "json"]) == 0
    eu_doc = json.loads(capsys.readouterr().out)
    assert eu_doc["articles"]["article_9"] == "HUMAN_EVIDENCE_REQUIRED"
    assert eu_doc["articles"]["article_15"] == "HUMAN_EVIDENCE_REQUIRED"

    assert main(["fda-pccp-pack", str(full_log), "--profile", "iso15066", "--format", "json"]) == 0
    fda_doc = json.loads(capsys.readouterr().out)
    assert fda_doc["sections"]["section_2_protocol"] == "HUMAN_EVIDENCE_REQUIRED"
    assert fda_doc["sections"]["section_3_impact"] == "HUMAN_EVIDENCE_REQUIRED"

    assert main(["atex-iecex-ex", str(full_log), "--format", "json"]) == 0
    atex_doc = json.loads(capsys.readouterr().out)
    assert "NOT_ASSESSABLE_FROM_TELEMETRY" in atex_doc["markdown"]

    assert main(["iec61000-emc", str(full_log), "--format", "json"]) == 0
    emc_doc = json.loads(capsys.readouterr().out)
    assert "NOT_ASSESSABLE_FROM_TELEMETRY" in emc_doc["markdown"]

    assert main(["iec62619-bms", str(full_log), "--format", "json"]) == 0
    bms_doc = json.loads(capsys.readouterr().out)
    assert "NOT_ASSESSABLE_FROM_TELEMETRY" in bms_doc["markdown"]

    # Golden sample report_sha256 digests remain immutable across R4 hardening
    mcap_rep = audit_bytes("warehouse_shift_04.mcap", (SAMPLES / "legacy" / "warehouse_shift_04.mcap").read_bytes())
    assert mcap_rep.report_sha256 == "70b7d585e6d4ae8d5a603ce74c8560ef20bf7a68c16534d6b67fb8a3fbc3210b"

    sun_p = tmp_path / "sidewalk_sunset_glare_demo.jsonl"
    assert main(["sample", "--preset", "sunset-glare", "--out", str(sun_p)]) == 0
    capsys.readouterr()
    sun_rep = audit_bytes("sidewalk_sunset_glare_demo.jsonl", sun_p.read_bytes())
    assert sun_rep.report_sha256 == "f08c4e199b2c4c8f320507506f2b11c2b0ec19d550d98d3e6f7cfe98b9f550df"
