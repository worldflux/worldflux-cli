"""Round 5 convergence regression tests: ONNX/HALF_UP Python-TS parity, overflow/truncation guards, and air-gapped scaffolds."""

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
from worldflux_cli.onnx_inspector import inspect_onnx_bytes  # noqa: E402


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


def _wrap_onnx(graph_body: bytes) -> bytes:
    return _pb_int(1, 8) + _pb_ld(2, b"r5_test") + _pb_ld(7, graph_body)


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


def test_r5_onnx_weights_sha256_and_double_uint64_fp8_parity_python_vs_ts() -> None:
    # 1. Exact weights_sha256 parity on shipped sample .onnx policies
    v1_bytes = (SAMPLES / "worldflux_neural_prm_dpo.onnx").read_bytes()
    v1_py = inspect_onnx_bytes("worldflux_neural_prm_dpo.onnx", v1_bytes)
    assert v1_py.parameter_count == 268803
    assert v1_py.file_sha256 == "6cfa0991c7f0b972314623e313f21d274368581531c3141bb785f040d6b2a7d1"

    v2_path = SAMPLES / "worldflux_neural_prm_dpo_v2.onnx"
    v2_bytes = v2_path.read_bytes() if v2_path.exists() else v1_bytes
    v2_py = inspect_onnx_bytes("worldflux_neural_prm_dpo_v2.onnx", v2_bytes)

    # 2. Synthetic ONNX covering double_data (field 10), uint64_data (field 11), unpacked float_data (field 4 wt 5), and FP8 in int32_data (field 5)
    t_f64 = _pb_ld(1, _pb_int(1, 2)) + _pb_int(2, 11) + _pb_ld(10, struct.pack("<dd", 1.0, float("nan")))
    onnx_f64 = _wrap_onnx(_pb_ld(1, _node("Cast")) + _pb_ld(5, t_f64))
    assert inspect_onnx_bytes("f64.onnx", onnx_f64).nan_inf_weight_count == 1

    # uint64_data encoding bit patterns that WOULD look like NaN if mistakenly scanned as float64
    u64_nan_pattern = 0x7FF8000000000000
    t_u64 = _pb_ld(1, _pb_int(1, 1)) + _pb_int(2, 13) + _pb_ld(11, _pb_varint(u64_nan_pattern))
    onnx_u64 = _wrap_onnx(_pb_ld(1, _node("Gather")) + _pb_ld(5, t_u64))
    assert inspect_onnx_bytes("u64.onnx", onnx_u64).nan_inf_weight_count == 0

    t_f32_unpacked = _pb_ld(1, _pb_int(1, 1)) + _pb_int(2, 1) + _pb_varint((4 << 3) | 5) + struct.pack("<f", float("nan"))
    onnx_f32_unp = _wrap_onnx(_pb_ld(1, _node("Add")) + _pb_ld(5, t_f32_unpacked))
    assert inspect_onnx_bytes("f32_unp.onnx", onnx_f32_unp).nan_inf_weight_count == 1

    t_fp8_i32 = _pb_ld(1, _pb_int(1, 2)) + _pb_int(2, 17) + _pb_ld(5, _pb_varint(0x38) + _pb_varint(0x7F))
    onnx_fp8_i32 = _wrap_onnx(_pb_ld(1, _node("DequantizeLinear")) + _pb_ld(5, t_fp8_i32))
    assert inspect_onnx_bytes("fp8_i32.onnx", onnx_fp8_i32).nan_inf_weight_count == 1

    _run_node_ts(
        "import assert from 'node:assert/strict';"
        "import fs from 'node:fs';"
        "import { inspectOnnxBuffer } from './landing-page/app/audit/mcap-browser-parser.ts';"
        "const b1 = fs.readFileSync('landing-page/public/samples/worldflux_neural_prm_dpo.onnx');"
        "const r1 = await inspectOnnxBuffer('worldflux_neural_prm_dpo.onnx', b1.buffer.slice(b1.byteOffset, b1.byteOffset + b1.byteLength));"
        f"assert.equal(r1.fileSha256, '{v1_py.file_sha256}');"
        f"assert.equal(r1.weightsSha256, '{v1_py.weights_sha256}');"
        + (
            "const b2 = fs.readFileSync('landing-page/public/samples/worldflux_neural_prm_dpo_v2.onnx');"
            "const r2 = await inspectOnnxBuffer('worldflux_neural_prm_dpo_v2.onnx', b2.buffer.slice(b2.byteOffset, b2.byteOffset + b2.byteLength));"
            f"assert.equal(r2.weightsSha256, '{v2_py.weights_sha256}');"
            if v2_path.exists()
            else ""
        )
        + f"const rf64 = await inspectOnnxBuffer('f64.onnx', new Uint8Array({list(onnx_f64)}).buffer);"
        + "assert.equal(rf64.nanInfWeightCount, 1);"
        + f"const ru64 = await inspectOnnxBuffer('u64.onnx', new Uint8Array({list(onnx_u64)}).buffer);"
        + "assert.equal(ru64.nanInfWeightCount, 0);"
        + f"const rf32u = await inspectOnnxBuffer('f32_unp.onnx', new Uint8Array({list(onnx_f32_unp)}).buffer);"
        + "assert.equal(rf32u.nanInfWeightCount, 1);"
        + f"const rfp8 = await inspectOnnxBuffer('fp8_i32.onnx', new Uint8Array({list(onnx_fp8_i32)}).buffer);"
        + "assert.equal(rfp8.nanInfWeightCount, 1);"
    )


def test_r5_round_half_up_4digit_tie_pii_nbsp_and_bigint_guard() -> None:
    # Exact 2-digit and 4-digit HALF_UP tie values plus NBSP & inline email PII
    tie_log = (
        '{"timestamp": 0.0, "ego_speed_mps": 1.005, "nearest_human_dist_m": 0.80055, "note": "contact ops@worldflux.ai or 555\u00a0123\u00a04567"}\n'
        '{"timestamp": 0.1, "ego_speed_mps": 1.005, "nearest_human_dist_m": 0.80055}\n'
    ).encode("utf-8")
    rep_py = audit_bytes("tie_halfup.jsonl", tie_log)
    assert rep_py.max_speed_mps == pytest.approx(1.01, abs=1e-9)
    assert rep_py.min_clearance_m == pytest.approx(0.8006, abs=1e-9)

    mod_py = evaluate_substantial_modification(
        baseline_bytes=tie_log,
        candidate_bytes=tie_log,
        baseline_name="tie_halfup.jsonl",
        candidate_name="tie_halfup.jsonl",
        policy=POLICY_PROFILES["iso15066"],
    )

    # Huge integer > 1.8e308 must NOT crash Python evaluator with OverflowError
    huge_int_log = ('{"timestamp": 0.0, "ego_speed_mps": ' + ("9" * 400) + ', "nearest_human_dist_m": 1.5}\n').encode("utf-8")
    rep_huge = audit_bytes("huge.jsonl", huge_int_log)
    assert rep_huge.frame_count == 1

    _run_node_ts(
        "import assert from 'node:assert/strict';"
        "import { auditFileBuffer, evaluateSubstantialModificationBrowser, SAFETY_POLICY_PRESETS } from './landing-page/app/audit/mcap-browser-parser.ts';"
        f"const repTs = await auditFileBuffer('tie_halfup.jsonl', new Uint8Array({list(tie_log)}).buffer);"
        "assert.equal(repTs.maxSpeedMps, 1.01);"
        "assert.equal(repTs.minClearanceM, 0.8006);"
        f"assert.equal(repTs.reportSha256, '{rep_py.report_sha256}');"
        f"assert.deepEqual(repTs.strippedBiometricKeys, {json.dumps(rep_py.stripped_biometric_keys)});"
        "const modTs = await evaluateSubstantialModificationBrowser("
        f"new Uint8Array({list(tie_log)}).buffer, new Uint8Array({list(tie_log)}).buffer, "
        "'tie_halfup.jsonl', 'tie_halfup.jsonl', SAFETY_POLICY_PRESETS.iso15066);"
        f"assert.equal(modTs.evidence_sha256, '{mod_py.evidence_sha256}');"
    )


def test_r5_airgapped_scaffolds_no_pip_install_on_readonly_root(tmp_path: Path, capsys) -> None:
    helm_dir = tmp_path / "helm"
    tf_out = tmp_path / "gate.tf"
    flux_out = tmp_path / "flux.yaml"

    assert main(["init-helm", "--out-dir", str(helm_dir), "--profile", "iso15066"]) == 0
    assert main(["init-terraform", "--output", str(tf_out), "--profile", "iso15066"]) == 0
    assert main(["init-flux", "--output", str(flux_out), "--profile", "iso15066"]) == 0
    capsys.readouterr()

    helm_job = (helm_dir / "templates" / "job.yaml").read_text(encoding="utf-8")
    helm_vals = (helm_dir / "values.yaml").read_text(encoding="utf-8")
    tf_txt = tf_out.read_text(encoding="utf-8")
    flux_txt = flux_out.read_text(encoding="utf-8")

    for label, txt in (("helm", helm_job), ("terraform", tf_txt), ("flux", flux_txt)):
        assert "pip install" not in txt, f"{label} still executes pip install on readOnlyRootFilesystem"
    assert "ghcr.io/worldflux/worldflux-cli" in helm_vals
    assert "ghcr.io/worldflux/worldflux-cli" in tf_txt
    assert "ghcr.io/worldflux/worldflux-cli" in flux_txt
