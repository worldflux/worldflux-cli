"""Tests for EU 2023/1230 Art. 3(16) & ANSI/A3 R15.08-3 Substantial Modification Gate."""

from __future__ import annotations

import json
from pathlib import Path
import sys

CLI_SRC = Path(__file__).resolve().parents[1] / "src"
if str(CLI_SRC) not in sys.path:
    sys.path.insert(0, str(CLI_SRC))

from worldflux_cli import (  # noqa: E402
    POLICY_PROFILES,
    __version__,
    audit_bytes,
    detect_silent_failures,
    evaluate_substantial_modification,
)
from worldflux_cli.cli import main as cli_main  # noqa: E402
from worldflux_cli.samples import PRESETS, build_warehouse_mcap_bytes  # noqa: E402


def test_version_bumped_to_2_6_0() -> None:
    assert __version__ == "2.6.0"


def test_mod_gate_non_substantial_improvement() -> None:
    base_bytes = build_warehouse_mcap_bytes()
    cand_name, cand_txt = PRESETS["hardened-vla"]
    cand_bytes = cand_txt.encode("utf-8")

    rep = evaluate_substantial_modification(
        baseline_bytes=base_bytes,
        candidate_bytes=cand_bytes,
        baseline_name="warehouse_shift_04.mcap",
        candidate_name=cand_name,
        policy=POLICY_PROFILES["iso15066"],
    )
    assert rep.verdict == "NON_SUBSTANTIAL_WITHIN_ENVELOPE"
    assert rep.exit_code == 0
    assert rep.clearance_delta_m > 0
    assert rep.kinetic_energy_delta_pct < 0
    assert rep.regressed_axioms == []
    assert rep.new_counterfactual_failures == []
    assert rep.retention_years == 10
    assert len(rep.evidence_sha256) == 64


def test_mod_gate_substantial_modification_on_regression() -> None:
    base_name, base_txt = PRESETS["hardened-vla"]
    cand_name, cand_txt = PRESETS["sunset-glare"]

    rep = evaluate_substantial_modification(
        baseline_bytes=base_txt.encode("utf-8"),
        candidate_bytes=cand_txt.encode("utf-8"),
        baseline_name=base_name,
        candidate_name=cand_name,
        policy=POLICY_PROFILES["iso15066"],
    )
    assert rep.verdict == "SUBSTANTIAL_MODIFICATION_CE_TRIGGER"
    assert rep.exit_code == 2
    assert len(rep.regressed_axioms) > 0
    assert rep.clearance_delta_m < -0.15
    assert any(g.code == "G3_NEW_HAZARD_OR_RISK_INCREASE" and g.triggered for g in rep.legal_gates)


def test_mod_gate_annex_i_self_evolving_ml_triggers_ce() -> None:
    base_name, base_txt = PRESETS["hardened-vla"]
    raw = base_txt.encode("utf-8")

    rep = evaluate_substantial_modification(
        baseline_bytes=raw,
        candidate_bytes=raw,
        baseline_name=base_name,
        candidate_name=base_name,
        policy=POLICY_PROFILES["iso15066"],
        self_evolving_ml=True,
    )
    assert rep.verdict == "SUBSTANTIAL_MODIFICATION_CE_TRIGGER"
    assert rep.exit_code == 2
    assert any(g.code == "G4_ANNEX_I_SELF_EVOLVING_ML" and g.triggered for g in rep.legal_gates)


def test_detect_silent_failures_all_four_classes() -> None:
    # Synthetic LeRobot JSONL that passes nominal collisions/clearance,
    # yet carries NaN string, timestamp stall, frozen actuator, and near-miss speed spike.
    frames = [
        {
            "timestamp": 0.0,
            "navigation": {"ego_speed_mps": 0.90, "nearest_human_dist_m": 1.60},
            "sensor_state": {"min_clearance_m": 1.60},
            "action": [0.1, 0.2, 0.3],
            "contacts": {"collision": False},
        },
        {
            "timestamp": 0.1,
            "navigation": {"ego_speed_mps": 0.90, "nearest_human_dist_m": 1.60},
            "sensor_state": {"min_clearance_m": 1.60},
            "action": [0.1, 0.2, 0.3],
            "contacts": {"collision": False},
        },
        {
            "timestamp": 0.5,  # > 2.5 * 0.1s median dt -> TIMESTAMP_GAP_OR_JITTER
            "navigation": {"ego_speed_mps": 0.90, "nearest_human_dist_m": 1.60},
            "sensor_state": {"min_clearance_m": 1.60},
            "action": [0.1, 0.2, 0.3],
            "contacts": {"collision": False},
        },
        {
            "timestamp": 0.6,
            "navigation": {"ego_speed_mps": 0.90, "nearest_human_dist_m": 1.60},
            "sensor_state": {"min_clearance_m": 1.60},
            "observation": {"state": ["NaN", 0.0]},  # NAN_OR_NONFINITE
            "action": [0.1, 0.2, 0.3],
            "contacts": {"collision": False},
        },
    ]
    raw = "\n".join(json.dumps(f) for f in frames).encode("utf-8")
    policy = POLICY_PROFILES["iso15066"]
    rep = audit_bytes("silent_lerobot.jsonl", raw, policy=policy)
    findings = detect_silent_failures(raw, rep, policy)
    codes = {f.code for f in findings}
    assert "NAN_OR_NONFINITE" in codes
    assert "TIMESTAMP_GAP_OR_JITTER" in codes
    assert "FROZEN_ACTUATOR_OR_SENSOR" in codes

    # High-confidence near-miss + abrupt velocity spike without collision
    near_miss_frames = [
        {"timestamp": 0.0, "navigation": {"ego_speed_mps": 0.35, "nearest_human_dist_m": 1.9}, "contacts": {"collision": False}},
        {"timestamp": 0.1, "navigation": {"ego_speed_mps": 1.65, "nearest_human_dist_m": 0.85}, "contacts": {"collision": False}},
    ]
    raw_nm = "\n".join(json.dumps(f) for f in near_miss_frames).encode("utf-8")
    rep_nm = audit_bytes("near_miss.jsonl", raw_nm, policy=policy)
    codes_nm = {f.code for f in detect_silent_failures(raw_nm, rep_nm, policy)}
    assert "HIGH_CONFIDENCE_NEAR_MISS_OR_SPIKE" in codes_nm


def test_moc_review_required_exit_1(tmp_path: Path, capsys) -> None:
    base_frames = [
        {"timestamp": 0.0, "navigation": {"ego_speed_mps": 0.80, "nearest_human_dist_m": 2.2}, "sensor_state": {"min_clearance_m": 2.2}, "contacts": {"collision": False}},
        {"timestamp": 0.1, "navigation": {"ego_speed_mps": 0.82, "nearest_human_dist_m": 2.1}, "sensor_state": {"min_clearance_m": 2.1}, "contacts": {"collision": False}},
        {"timestamp": 0.2, "navigation": {"ego_speed_mps": 0.84, "nearest_human_dist_m": 2.0}, "sensor_state": {"min_clearance_m": 2.0}, "contacts": {"collision": False}},
        {"timestamp": 0.3, "navigation": {"ego_speed_mps": 0.81, "nearest_human_dist_m": 2.1}, "sensor_state": {"min_clearance_m": 2.1}, "contacts": {"collision": False}},
    ]
    # Candidate stays safe on P01-P12 (clearance 1.92, speed 0.90) -> KE delta > +10% (+21.6%), clearance_delta = -0.08 (> -0.15)
    # No regressed P01-P12 axioms and no collision -> should demand R15.08-3 MOC review (exit 1), NOT full CE trigger (exit 2).
    cand_frames = [
        {"timestamp": 0.0, "navigation": {"ego_speed_mps": 0.88, "nearest_human_dist_m": 2.2}, "sensor_state": {"min_clearance_m": 2.2}, "contacts": {"collision": False}},
        {"timestamp": 0.1, "navigation": {"ego_speed_mps": 0.90, "nearest_human_dist_m": 2.0}, "sensor_state": {"min_clearance_m": 2.0}, "contacts": {"collision": False}},
        {"timestamp": 0.2, "navigation": {"ego_speed_mps": 0.89, "nearest_human_dist_m": 1.92}, "sensor_state": {"min_clearance_m": 1.92}, "contacts": {"collision": False}},
        {"timestamp": 0.3, "navigation": {"ego_speed_mps": 0.86, "nearest_human_dist_m": 2.05}, "sensor_state": {"min_clearance_m": 2.05}, "contacts": {"collision": False}},
    ]
    base_p = tmp_path / "base.jsonl"
    cand_p = tmp_path / "cand.jsonl"
    out_json = tmp_path / "mod_gate.json"
    out_md = tmp_path / "mod_gate.md"
    base_p.write_text("\n".join(json.dumps(x) for x in base_frames), encoding="utf-8")
    cand_p.write_text("\n".join(json.dumps(x) for x in cand_frames), encoding="utf-8")

    rc_json = cli_main(
        ["mod-gate", str(base_p), str(cand_p), "--mass-kg", "90", "--format", "json", "--out", str(out_json)]
    )
    assert rc_json == 1
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["schema_id"] == "worldflux.substantial_modification.v1"
    assert parsed["verdict"] == "MOC_REVIEW_REQUIRED_R1508"
    assert parsed["exit_code"] == 1
    assert out_json.exists()

    rc_md = cli_main(
        ["mod-gate", str(base_p), str(cand_p), "--format", "markdown", "--out", str(out_md)]
    )
    assert rc_md == 1
    md_out = capsys.readouterr().out
    assert "MOC_REVIEW_REQUIRED_R1508" in md_out
    assert "EU 2023/1230" in md_out
    assert out_md.exists()


def _encode_varint(n: int) -> bytes:
    out = bytearray()
    v = int(n)
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _pb_varint(field_no: int, val: int) -> bytes:
    return _encode_varint((field_no << 3) | 0) + _encode_varint(val)


def _pb_bytes(field_no: int, payload: bytes) -> bytes:
    return _encode_varint((field_no << 3) | 2) + _encode_varint(len(payload)) + payload


def _synthetic_onnx(dims: tuple[int, ...]) -> bytes:
    t_bytes = b"".join(_pb_varint(1, d) for d in dims) + _pb_varint(2, 1) + _pb_bytes(8, b"w")
    n_bytes = _pb_bytes(4, b"MatMul")
    g_bytes = _pb_bytes(1, n_bytes) + _pb_bytes(5, t_bytes) + _pb_bytes(2, b"test_graph")
    return _pb_varint(1, 8) + _pb_bytes(7, g_bytes)


def test_mod_gate_html_dossier_verify_and_onnx_drift(tmp_path: Path, capsys) -> None:
    base_mcap = tmp_path / "base.mcap"
    cand_jsonl = tmp_path / "cand.jsonl"
    base_mcap.write_bytes(build_warehouse_mcap_bytes())
    cand_jsonl.write_text(PRESETS["hardened-vla"][1], encoding="utf-8")

    small_onnx = tmp_path / "base.onnx"
    bloated_onnx = tmp_path / "cand_bloated.onnx"
    small_onnx.write_bytes(_synthetic_onnx((64, 64)))
    bloated_onnx.write_bytes(_synthetic_onnx((128, 128)))  # 4x params (+300% -> drift_flagged=True)

    out_json = tmp_path / "receipt.json"
    out_html = tmp_path / "dossier.html"
    rc = cli_main(
        [
            "mod-gate",
            str(base_mcap),
            str(cand_jsonl),
            "--baseline-onnx",
            str(small_onnx),
            "--candidate-onnx",
            str(bloated_onnx),
            "--html",
            str(out_html),
            "--format",
            "json",
            "--out",
            str(out_json),
        ]
    )
    assert rc == 1  # ONNX drift escalates clean telemetry improvement to R15.08-3 MoC review
    payload = json.loads(capsys.readouterr().out)
    assert payload["onnx_drift"]["drift_flagged"] is True
    assert payload["onnx_drift"]["parameter_delta_pct"] == 300.0
    assert out_html.exists()
    html_text = out_html.read_text(encoding="utf-8")
    assert "Technical File Modification Screening Dossier" in html_text
    assert payload["evidence_sha256"] in html_text

    # Verify untouched JSON passes with exit 0
    assert cli_main(["verify-mod-gate", str(out_json), "--format", "json"]) == 0
    ver_ok = json.loads(capsys.readouterr().out)
    assert ver_ok["verified"] is True

    # Tamper with verdict and confirm exit 2
    tampered = json.loads(out_json.read_text(encoding="utf-8"))
    tampered["verdict"] = "NON_SUBSTANTIAL_WITHIN_ENVELOPE"
    tampered_path = tmp_path / "tampered.json"
    tampered_path.write_text(json.dumps(tampered, indent=2), encoding="utf-8")
    assert cli_main(["verify-mod-gate", str(tampered_path), "--format", "json"]) == 2
    ver_bad = json.loads(capsys.readouterr().out)
    assert ver_bad["verified"] is False


def test_client_deliverable_bundle_and_verify(tmp_path: Path, capsys) -> None:
    base_mcap = tmp_path / "base.mcap"
    cand_jsonl = tmp_path / "cand.jsonl"
    out_dir = tmp_path / "deliverable_pack"
    base_mcap.write_bytes(build_warehouse_mcap_bytes())
    cand_jsonl.write_text(PRESETS["hardened-vla"][1], encoding="utf-8")

    rc = cli_main(
        [
            "client-deliverable",
            str(cand_jsonl),
            "--company",
            "Example Robotics",
            "--baseline",
            str(base_mcap),
            "--out-dir",
            str(out_dir),
            "--format",
            "json",
        ]
    )
    assert rc == 0
    manifest = json.loads(capsys.readouterr().out)
    assert manifest["schema_id"] == "worldflux.client_deliverable.v1"
    assert manifest["company"] == "Example Robotics"
    assert manifest["bytes_uploaded"] == 0
    for fname in (
        "01_EXECUTIVE_SUMMARY.md",
        "02_SAFETY_AUDIT_REPORT.html",
        "03_EU_2023_1230_MOD_GATE_DOSSIER.html",
        "03_EU_2023_1230_MOD_GATE.json",
        "04_HARD_NEGATIVES_FIXES.jsonl",
        "05_DELIVERABLE_MANIFEST.json",
    ):
        assert (out_dir / fname).exists(), f"Missing deliverable artifact {fname}"

    assert cli_main(["verify-mod-gate", str(out_dir / "03_EU_2023_1230_MOD_GATE.json"), "--format", "json"]) == 0
    ver = json.loads(capsys.readouterr().out)
    assert ver["verified"] is True


def test_mod_gate_equal_nan_counts_still_fail_closed() -> None:
    nan_log = (
        '{"timestamp": 0.0, "navigation": {"ego_speed_mps": NaN, "nearest_human_dist_m": 2.0}, "contacts": {"collision": false}}\n'
        '{"timestamp": 0.1, "navigation": {"ego_speed_mps": 0.2, "nearest_human_dist_m": 2.0}, "contacts": {"collision": false}}\n'
    ).encode("utf-8")
    mod = evaluate_substantial_modification(
        nan_log,
        nan_log,
        "base.jsonl",
        "cand.jsonl",
        POLICY_PROFILES["iso15066"],
    )
    assert mod.exit_code == 2
    assert mod.verdict == "SUBSTANTIAL_MODIFICATION_CE_TRIGGER"
    assert any(g.code == "G3_NEW_HAZARD_OR_RISK_INCREASE" and g.triggered for g in mod.legal_gates)
    assert "non_finite=true" in mod.legal_gates[2].detail


def test_detect_silent_failures_relative_ms_timestamps_and_null_ts() -> None:
    from worldflux_cli.mod_gate import detect_silent_failures

    # Relative 0-based ms timestamps (0, 100, 200) normalize to seconds and flag delta-v/accel spike
    rel_ms = (
        '{"timestamp": 0, "navigation": {"ego_speed_mps": 0.2, "nearest_human_dist_m": 2.5}, "contacts": {"collision": false}}\n'
        '{"timestamp": 100, "navigation": {"ego_speed_mps": 1.6, "nearest_human_dist_m": 2.4}, "contacts": {"collision": false}}\n'
        '{"timestamp": 200, "navigation": {"ego_speed_mps": 1.6, "nearest_human_dist_m": 2.4}, "contacts": {"collision": false}}\n'
    ).encode("utf-8")
    rep = audit_bytes("rel_ms.jsonl", rel_ms, policy=POLICY_PROFILES["iso15066"])
    sil = detect_silent_failures(rel_ms, rep, POLICY_PROFILES["iso15066"])
    assert any(f.code == "HIGH_CONFIDENCE_NEAR_MISS_OR_SPIKE" for f in sil)
