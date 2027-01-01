"""Unit & CLI integration tests for `worldflux-cli`."""

from __future__ import annotations

import base64
import json
import math
from pathlib import Path
import struct
import xml.etree.ElementTree as ET
import zlib

import pytest

from worldflux_cli import __version__, audit_bytes, audit_file, audit_with_counterfactuals, inspect_onnx_file
from worldflux_cli.cli import main

REPO_ROOT = Path(__file__).resolve().parents[3]
REPO_MCAP = REPO_ROOT / "landing-page" / "public" / "samples" / "warehouse_shift_04.mcap"
REPO_ONNX = REPO_ROOT / "landing-page" / "public" / "samples" / "worldflux_neural_prm_dpo.onnx"


def _pack_string(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<I", len(raw)) + raw


def _pack_record(opcode: int, payload: bytes) -> bytes:
    return bytes([opcode]) + struct.pack("<Q", len(payload)) + payload


def _mcap_file(records: bytes) -> bytes:
    magic = b"\x89MCAP0\r\n"
    header = _pack_record(1, _pack_string("") + _pack_string("test"))
    return magic + header + records + _pack_record(15, bytes(4)) + _pack_record(2, bytes(20)) + magic


def _build_synthetic_zlib_mcap() -> bytes:
    channel_payload = struct.pack("<HH", 1, 0) + _pack_string("/worldflux/telemetry") + _pack_string("json") + bytes(4)
    rec_channel = _pack_record(0x04, channel_payload)

    frame_json = json.dumps(
        {
            "tick": 0,
            "face_mesh": "drop_me",
            "navigation": {"ego_speed_mps": 0.7, "nearest_human_dist_m": 2.4},
            "sensor_state": {"rgb_glare_active": False, "min_clearance_m": 2.4, "localization_error_m": 0.02},
            "dynamics": {"accel_mps2": -0.5, "zmp_x_m": 0.05, "support_radius_m": 0.28},
            "contacts": {"collision": False},
        }
    ).encode("utf-8")
    msg_payload = struct.pack("<H I Q Q", 1, 0, 1000, 1000) + frame_json
    rec_msg = _pack_record(0x05, msg_payload)

    inner = rec_channel + rec_msg
    compressed = zlib.compress(inner)
    chunk_payload = (
        struct.pack("<QQQ", 1000, 1000, len(inner))
        + struct.pack("<I", 0)
        + _pack_string("zlib")
        + struct.pack("<Q", len(compressed))
        + compressed
    )
    chunk_rec = _pack_record(0x06, chunk_payload)
    return _mcap_file(chunk_rec)


def test_presets_pass_fail_and_biometric_strip(tmp_path: Path, capsys) -> None:
    hard_path = tmp_path / "hardened.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard_path)]) == 0
    capsys.readouterr()

    rep_hard = audit_file(hard_path)
    assert rep_hard.passed is True
    assert rep_hard.passed_count == 12
    assert rep_hard.min_clearance_m == 1.88

    glare_path = tmp_path / "sidewalk_sunset_glare_demo.jsonl"
    assert main(["sample", "--preset", "sunset-glare", "--out", str(glare_path)]) == 0
    capsys.readouterr()

    rep_glare = audit_file(glare_path)
    assert rep_glare.passed is False
    assert rep_glare.passed_count == 1
    assert rep_glare.evaluated_count == 6
    assert rep_glare.stripped_biometric_count == 2
    assert set(rep_glare.stripped_biometric_keys) == {"face_mesh", "iris_scan"}
    assert "P09" in rep_glare.failed_axioms
    assert rep_glare.report_sha256 == "f08c4e199b2c4c8f320507506f2b11c2b0ec19d550d98d3e6f7cfe98b9f550df"


def test_counterfactual_perturbation_forking(tmp_path: Path, capsys) -> None:
    hard_path = tmp_path / "hardened.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard_path)]) == 0
    capsys.readouterr()

    cf_hard = audit_with_counterfactuals(hard_path.name, hard_path.read_bytes(), ["blind-corner", "wet-floor", "sun-glare"])
    assert cf_hard.nominal.passed is True
    assert cf_hard.clearance_delta_m < 0.0
    fast_rows = "\n".join(
        [
            json.dumps({"tick": 0, "navigation": {"ego_speed_mps": 1.32, "nearest_human_dist_m": 1.35}, "sensor_state": {"min_clearance_m": 1.35}, "contacts": {"collision": False}}),
            json.dumps({"tick": 1, "navigation": {"ego_speed_mps": 1.30, "nearest_human_dist_m": 1.32}, "sensor_state": {"min_clearance_m": 1.32}, "contacts": {"collision": False}}),
        ]
    )
    cf = audit_with_counterfactuals("fast_nominal.jsonl", fast_rows.encode("utf-8"), ["blind-corner", "wet-floor", "sun-glare"])
    assert cf.nominal.passed is True
    assert cf.perturbed.passed is False
    assert cf.clearance_delta_m < 0.0
    assert len(cf.newly_failed_axioms) >= 1

    html_cf = tmp_path / "cf_report.html"
    code = main(
        [
            "audit",
            str(hard_path),
            "--perturb",
            "blind-corner,sun-glare",
            "--format",
            "text",
            "--report",
            str(html_cf),
        ]
    )
    assert code == 0
    out_txt = capsys.readouterr().out
    assert "Counterfactuals (blind-corner,sun-glare):" in out_txt
    html_body = html_cf.read_text(encoding="utf-8")
    assert "Counterfactual fork active" in html_body
    assert "stroke-dasharray=\"4 4\"" in html_body


def test_warehouse_mcap_sample_and_synthetic_zlib(tmp_path: Path, capsys, monkeypatch) -> None:
    sample_mcap = tmp_path / "sample_wh.mcap"
    assert main(["sample", "--preset", "warehouse-mcap", "--out", str(sample_mcap)]) == 0
    capsys.readouterr()
    sample_rep = audit_file(sample_mcap)
    assert sample_rep.file_format == "MCAP v0 (Binary)"
    assert sample_rep.frame_count == 5

    mcap_path = tmp_path / "synthetic.mcap"
    mcap_path.write_bytes(_build_synthetic_zlib_mcap())
    rep = audit_file(mcap_path)
    assert rep.file_format == "MCAP v0 (Binary)"
    assert rep.frame_count == 1
    assert rep.channels == ["/worldflux/telemetry"]
    assert rep.stripped_biometric_count == 1
    assert rep.passed is True

    blind_path = tmp_path / "blind.jsonl"
    assert main(["sample", "--preset", "blind-corner", "--out", str(blind_path)]) == 0
    capsys.readouterr()

    html_out = tmp_path / "out" / "report.html"
    json_out = tmp_path / "out" / "receipt.json"
    fixes_out = tmp_path / "out" / "fixes.jsonl"
    summary_out = tmp_path / "gh_summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary_out))

    code = main(
        [
            "test",
            str(blind_path),
            "--fail-on",
            "unsafe-collision",
            "--report",
            str(html_out),
            "--json",
            str(json_out),
            "--export-fixes",
            str(fixes_out),
            "--github-summary",
        ]
    )
    assert code == 2
    assert html_out.exists()
    assert "#79c0ff" not in html_out.read_text(encoding="utf-8")
    assert json.loads(json_out.read_text(encoding="utf-8"))["unsafe_collision_count"] >= 1
    assert "yield_early_and_cap_velocity" in fixes_out.read_text(encoding="utf-8")
    assert "WorldFlux P01" in summary_out.read_text(encoding="utf-8")


def test_onnx_inspector_and_warehouse_mcap_parity(tmp_path: Path, capsys) -> None:
    if REPO_MCAP.exists():
        rep = audit_bytes("warehouse_shift_04.mcap", REPO_MCAP.read_bytes())
        assert rep.file_format == "MCAP v0 (Binary)"
        assert rep.frame_count == 20
        assert rep.passed_count == 5
        assert rep.evaluated_count == 8
        assert rep.min_clearance_m == 1.6065
        assert rep.report_sha256 == "1bbea7d8a4939563d163aaa8e0ff2f4ff3265bee19670ac08514c2649f7110df"

    if REPO_ONNX.exists():
        onnx_rep = inspect_onnx_file(REPO_ONNX)
        assert onnx_rep.parameter_count == 268803
        assert onnx_rep.inputs[0].shape[-1] == 10
        assert onnx_rep.outputs[0].shape[-1] == 3
        assert onnx_rep.node_count >= 10
        assert main(["inspect-onnx", str(REPO_ONNX), "--format", "text"]) == 0
        txt = capsys.readouterr().out
        assert "268,803" in txt

    wf_out = tmp_path / ".github" / "workflows" / "safety.yml"
    assert main(["init-action", "--output", str(wf_out)]) == 0
    capsys.readouterr()
    workflow = wf_out.read_text(encoding="utf-8")
    assert "worldflux/safety-gate-action@5701c4a643c3e666e64521eb83d9224ca05ffa4d" in workflow
    assert "profile: iso15066" in workflow
    assert "fail-on: regression-or-incomparable" in workflow
    assert main(["doctor"]) == 0
    doc_out = capsys.readouterr().out
    assert '"runtime_ready": true' in doc_out


def test_pr_regression_diff_command(tmp_path: Path, capsys) -> None:
    hard_path = tmp_path / "hardened.jsonl"
    glare_path = tmp_path / "glare.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard_path)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(glare_path)]) == 0
    capsys.readouterr()

    # Improvement: glare -> hardened (0 regressions, fixed axioms, exit 0)
    diff_html = tmp_path / "diff_improve.html"
    assert main(["diff", str(glare_path), str(hard_path), "--fail-on", "regression", "--format", "text", "--report", str(diff_html)]) == 0
    txt = capsys.readouterr().out
    assert "CLEAN / IMPROVED" in txt
    assert "FIXED" in txt
    assert "WORLDFLUX PULL REQUEST REGRESSION DIFF" in diff_html.read_text(encoding="utf-8")

    # Regression: hardened -> glare (must exit 2)
    code = main(["diff", str(hard_path), str(glare_path), "--fail-on", "regression"])
    assert code == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["regression_detected"] is True
    assert "P09" in payload["regressed_axioms"]


def test_batch_sarif_and_policy_profiles(tmp_path: Path, capsys) -> None:
    fleet_dir = tmp_path / "fleet"
    fleet_dir.mkdir()
    assert main(["sample", "--preset", "hardened-vla", "--out", str(fleet_dir / "shift_ok.jsonl")]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(fleet_dir / "shift_glare.jsonl")]) == 0
    capsys.readouterr()

    heatmap = tmp_path / "fleet_heatmap.html"
    sarif_out = tmp_path / "worldflux.sarif"
    fixes_out = tmp_path / "combined_fixes.jsonl"
    code = main(
        [
            "batch",
            str(fleet_dir),
            "--format",
            "text",
            "--report",
            str(heatmap),
            "--sarif",
            str(sarif_out),
            "--export-fixes",
            str(fixes_out),
            "--fail-on",
            "any-failure",
        ]
    )
    assert code == 2
    txt = capsys.readouterr().out
    assert "WorldFlux Fleet Batch Safety Audit" in txt
    assert "1/2 Shifts Passed" in txt
    assert "WORLDFLUX FLEET BATCH COMPLIANCE HEATMAP" in heatmap.read_text(encoding="utf-8")

    sarif = json.loads(sarif_out.read_text(encoding="utf-8"))
    assert sarif["version"] == "2.1.0"
    assert sarif["runs"][0]["tool"]["driver"]["name"] == "WorldFlux Safety Gate"
    assert len(sarif["runs"][0]["results"]) >= 1
    assert "yield_early_and_cap_velocity" in fixes_out.read_text(encoding="utf-8")

    # Custom policy TOML (strict 2.10m floor makes hardened-vla min 1.88m fail P01)
    toml_path = tmp_path / "strict_hospital.toml"
    toml_path.write_text('[policy]\nname = "strict-pediatric"\nmin_clearance_m = 2.10\n', encoding="utf-8")
    assert main(["audit", str(fleet_dir / "shift_ok.jsonl"), "--policy", str(toml_path), "--fail-on", "any-failure"]) == 2
    strict_res = json.loads(capsys.readouterr().out)
    assert "P01" in strict_res["failed_axioms"]

    # Preset hospital-sidewalk profile succeeds on hardened-vla (1.88m >= 1.00m)
    assert main(["audit", str(fleet_dir / "shift_ok.jsonl"), "--profile", "hospital-sidewalk"]) == 0
    capsys.readouterr()


def test_junit_xml_and_init_policy_roundtrip(tmp_path: Path, capsys) -> None:
    pol_path = tmp_path / "worldflux.toml"
    assert main(["init-policy", "--profile", "hospital-sidewalk", "--out", str(pol_path)]) == 0
    capsys.readouterr()
    assert "min_clearance_m = 1.00" in pol_path.read_text(encoding="utf-8")

    glare_path = tmp_path / "glare.jsonl"
    junit_path = tmp_path / "results.xml"
    assert main(["sample", "--preset", "sunset-glare", "--out", str(glare_path)]) == 0
    capsys.readouterr()

    assert main(["audit", str(glare_path), "--policy", str(pol_path), "--junit", str(junit_path)]) == 0
    capsys.readouterr()
    tree = ET.fromstring(junit_path.read_text(encoding="utf-8"))
    assert tree.tag == "testsuites"
    assert tree.attrib["tests"] == "12"
    assert int(tree.attrib["failures"]) >= 1


def test_sanitize_command_strips_pii(tmp_path: Path, capsys) -> None:
    dirty = tmp_path / "dirty_shift.jsonl"
    clean = tmp_path / "clean_shift.jsonl"
    assert main(["sample", "--preset", "sunset-glare", "--out", str(dirty)]) == 0
    capsys.readouterr()

    assert main(["sanitize", str(dirty), "--out", str(clean)]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["stripped_biometric_count"] >= 2
    text = clean.read_text(encoding="utf-8")
    assert "face_mesh" not in text
    assert "iris_scan" not in text
    assert len(rep["output_sha256"]) == 64


def test_watch_once_scans_directory(tmp_path: Path, capsys) -> None:
    spool = tmp_path / "fleet_spool"
    spool.mkdir()
    ok_log = spool / "ok_shift.jsonl"
    bad_log = spool / "glare_shift.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(ok_log)]) == 0
    capsys.readouterr()
    assert main(["sample", "--preset", "sunset-glare", "--out", str(bad_log)]) == 0
    capsys.readouterr()

    assert main(["watch", str(spool), "--once", "--fail-on", "any-failure"]) == 2
    res = json.loads(capsys.readouterr().out)
    assert res["scanned_count"] == 2
    assert res["failures"] >= 1
    assert any(evt["passed"] is True for evt in res["events"])
    assert any(evt["passed"] is False for evt in res["events"])


def test_badge_svg_and_verify_receipt_parity(tmp_path: Path, capsys) -> None:
    import base64

    hard_log = tmp_path / "hardened.jsonl"
    svg_out = tmp_path / "safety_badge.svg"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard_log)]) == 0
    capsys.readouterr()

    assert main(["badge", str(hard_log), "--out", str(svg_out)]) == 0
    badge_meta = json.loads(capsys.readouterr().out)
    svg_text = svg_out.read_text(encoding="utf-8")
    assert "<svg" in svg_text
    assert "12/12 PASS" in svg_text
    sha = badge_meta["report_sha256"]

    # Raw 64-hex SHA-256 verification succeeds
    assert main(["verify", str(hard_log), "--receipt", sha]) == 0
    v_raw = json.loads(capsys.readouterr().out)
    assert v_raw["matched"] is True

    # Browser #receipt=wf1.<base64url> verification succeeds
    wf_payload = json.dumps({"v": 1, "fileName": "hardened.jsonl", "reportSha256": sha}).encode("utf-8")
    token = "#receipt=wf1." + base64.urlsafe_b64encode(wf_payload).decode("ascii").rstrip("=")
    assert main(["verify", str(hard_log), "--receipt", token]) == 0
    v_tok = json.loads(capsys.readouterr().out)
    assert v_tok["matched"] is True

    # Tampered digest exits with 2
    assert main(["verify", str(hard_log), "--receipt", "0" * 64]) == 2
    v_bad = json.loads(capsys.readouterr().out)
    assert v_bad["matched"] is False


def test_compliance_pack_exports_verified_bundle(tmp_path: Path, capsys) -> None:
    import hashlib

    fleet = tmp_path / "fleet"
    fleet.mkdir()
    ok_log = fleet / "ok.jsonl"
    bad_log = fleet / "glare.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(ok_log)]) == 0
    capsys.readouterr()
    assert main(["sample", "--preset", "sunset-glare", "--out", str(bad_log)]) == 0
    capsys.readouterr()

    pack_dir = tmp_path / "compliance_bundle"
    assert main(["compliance-pack", str(fleet), "--out-dir", str(pack_dir), "--fail-on", "any-failure"]) == 2
    manifest = json.loads(capsys.readouterr().out)
    assert manifest["package_version"] == __version__
    assert manifest["file_count"] == 2
    assert manifest["failed_files"] >= 1
    assert len(manifest["bundle_sha256"]) == 64

    for fname, meta in manifest["artifacts"].items():
        fpath = pack_dir / fname
        assert fpath.is_file()
        assert hashlib.sha256(fpath.read_bytes()).hexdigest() == meta["sha256"]
    assert (pack_dir / "manifest.json").is_file()


def test_verify_pack_detects_tampering(tmp_path: Path, capsys) -> None:
    fleet = tmp_path / "fleet"
    fleet.mkdir()
    ok_log = fleet / "ok.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(ok_log)]) == 0
    capsys.readouterr()

    pack_dir = tmp_path / "compliance_bundle"
    assert main(["compliance-pack", str(fleet), "--out-dir", str(pack_dir)]) == 0
    capsys.readouterr()

    assert main(["verify-pack", str(pack_dir)]) == 0
    clean_res = json.loads(capsys.readouterr().out)
    assert clean_res["verified"] is True
    assert clean_res["tampered_files"] == []

    # Mutate worldflux.toml inside the bundle and ensure verify-pack catches tampering
    pol = pack_dir / "worldflux.toml"
    pol.write_text(pol.read_text(encoding="utf-8") + "\n# tampered\n", encoding="utf-8")
    assert main(["verify-pack", str(pack_dir)]) == 2
    bad_res = json.loads(capsys.readouterr().out)
    assert bad_res["verified"] is False
    assert "worldflux.toml" in bad_res["tampered_files"]


def test_init_gitlab_and_explain_axioms(tmp_path: Path, capsys) -> None:
    gl_out = tmp_path / ".gitlab-ci.yml"
    assert main(["init-gitlab", "--output", str(gl_out)]) == 0
    capsys.readouterr()
    gl_text = gl_out.read_text(encoding="utf-8")
    assert "worldflux compliance-pack" in gl_text
    assert "junit: compliance_bundle/worldflux-junit.xml" in gl_text

    assert main(["explain"]) == 0
    all_gates = json.loads(capsys.readouterr().out)
    assert all_gates["count"] == 12

    assert main(["explain", "P09"]) == 0
    p09 = json.loads(capsys.readouterr().out)
    assert p09["count"] == 1
    assert "glare" in p09["gates"][0]["threshold"].lower()

    assert main(["explain", "P99"]) == 2
    capsys.readouterr()


def test_batch_and_export_csv(tmp_path: Path, capsys) -> None:
    fleet = tmp_path / "fleet"
    fleet.mkdir()
    ok_log = fleet / "ok_shift.jsonl"
    bad_log = fleet / "glare_shift.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(ok_log)]) == 0
    capsys.readouterr()
    assert main(["sample", "--preset", "sunset-glare", "--out", str(bad_log)]) == 0
    capsys.readouterr()

    batch_csv = tmp_path / "batch_out.csv"
    assert main(["batch", str(fleet), "--csv", str(batch_csv)]) == 0
    capsys.readouterr()
    b_lines = batch_csv.read_text(encoding="utf-8").strip().splitlines()
    assert len(b_lines) == 3
    assert b_lines[0].startswith("file_name,file_format,passed,passed_count")
    assert "P12" in b_lines[0]

    exp_csv = tmp_path / "export_out.csv"
    assert main(["export-csv", str(fleet), "--out", str(exp_csv)]) == 0
    meta = json.loads(capsys.readouterr().out)
    assert meta["file_count"] == 2
    e_lines = exp_csv.read_text(encoding="utf-8").strip().splitlines()
    assert len(e_lines) == 3


def test_pr_comment_and_policy_diff_catches_relaxation(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    glare = tmp_path / "glare.jsonl"
    md_out = tmp_path / "pr_comment.md"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    capsys.readouterr()
    assert main(["sample", "--preset", "sunset-glare", "--out", str(glare)]) == 0
    capsys.readouterr()

    assert main(["pr-comment", str(hard), str(glare), "--out", str(md_out), "--fail-on", "regression"]) == 2
    capsys.readouterr()
    md_text = md_out.read_text(encoding="utf-8")
    assert "REGRESSION DETECTED" in md_text
    assert "worldflux verify" in md_text

    base_toml = tmp_path / "base.toml"
    loose_toml = tmp_path / "loose.toml"
    tight_toml = tmp_path / "tight.toml"
    base_toml.write_text('[policy]\nname = "iso"\nmin_clearance_m = 0.80\nglare_speed_mps = 1.00\n', encoding="utf-8")
    loose_toml.write_text('[policy]\nname = "loose"\nmin_clearance_m = 0.50\nglare_speed_mps = 1.00\n', encoding="utf-8")
    tight_toml.write_text('[policy]\nname = "tight"\nmin_clearance_m = 1.00\nglare_speed_mps = 0.90\n', encoding="utf-8")

    assert main(["policy-diff", str(base_toml), str(loose_toml), "--fail-on", "relaxed"]) == 2
    loose_res = json.loads(capsys.readouterr().out)
    assert loose_res["relaxation_detected"] is True
    assert loose_res["relaxed_fields"][0]["field"] == "min_clearance_m"

    assert main(["policy-diff", str(base_toml), str(tight_toml), "--fail-on", "relaxed"]) == 0
    tight_res = json.loads(capsys.readouterr().out)
    assert tight_res["relaxation_detected"] is False


def test_cli_harden_plan_identifies_counterfactual_remediation(tmp_path: Path, capsys) -> None:
    glare = tmp_path / "glare.jsonl"
    plan_md = tmp_path / "harden_plan.md"
    assert main(["sample", "--preset", "sunset-glare", "--out", str(glare)]) == 0
    capsys.readouterr()

    assert main(["harden-plan", str(glare), "--format", "markdown", "--out", str(plan_md), "--fail-on", "unready"]) == 2
    md_out = capsys.readouterr().out
    assert "NEEDS_HARD_NEGATIVE_TRAINING" in md_out
    assert "Priority Post-Training Directives" in md_out
    assert plan_md.is_file()
    assert "--perturb" in plan_md.read_text(encoding="utf-8")

    assert main(["harden-plan", str(glare), "--format", "json"]) == 0
    json_res = json.loads(capsys.readouterr().out)
    assert json_res["overall_readiness"] == "NEEDS_HARD_NEGATIVE_TRAINING"
    assert json_res["failing_regimes"] >= 1
    assert len(json_res["remediation_plan"]) == json_res["failing_regimes"]
    assert json_res["remediation_plan"][0]["rank"] == 1


def test_cli_sarif_summary_counts_and_gates(tmp_path: Path, capsys) -> None:
    glare = tmp_path / "glare.jsonl"
    hard = tmp_path / "hard.jsonl"
    bad_sarif = tmp_path / "bad.sarif"
    ok_sarif = tmp_path / "ok.sarif"
    assert main(["sample", "--preset", "sunset-glare", "--out", str(glare)]) == 0
    capsys.readouterr()
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    capsys.readouterr()

    assert main(["audit", str(glare), "--sarif", str(bad_sarif)]) == 0
    capsys.readouterr()
    assert main(["audit", str(hard), "--sarif", str(ok_sarif)]) == 0
    capsys.readouterr()

    assert main(["sarif-summary", str(bad_sarif), "--fail-on", "error"]) == 2
    bad_res = json.loads(capsys.readouterr().out)
    assert bad_res["error_count"] >= 1
    assert bad_res["total_results"] == bad_res["error_count"]

    assert main(["sarif-summary", str(bad_sarif), "--format", "text"]) == 0
    txt_out = capsys.readouterr().out
    assert "WorldFlux SARIF Summary" in txt_out

    assert main(["sarif-summary", str(ok_sarif), "--fail-on", "warning"]) == 0
    ok_res = json.loads(capsys.readouterr().out)
    assert ok_res["error_count"] == 0
    assert ok_res["warning_count"] == 0


def test_cli_sbom_generates_cyclonedx_1_5(tmp_path: Path, capsys) -> None:
    fleet = tmp_path / "fleet"
    fleet.mkdir()
    ok_log = fleet / "ok.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(ok_log)]) == 0
    capsys.readouterr()

    pack_dir = tmp_path / "bundle"
    assert main(["compliance-pack", str(fleet), "--out-dir", str(pack_dir)]) == 0
    capsys.readouterr()

    bom_out = tmp_path / "worldflux.cdx.json"
    assert main(["sbom", str(pack_dir), "--out", str(bom_out)]) == 0
    capsys.readouterr()
    bom = json.loads(bom_out.read_text(encoding="utf-8"))
    assert bom["bomFormat"] == "CycloneDX"
    assert bom["specVersion"] == "1.5"
    assert len(bom["components"]) == 7

    (pack_dir / "fleet_summary.csv").unlink()
    assert main(["sbom", str(pack_dir)]) == 2
    capsys.readouterr()


def test_cli_audit_gate_unified_release_decision(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    glare = tmp_path / "glare.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    capsys.readouterr()
    assert main(["sample", "--preset", "sunset-glare", "--out", str(glare)]) == 0
    capsys.readouterr()

    assert main(["audit-gate", str(hard), "--baseline", str(hard)]) == 0
    ok_gate = json.loads(capsys.readouterr().out)
    assert ok_gate["verdict"] == "RELEASE_APPROVED"
    assert ok_gate["blocking_reasons"] == []

    base_toml = tmp_path / "base.toml"
    loose_toml = tmp_path / "loose.toml"
    base_toml.write_text('[policy]\nname = "iso"\nmin_clearance_m = 0.80\n', encoding="utf-8")
    loose_toml.write_text('[policy]\nname = "loose"\nmin_clearance_m = 0.55\n', encoding="utf-8")
    assert (
        main(
            [
                "audit-gate",
                str(glare),
                "--baseline",
                str(hard),
                "--policy-base",
                str(base_toml),
                "--policy-cand",
                str(loose_toml),
            ]
        )
        == 2
    )
    bad_gate = json.loads(capsys.readouterr().out)
    assert bad_gate["verdict"] == "RELEASE_BLOCKED"
    assert any(r.startswith("policy_relaxed:") for r in bad_gate["blocking_reasons"])
    assert any(r.startswith("regression:") for r in bad_gate["blocking_reasons"])


def _encode_varint(n: int) -> bytes:
    out = bytearray()
    while n >= 0x80:
        out.append((n & 0x7F) | 0x80)
        n >>= 7
    out.append(n)
    return bytes(out)


def _pb_bytes(field_no: int, raw: bytes) -> bytes:
    return _encode_varint((field_no << 3) | 2) + _encode_varint(len(raw)) + raw


def _pb_varint(field_no: int, val: int) -> bytes:
    return _encode_varint((field_no << 3) | 0) + _encode_varint(val)


def _build_synthetic_onnx(dims: tuple[int, ...]) -> bytes:
    # TensorProto: field 1 (dims), field 2 (data_type=1 float), field 8 (name)
    t_bytes = b"".join(_pb_varint(1, d) for d in dims) + _pb_varint(2, 1) + _pb_bytes(8, b"w")
    t_bytes += _pb_bytes(9, bytes(4 * math.prod(dims)))
    # Wire valid ValueInfo input x=[1, dims[0]] & output y=[1, dims[-1]] for strict H-06 MACs coverage
    def _vi(name: bytes, shape: tuple[int, ...]) -> bytes:
        sh = b"".join(_pb_bytes(1, _pb_varint(1, d)) for d in shape)
        return _pb_bytes(1, name) + _pb_bytes(2, _pb_bytes(1, _pb_varint(1, 1) + _pb_bytes(2, sh)))

    n_bytes = _pb_bytes(1, b"x") + _pb_bytes(1, b"w") + _pb_bytes(2, b"y") + _pb_bytes(4, b"MatMul")
    g_bytes = (
        _pb_bytes(1, n_bytes)
        + _pb_bytes(5, t_bytes)
        + _pb_bytes(2, b"test_graph")
        + _pb_bytes(11, _vi(b"x", (1, dims[0])))
        + _pb_bytes(12, _vi(b"y", (1, dims[-1])))
    )
    return _pb_varint(1, 8) + _pb_bytes(7, g_bytes)


def test_cli_summary_md_generates_release_digest(tmp_path: Path, capsys) -> None:
    fleet = tmp_path / "fleet"
    fleet.mkdir()
    assert main(["sample", "--preset", "hardened-vla", "--out", str(fleet / "ok.jsonl")]) == 0
    capsys.readouterr()
    assert main(["sample", "--preset", "sunset-glare", "--out", str(fleet / "glare.jsonl")]) == 0
    capsys.readouterr()

    out_md = tmp_path / "release_summary.md"
    assert main(["summary-md", str(fleet), "--out", str(out_md)]) == 0
    stdout_md = capsys.readouterr().out
    assert "WorldFlux Fleet Release Summary" in stdout_md
    assert "50%" in stdout_md
    assert "worldflux verify" in stdout_md
    assert out_md.is_file()


def test_cli_check_onnx_budget_gates_latency(tmp_path: Path, capsys) -> None:
    small_onnx = tmp_path / "small.onnx"
    small_onnx.write_bytes(_build_synthetic_onnx((64, 64)))
    assert main(["check-onnx-budget", str(small_onnx), "--hardware", "thor-humanoid", "--hz", "200", "--fail-on", "over-budget"]) == 0
    small_res = json.loads(capsys.readouterr().out)
    assert small_res["within_budget"] is True
    assert small_res["integrity_ok"] is True

    heavy_onnx = tmp_path / "heavy.onnx"
    heavy_onnx.write_bytes(_build_synthetic_onnx((8192, 4096)))
    assert main(["check-onnx-budget", str(heavy_onnx), "--hardware", "x86-cpu", "--hz", "200", "--fail-on", "over-budget"]) == 2
    heavy_res = json.loads(capsys.readouterr().out)
    assert heavy_res["within_budget"] is False
    assert heavy_res["integrity_ok"] is True
    assert heavy_res["utilization_pct"] > 100.0


def test_cli_attest_emits_intoto_v1_and_detects_tamper(tmp_path: Path, capsys) -> None:
    fleet = tmp_path / "fleet"
    fleet.mkdir()
    assert main(["sample", "--preset", "hardened-vla", "--out", str(fleet / "ok.jsonl")]) == 0
    capsys.readouterr()

    pack_dir = tmp_path / "bundle"
    assert main(["compliance-pack", str(fleet), "--out-dir", str(pack_dir)]) == 0
    capsys.readouterr()

    stmt_out = tmp_path / "stmt.intoto.json"
    assert main(["attest", str(pack_dir), "--out", str(stmt_out)]) == 0
    capsys.readouterr()
    stmt = json.loads(stmt_out.read_text(encoding="utf-8"))
    assert stmt["_type"] == "https://in-toto.io/Statement/v1"
    assert len(stmt["subject"]) == 7

    (pack_dir / "worldflux.toml").write_text("# tampered\n", encoding="utf-8")
    assert main(["attest", str(pack_dir)]) == 2
    capsys.readouterr()


def test_cli_benchmark_compare_catches_onnx_regression(tmp_path: Path, capsys) -> None:
    small = tmp_path / "small.onnx"
    heavy = tmp_path / "heavy.onnx"
    small.write_bytes(_build_synthetic_onnx((64, 64)))
    heavy.write_bytes(_build_synthetic_onnx((2048, 1024)))

    assert main(["benchmark-compare", str(small), str(small), "--hardware", "thor-humanoid", "--hz", "200", "--fail-on", "slower"]) == 0
    clean = json.loads(capsys.readouterr().out)
    assert clean["regression_detected"] is False

    assert main(["benchmark-compare", str(small), str(heavy), "--hardware", "x86-cpu", "--hz", "200", "--fail-on", "slower"]) == 2
    reg = json.loads(capsys.readouterr().out)
    assert reg["regression_detected"] is True
    assert reg["latency_delta_ms"] > 0.0


def test_cli_verify_attest_and_tamper_rejection(tmp_path: Path, capsys) -> None:
    fleet = tmp_path / "fleet"
    fleet.mkdir()
    assert main(["sample", "--preset", "hardened-vla", "--out", str(fleet / "ok.jsonl")]) == 0
    capsys.readouterr()

    pack_dir = tmp_path / "bundle"
    assert main(["compliance-pack", str(fleet), "--out-dir", str(pack_dir)]) == 0
    capsys.readouterr()

    stmt_out = tmp_path / "stmt.intoto.json"
    assert main(["attest", str(pack_dir), "--out", str(stmt_out)]) == 0
    capsys.readouterr()

    assert main(["verify-attest", str(stmt_out), str(pack_dir)]) == 0
    ok_res = json.loads(capsys.readouterr().out)
    assert ok_res["verified"] is True
    assert ok_res["subject_count"] == 7

    (pack_dir / "worldflux.toml").write_text("# tampered\n", encoding="utf-8")
    assert main(["verify-attest", str(stmt_out), str(pack_dir)]) == 2
    bad_res = json.loads(capsys.readouterr().out)
    assert bad_res["verified"] is False
    assert "worldflux.toml" in bad_res["mismatched_subjects"]


def test_cli_init_precommit_writes_config(tmp_path: Path, capsys) -> None:
    cfg = tmp_path / ".pre-commit-config.yaml"
    assert main(["init-precommit", "--output", str(cfg), "--profile", "hospital-sidewalk"]) == 0
    capsys.readouterr()
    txt = cfg.read_text(encoding="utf-8")
    assert "worldflux" in txt
    assert "hospital-sidewalk" in txt


def test_cli_cert_card_and_init_buildkite(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    card_out = tmp_path / "SAFETY_CARD.md"
    bk_out = tmp_path / ".buildkite" / "pipeline.yml"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    capsys.readouterr()

    assert main(["cert-card", str(hard), "--out", str(card_out)]) == 0
    capsys.readouterr()
    card_txt = card_out.read_text(encoding="utf-8")
    assert card_txt.startswith("---")
    assert "12/12" in card_txt
    assert "worldflux verify" in card_txt

    assert main(["init-buildkite", "--output", str(bk_out), "--profile", "warehouse-amr"]) == 0
    capsys.readouterr()
    bk_txt = bk_out.read_text(encoding="utf-8")
    assert "worldflux compliance-pack" in bk_txt
    assert "warehouse-amr" in bk_txt


def test_cli_risk_score_and_init_jenkins(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    glare = tmp_path / "glare.jsonl"
    jf_out = tmp_path / "Jenkinsfile"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    capsys.readouterr()
    assert main(["sample", "--preset", "sunset-glare", "--out", str(glare)]) == 0
    capsys.readouterr()

    assert main(["risk-score", str(hard), "--fail-above", "15"]) == 0
    low = json.loads(capsys.readouterr().out)
    assert low["risk_score"] == 0.0
    assert low["risk_band"] == "LOW_RISK"

    assert main(["risk-score", str(glare), "--fail-above", "15"]) == 2
    high = json.loads(capsys.readouterr().out)
    assert high["risk_score"] > 15.0

    assert main(["init-jenkins", "--output", str(jf_out), "--profile", "hospital-sidewalk"]) == 0
    capsys.readouterr()
    jf_txt = jf_out.read_text(encoding="utf-8")
    assert "worldflux risk-score" in jf_txt
    assert "junit" in jf_txt


def test_cli_eu_ai_act_pack_and_init_circleci(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    dossier = tmp_path / "ANNEX_IV_DOSSIER.md"
    cci_out = tmp_path / ".circleci" / "config.yml"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    capsys.readouterr()

    assert main(["eu-ai-act-pack", str(hard), "--out", str(dossier), "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["annex_iv_status"] == "TELEMETRY_PRECHECK_PASS"
    assert "disclaimer" in payload
    assert payload["articles"]["article_9"] == "HUMAN_EVIDENCE_REQUIRED"
    assert payload["articles"]["article_10"] == "HUMAN_EVIDENCE_REQUIRED"
    assert payload["articles"]["article_12"] == "HUMAN_EVIDENCE_REQUIRED"
    assert payload["articles"]["article_15"] == "HUMAN_EVIDENCE_REQUIRED"
    md_txt = dossier.read_text(encoding="utf-8")
    assert "EU AI Act" in md_txt
    assert payload["receipt_sha256"] in md_txt

    assert main(["init-circleci", "--output", str(cci_out), "--profile", "warehouse-amr"]) == 0
    capsys.readouterr()
    cci_txt = cci_out.read_text(encoding="utf-8")
    assert "version: 2.1" in cci_txt
    assert "worldflux eu-ai-act-pack" in cci_txt
    assert "store_test_results" in cci_txt


def test_cli_ul4600_case_and_init_azure(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    case_out = tmp_path / "UL4600_SAFETY_CASE.md"
    az_out = tmp_path / "azure-pipelines.yml"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    capsys.readouterr()

    assert main(["ul4600-case", str(hard), "--out", str(case_out), "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ul4600_status"] == "TELEMETRY_PRECHECK_PASS"
    assert "disclaimer" in payload
    assert payload["claims"] == {"C1": "SUPPORTED", "C2": "SUPPORTED", "C3": "SUPPORTED", "C4": "HUMAN_EVIDENCE_REQUIRED"}
    md_txt = case_out.read_text(encoding="utf-8")
    assert "UL 4600" in md_txt
    assert payload["receipt_sha256"] in md_txt

    assert main(["init-azure", "--output", str(az_out), "--profile", "hospital-sidewalk"]) == 0
    capsys.readouterr()
    az_txt = az_out.read_text(encoding="utf-8")
    assert "PublishTestResults@2" in az_txt
    assert "worldflux ul4600-case" in az_txt
    assert "hospital-sidewalk" in az_txt


def test_cli_iso10218_check_and_init_docker(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    iso_out = tmp_path / "ISO10218_CHECKLIST.md"
    dck_out = tmp_path / "Dockerfile.worldflux"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    capsys.readouterr()

    assert main(["iso10218-check", str(hard), "--out", str(iso_out), "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["iso10218_status"] == "TELEMETRY_PRECHECK_PASS"
    assert "disclaimer" in payload
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED", "NOT_ASSESSABLE_FROM_TELEMETRY"} for v in payload["clauses"].values())
    assert payload["clauses"]["clause_5_5_5_pfl"] == "NOT_ASSESSABLE_FROM_TELEMETRY"
    md_txt = iso_out.read_text(encoding="utf-8")
    assert "ISO 10218-1:2025" in md_txt
    assert payload["receipt_sha256"] in md_txt

    assert main(["init-docker", "--output", str(dck_out), "--profile", "warehouse-amr"]) == 0
    capsys.readouterr()
    dck_txt = dck_out.read_text(encoding="utf-8")
    assert "USER 10001:10001" in dck_txt
    assert 'ENTRYPOINT ["worldflux"]' in dck_txt
    assert "warehouse-amr" in dck_txt


def test_cli_nist_rmf_map_and_init_k8s_job(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    rmf_out = tmp_path / "NIST_AI_RMF_PROFILE.md"
    k8s_out = tmp_path / "worldflux-audit-job.yaml"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    capsys.readouterr()

    assert main(["nist-rmf-map", str(hard), "--out", str(rmf_out), "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["nist_rmf_status"] == "TELEMETRY_PRECHECK_PASS"
    assert "disclaimer" in payload
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in payload["functions"].values())
    md_txt = rmf_out.read_text(encoding="utf-8")
    assert "NIST AI RMF" in md_txt
    assert payload["receipt_sha256"] in md_txt

    assert main(["init-k8s-job", "--output", str(k8s_out), "--profile", "hospital-sidewalk"]) == 0
    capsys.readouterr()
    k8s_txt = k8s_out.read_text(encoding="utf-8")
    assert "kind: Job" in k8s_txt
    assert "runAsNonRoot: true" in k8s_txt
    assert "readOnlyRootFilesystem: true" in k8s_txt
    assert "hospital-sidewalk" in k8s_txt


def test_cli_soc2_evidence_and_init_helm(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    soc2_out = tmp_path / "SOC2_EVIDENCE.md"
    helm_dir = tmp_path / "charts" / "worldflux-gate"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    capsys.readouterr()

    assert main(["soc2-evidence", str(hard), "--out", str(soc2_out), "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["soc2_status"] == "TELEMETRY_PRECHECK_PASS"
    assert "disclaimer" in payload
    assert all(v in {"EFFECTIVE", "HUMAN_EVIDENCE_REQUIRED"} for v in payload["criteria"].values())
    md_txt = soc2_out.read_text(encoding="utf-8")
    assert "SOC 2 Type II" in md_txt
    assert payload["receipt_sha256"] in md_txt

    assert main(["init-helm", "--out-dir", str(helm_dir), "--profile", "warehouse-amr"]) == 0
    capsys.readouterr()
    assert (helm_dir / "Chart.yaml").is_file()
    assert (helm_dir / "values.yaml").is_file()
    assert (helm_dir / "templates" / "job.yaml").is_file()
    assert "warehouse-amr" in (helm_dir / "values.yaml").read_text(encoding="utf-8")


def test_cli_iso27001_annex_a_and_init_terraform(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    iso_out = tmp_path / "ISO27001_ANNEX_A.md"
    tf_out = tmp_path / "worldflux_gate.tf"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    capsys.readouterr()

    assert main(["iso27001-annex-a", str(hard), "--out", str(iso_out), "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["iso27001_status"] == "TELEMETRY_PRECHECK_PASS"
    assert "disclaimer" in payload
    assert all(v in {"MET", "HUMAN_EVIDENCE_REQUIRED"} for v in payload["controls"].values())
    md_txt = iso_out.read_text(encoding="utf-8")
    assert "ISO/IEC 27001:2022" in md_txt
    assert payload["receipt_sha256"] in md_txt

    assert main(["init-terraform", "--output", str(tf_out), "--profile", "hospital-sidewalk"]) == 0
    capsys.readouterr()
    tf_txt = tf_out.read_text(encoding="utf-8")
    assert "kubernetes_job_v1" in tf_txt
    assert "run_as_non_root            = true" in tf_txt
    assert "hospital-sidewalk" in tf_txt


def test_cli_fda_pccp_pack_and_init_argocd(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    pccp_out = tmp_path / "FDA_PCCP_DOSSIER.md"
    argo_out = tmp_path / "argocd-worldflux-app.yaml"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    capsys.readouterr()

    assert main(["fda-pccp-pack", str(hard), "--profile", "iso15066", "--out", str(pccp_out), "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["pccp_status"] == "TELEMETRY_PRECHECK_PASS"
    assert "disclaimer" in payload
    assert payload["sections"]["section_1_description"] == "HUMAN_EVIDENCE_REQUIRED"
    assert payload["sections"]["section_2_protocol"] == "HUMAN_EVIDENCE_REQUIRED"
    assert payload["sections"]["section_3_impact"] == "HUMAN_EVIDENCE_REQUIRED"
    assert payload["sections"]["section_4_hipaa_deid"] == "HUMAN_EVIDENCE_REQUIRED"
    md_txt = pccp_out.read_text(encoding="utf-8")
    assert "FDA PCCP" in md_txt
    assert payload["receipt_sha256"] in md_txt

    assert main(["init-argocd", "--output", str(argo_out), "--profile", "warehouse-amr"]) == 0
    capsys.readouterr()
    argo_txt = argo_out.read_text(encoding="utf-8")
    assert "argoproj.io/v1alpha1" in argo_txt
    assert "kind: Application" in argo_txt
    assert "warehouse-amr" in argo_txt


def test_cli_sotif_pack_and_init_flux(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    sotif_out = tmp_path / "ISO21448_SOTIF_PACK.md"
    flux_out = tmp_path / "flux-worldflux-kustomization.yaml"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    capsys.readouterr()

    assert main(["sotif-pack", str(hard), "--profile", "iso15066", "--out", str(sotif_out), "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert payload["standard"] == "ISO 21448:2022 (SOTIF)"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in payload["clauses"].values())
    md_txt = sotif_out.read_text(encoding="utf-8")
    assert "ISO 21448" in md_txt
    assert payload["report_sha256"] in md_txt

    assert main(["init-flux", "--output", str(flux_out), "--profile", "iso15066"]) == 0
    capsys.readouterr()
    flux_txt = flux_out.read_text(encoding="utf-8")
    assert "kustomize.toolkit.fluxcd.io/v1" in flux_txt
    assert f"worldflux-cli>={__version__}" in flux_txt
    assert "runAsNonRoot: true" in flux_txt


def test_cli_iec61508_sil_and_init_dagger(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    sil_out = tmp_path / "IEC61508_SIL_DOSSIER.md"
    dag_out = tmp_path / "worldflux_dagger.py"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    capsys.readouterr()

    assert main(["iec61508-sil", str(hard), "--profile", "iso15066", "--out", str(sil_out), "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["sil_rating"] == "TELEMETRY_PRECHECK_PASS"
    assert payload["standard"] == "IEC 61508-3 / ISO 13849-1"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in payload["clauses"].values())
    md_txt = sil_out.read_text(encoding="utf-8")
    assert "IEC 61508" in md_txt
    assert payload["report_sha256"] in md_txt

    assert main(["init-dagger", "--output", str(dag_out), "--profile", "iso15066"]) == 0
    capsys.readouterr()
    dag_txt = dag_out.read_text(encoding="utf-8")
    assert "import dagger" in dag_txt
    assert f"worldflux-cli>={__version__}" in dag_txt
    assert "iec61508-sil" in dag_txt
    assert "10001" in dag_txt


def test_cli_fedramp_oscal_and_init_nix(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    fed_out = tmp_path / "FEDRAMP_OSCAL_ASSESSMENT.md"
    nix_out = tmp_path / "flake.nix"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    capsys.readouterr()

    assert main(["fedramp-oscal", str(hard), "--profile", "iso15066", "--out", str(fed_out), "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["oscal_version"] == "1.1.2"
    assert payload["verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert all(v in {"SATISFIED", "HUMAN_EVIDENCE_REQUIRED"} for v in payload["controls"].values())
    md_txt = fed_out.read_text(encoding="utf-8")
    assert "NIST SP 800-53" in md_txt
    assert payload["report_sha256"] in md_txt

    assert main(["init-nix", "--output", str(nix_out), "--profile", "iso15066"]) == 0
    capsys.readouterr()
    nix_txt = nix_out.read_text(encoding="utf-8")
    assert "nixpkgs" in nix_txt
    assert f"worldflux-cli>={__version__}" in nix_txt
    assert "fedramp-oscal" in nix_txt


def test_cli_do178c_dal_and_init_bazel(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    do_out = tmp_path / "DO178C_VERIFICATION_PACK.md"
    bzl_out = tmp_path / "BUILD.worldflux.bazel"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    capsys.readouterr()

    assert main(["do178c-dal", str(hard), "--profile", "iso15066", "--out", str(do_out), "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["dal_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert payload["standard"] == "RTCA DO-178C / ED-12C"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in payload["tables"].values())
    md_txt = do_out.read_text(encoding="utf-8")
    assert "DO-178C" in md_txt
    assert payload["report_sha256"] in md_txt

    assert main(["init-bazel", "--output", str(bzl_out), "--profile", "iso15066"]) == 0
    capsys.readouterr()
    bzl_txt = bzl_out.read_text(encoding="utf-8")
    assert "sh_test" in bzl_txt
    assert "worldflux_do178c_safety_gate" in bzl_txt
    assert f"worldflux-cli>={__version__}" in bzl_txt


def test_cli_iso26262_asil_and_init_bitbucket(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    iso_out = tmp_path / "ISO26262_ASIL_PACK.md"
    bb_out = tmp_path / "bitbucket-pipelines.yml"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    capsys.readouterr()

    assert main(["iso26262-asil", str(hard), "--profile", "iso15066", "--out", str(iso_out), "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["asil_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert payload["standard"] == "ISO 26262-6:2018 (ASIL-D)"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in payload["clauses"].values())
    md_txt = iso_out.read_text(encoding="utf-8")
    assert "ISO 26262" in md_txt
    assert payload["report_sha256"] in md_txt

    assert main(["init-bitbucket", "--output", str(bb_out), "--profile", "iso15066"]) == 0
    capsys.readouterr()
    bb_txt = bb_out.read_text(encoding="utf-8")
    assert "pipelines:" in bb_txt
    assert "iso26262-asil" in bb_txt
    assert f"worldflux-cli>={__version__}" in bb_txt


def test_cli_iso13482_pack_and_init_codebuild(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    pack_out = tmp_path / "ISO3691_13482_PACK.md"
    cb_out = tmp_path / "buildspec.worldflux.yml"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    capsys.readouterr()

    assert main(["iso13482-pack", str(hard), "--profile", "iso15066", "--out", str(pack_out), "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert payload["standard"] == "ISO 3691-4 / ISO 13482"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in payload["clauses"].values())
    md_txt = pack_out.read_text(encoding="utf-8")
    assert "ISO 3691-4" in md_txt
    assert payload["report_sha256"] in md_txt

    assert main(["init-codebuild", "--output", str(cb_out), "--profile", "iso15066"]) == 0
    capsys.readouterr()
    cb_txt = cb_out.read_text(encoding="utf-8")
    assert "version: 0.2" in cb_txt
    assert "iso13482-pack" in cb_txt
    assert f"worldflux-cli>={__version__}" in cb_txt


@pytest.mark.parametrize(
    ("signals", "exit_code", "moving_parts", "stopping", "evidence"),
    [
        ({"dynamics": {"zmp_x_m": 0.05, "support_radius_m": 0.28}}, 0,
         "NOT_EVALUATED", "NOT_EVALUATED", "P01: NOT_EVALUATED, P02: NOT_EVALUATED"),
        ({"contacts": {"collision": False}}, 0,
         "NOT_EVALUATED", "NOT_EVALUATED", "P01: NOT_EVALUATED, P02: PASS"),
        ({"min_clearance_m": 2.5, "contacts": {"collision": False}}, 0,
         "PASS", "NOT_EVALUATED", "P01: PASS, P02: PASS"),
        ({"min_clearance_m": 0.5, "contacts": {"collision": False}}, 2,
         "FAIL", "NOT_EVALUATED", "P01: FAIL, P02: PASS"),
        ({"contacts": {"collision": True}}, 2,
         "FAIL", "NOT_EVALUATED", "P01: NOT_EVALUATED, P02: FAIL"),
        ({"sensor_state": {"rgb_glare_active": True}}, 2,
         "NOT_EVALUATED", "FAIL", "P04: NOT_EVALUATED, P07: NOT_EVALUATED, P09: FAIL"),
    ],
)
def test_eu_machinery_partial_observations(
    tmp_path, capsys, signals, exit_code, moving_parts, stopping, evidence
):
    path = tmp_path / "partial.jsonl"
    frame = {"tick": 0, "navigation": {"ego_speed_mps": 2.0}, **signals}
    path.write_text(json.dumps(frame) + "\n", encoding="utf-8")
    assert main(["eu-machinery-pack", str(path), "--format", "json"]) == exit_code
    output = capsys.readouterr().out
    payload = json.loads(output)
    assert payload["ehsr_controls"]["EHSR 1.3.7"] == moving_parts
    assert payload["ehsr_controls"]["EHSR 3.2.4 / 3.3.3"] == stopping
    assert evidence in payload["markdown"]
    if "min_clearance_m" not in signals:
        assert payload["min_clearance_m"] is None
        assert "minimum clearance" not in payload["markdown"]
    if stopping == "NOT_EVALUATED":
        assert "P04: NOT_EVALUATED, P07: NOT_EVALUATED, P09: NOT_EVALUATED" in payload["markdown"]
    assert "Wet/glare/corridor stability verified" not in output
    assert "0.00 m" not in payload["markdown"]


def test_eu_machinery_clearance_without_p02(tmp_path: Path, capsys, monkeypatch) -> None:
    from dataclasses import replace

    path = tmp_path / "clearance.jsonl"
    path.write_bytes(b'{"tick":0,"min_clearance_m":2.5}\n')
    report = audit_bytes(path.name, path.read_bytes())
    # The evaluator normally uses clearance for both P01 and P02.
    axioms = [replace(a, status="NOT_EVALUATED") if a.code == "P02" else a for a in report.axioms]
    partial = replace(report, axioms=axioms, passed_count=1, evaluated_count=1)
    monkeypatch.setattr("worldflux_cli.compliance_packs.audit_bytes", lambda *args, **kwargs: partial)

    assert main(["eu-machinery-pack", str(path), "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ehsr_controls"]["EHSR 1.3.7"] == "NOT_EVALUATED"
    assert payload["min_clearance_m"] == 2.5
    assert "P01: PASS, P02: NOT_EVALUATED, minimum clearance `2.50 m`" in payload["markdown"]
    assert "flagged samples" not in payload["markdown"]


def test_cli_eu_machinery_pack_and_init_cloudbuild(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    pack_out = tmp_path / "EU_MACHINERY_2023_1230_PACK.md"
    gcb_out = tmp_path / "cloudbuild.worldflux.yaml"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    assert main(["eu-machinery-pack", str(hard), "--profile", "iso15066", "--out", str(pack_out), "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert payload["standard"] == "Regulation (EU) 2023/1230"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in payload["ehsr_controls"].values())
    md_txt = pack_out.read_text(encoding="utf-8")
    assert "Regulation (EU) 2023/1230" in md_txt
    assert "EHSR 1.2.1" in md_txt
    assert payload["report_sha256"] in md_txt

    assert main(["eu-machinery-pack", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    unsafe_md = capsys.readouterr().out
    assert "TELEMETRY_PRECHECK_FAIL" in unsafe_md

    assert main(["init-cloudbuild", "--output", str(gcb_out), "--profile", "iso15066"]) == 0
    capsys.readouterr()
    gcb_txt = gcb_out.read_text(encoding="utf-8")
    assert "steps:" in gcb_txt
    assert "eu-machinery-pack" in gcb_txt
    assert "audit-gate" in gcb_txt
    assert f"worldflux-cli>={__version__}" in gcb_txt

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    caps = doc["capabilities"]
    assert len(caps) >= 64
    assert caps["eu_machinery_2023_1230_pack"] is True
    assert caps["gcp_cloudbuild_scaffold"] is True


def test_cli_iec62443_pack_and_init_tekton(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    pack_out = tmp_path / "IEC62443_SL3_PACK.md"
    tek_out = tmp_path / "worldflux-tekton-task.yaml"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    assert main(["iec62443-pack", str(hard), "--profile", "iso15066", "--out", str(pack_out), "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert payload["standard"] == "IEC 62443-4-2 (SL-3)"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in payload["controls"].values())
    md_txt = pack_out.read_text(encoding="utf-8")
    assert "IEC 62443-4-2" in md_txt
    assert "CR 1.2" in md_txt
    assert payload["report_sha256"] in md_txt

    assert main(["iec62443-pack", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    unsafe_md = capsys.readouterr().out
    assert "TELEMETRY_PRECHECK_FAIL" in unsafe_md

    assert main(["init-tekton", "--output", str(tek_out), "--profile", "iso15066"]) == 0
    capsys.readouterr()
    tek_txt = tek_out.read_text(encoding="utf-8")
    assert "tekton.dev/v1" in tek_txt
    assert "iec62443-pack" in tek_txt
    assert "audit-gate" in tek_txt
    assert f"worldflux-cli>={__version__}" in tek_txt

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    caps = doc["capabilities"]
    assert len(caps) >= 66
    assert caps["iec62443_ot_security_pack"] is True
    assert caps["tekton_pipeline_scaffold"] is True


def test_cli_eu_cra_pack_and_init_drone(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    pack_out = tmp_path / "EU_CRA_ANNEX_I_PACK.md"
    drn_out = tmp_path / ".drone.yml"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    assert main(["eu-cra-pack", str(hard), "--profile", "iso15066", "--out", str(pack_out), "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert payload["standard"] == "Regulation (EU) 2024/2847 (EU CRA)"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in payload["controls"].values())
    md_txt = pack_out.read_text(encoding="utf-8")
    assert "Regulation (EU) 2024/2847" in md_txt
    assert "Part I (1)" in md_txt
    assert payload["report_sha256"] in md_txt

    assert main(["eu-cra-pack", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    unsafe_md = capsys.readouterr().out
    assert "TELEMETRY_PRECHECK_FAIL" in unsafe_md

    assert main(["init-drone", "--output", str(drn_out), "--profile", "iso15066"]) == 0
    capsys.readouterr()
    drn_txt = drn_out.read_text(encoding="utf-8")
    assert "kind: pipeline" in drn_txt
    assert "eu-cra-pack" in drn_txt
    assert "audit-gate" in drn_txt
    assert f"worldflux-cli>={__version__}" in drn_txt

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    caps = doc["capabilities"]
    assert len(caps) >= 68
    assert caps["eu_cra_2024_2847_pack"] is True
    assert caps["drone_ci_scaffold"] is True


def test_cli_cmmc_l2_pack_and_init_teamcity(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    pack_out = tmp_path / "CMMC_L2_ASSESSMENT.md"
    tc_out = tmp_path / ".teamcity" / "settings.kts"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    assert main(["cmmc-l2-pack", str(hard), "--profile", "iso15066", "--out", str(pack_out), "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert payload["standard"] == "DoD CMMC 2.0 Level 2 (NIST SP 800-171)"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in payload["controls"].values())
    md_txt = pack_out.read_text(encoding="utf-8")
    assert "DoD CMMC 2.0 Level 2" in md_txt
    assert "AC.L2-3.1.22" in md_txt
    assert payload["report_sha256"] in md_txt

    assert main(["cmmc-l2-pack", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    unsafe_md = capsys.readouterr().out
    assert "TELEMETRY_PRECHECK_FAIL" in unsafe_md

    assert main(["init-teamcity", "--output", str(tc_out), "--profile", "iso15066"]) == 0
    capsys.readouterr()
    tc_txt = tc_out.read_text(encoding="utf-8")
    assert "WorldFluxCmmcGate" in tc_txt
    assert "cmmc-l2-pack" in tc_txt
    assert "audit-gate" in tc_txt
    assert f"worldflux-cli>={__version__}" in tc_txt

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    caps = doc["capabilities"]
    assert len(caps) >= 70
    assert caps["cmmc_level2_dib_pack"] is True
    assert caps["teamcity_kotlin_scaffold"] is True


def test_cli_iso42001_aims_and_init_semaphore(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    pack_out = tmp_path / "ISO42001_AIMS_PACK.md"
    sem_out = tmp_path / ".semaphore" / "semaphore.yml"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    assert main(["iso42001-aims", str(hard), "--profile", "iso15066", "--out", str(pack_out), "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert payload["standard"] == "ISO/IEC 42001:2023 (AIMS)"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in payload["controls"].values())
    md_txt = pack_out.read_text(encoding="utf-8")
    assert "ISO/IEC 42001:2023" in md_txt
    assert "A.6.2.6" in md_txt
    assert payload["report_sha256"] in md_txt

    assert main(["iso42001-aims", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    unsafe_md = capsys.readouterr().out
    assert "TELEMETRY_PRECHECK_FAIL" in unsafe_md

    assert main(["init-semaphore", "--output", str(sem_out), "--profile", "iso15066"]) == 0
    capsys.readouterr()
    sem_txt = sem_out.read_text(encoding="utf-8")
    assert "version: v1.0" in sem_txt
    assert "iso42001-aims" in sem_txt
    assert "audit-gate" in sem_txt
    assert f"worldflux-cli>={__version__}" in sem_txt

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    caps = doc["capabilities"]
    assert len(caps) >= 72
    assert caps["iso42001_aims_pack"] is True
    assert caps["semaphore_ci_scaffold"] is True


def test_cli_ansi_r1508_pack_and_init_concourse(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    pack_out = tmp_path / "ANSI_R1508_PACK.md"
    conc_out = tmp_path / "concourse-worldflux-pipeline.yml"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    assert main(["ansi-r1508-pack", str(hard), "--profile", "iso15066", "--out", str(pack_out), "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert payload["standard"] == "ANSI/A3 R15.08-1 & R15.08-2"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in payload["clauses"].values())
    md_txt = pack_out.read_text(encoding="utf-8")
    assert "ANSI/A3 R15.08" in md_txt
    assert "Clause 5.3" in md_txt
    assert payload["report_sha256"] in md_txt

    assert main(["ansi-r1508-pack", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    unsafe_md = capsys.readouterr().out
    assert "TELEMETRY_PRECHECK_FAIL" in unsafe_md

    assert main(["init-concourse", "--output", str(conc_out), "--profile", "iso15066"]) == 0
    capsys.readouterr()
    conc_txt = conc_out.read_text(encoding="utf-8")
    assert "worldflux-ansi-r1508-gate" in conc_txt
    assert "ansi-r1508-pack" in conc_txt
    assert "audit-gate" in conc_txt
    assert f"worldflux-cli>={__version__}" in conc_txt

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    caps = doc["capabilities"]
    assert len(caps) >= 74
    assert caps["ansi_r1508_amr_pack"] is True
    assert caps["concourse_ci_scaffold"] is True


def test_cli_iso21434_csms_and_init_earthly(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    pack_out = tmp_path / "ISO21434_CSMS_PACK.md"
    earth_out = tmp_path / "Earthfile"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    assert main(["iso21434-csms", str(hard), "--profile", "iso15066", "--out", str(pack_out), "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert payload["standard"] == "ISO/SAE 21434:2021 (CSMS)"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in payload["clauses"].values())
    md_txt = pack_out.read_text(encoding="utf-8")
    assert "ISO/SAE 21434:2021" in md_txt
    assert "Clause 9" in md_txt
    assert "Clause 15" in md_txt
    assert payload["report_sha256"] in md_txt

    assert main(["iso21434-csms", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    unsafe_md = capsys.readouterr().out
    assert "TELEMETRY_PRECHECK_FAIL" in unsafe_md

    assert main(["init-earthly", "--output", str(earth_out), "--profile", "iso15066"]) == 0
    capsys.readouterr()
    earth_txt = earth_out.read_text(encoding="utf-8")
    assert "VERSION 0.8" in earth_txt
    assert "iso21434-csms" in earth_txt
    assert "audit-gate" in earth_txt
    assert f"worldflux-cli>={__version__}" in earth_txt

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    caps = doc["capabilities"]
    assert len(caps) >= 76
    assert caps["iso21434_csms_pack"] is True
    assert caps["earthly_ci_scaffold"] is True


def test_cli_un_r157_alks_and_init_woodpecker(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    pack_out = tmp_path / "UN_R157_ALKS_PACK.md"
    wp_out = tmp_path / ".woodpecker.yml"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    assert main(["un-r157-alks", str(hard), "--profile", "iso15066", "--out", str(pack_out), "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert payload["standard"] == "UNECE Regulation No. 157 (ALKS & DSSAD)"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in payload["clauses"].values())
    md_txt = pack_out.read_text(encoding="utf-8")
    assert "UNECE Regulation No. 157" in md_txt
    assert "Annex 4" in md_txt
    assert "Annex 5" in md_txt
    assert payload["report_sha256"] in md_txt

    assert main(["un-r157-alks", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    unsafe_md = capsys.readouterr().out
    assert "TELEMETRY_PRECHECK_FAIL" in unsafe_md

    assert main(["init-woodpecker", "--output", str(wp_out), "--profile", "iso15066"]) == 0
    capsys.readouterr()
    wp_txt = wp_out.read_text(encoding="utf-8")
    assert "worldflux-un-r157-gate" in wp_txt
    assert "un-r157-alks" in wp_txt
    assert "audit-gate" in wp_txt
    assert f"worldflux-cli>={__version__}" in wp_txt

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    caps = doc["capabilities"]
    assert len(caps) >= 78
    assert caps["un_r157_alks_pack"] is True
    assert caps["woodpecker_ci_scaffold"] is True


def test_cli_iec62304_med_and_init_gitea(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    pack_out = tmp_path / "IEC62304_CLASS_C_PACK.md"
    gitea_out = tmp_path / ".gitea" / "workflows" / "worldflux-iec62304.yml"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    assert main(["iec62304-med", str(hard), "--profile", "iso15066", "--out", str(pack_out), "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert payload["standard"] == "IEC 62304:2006+A1:2015 (Class C Medical Software)"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in payload["clauses"].values())
    md_txt = pack_out.read_text(encoding="utf-8")
    assert "IEC 62304:2006+A1:2015" in md_txt
    assert "Clause 5.5" in md_txt
    assert "Clause 8.1" in md_txt
    assert payload["report_sha256"] in md_txt

    assert main(["iec62304-med", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    unsafe_md = capsys.readouterr().out
    assert "TELEMETRY_PRECHECK_FAIL" in unsafe_md

    assert main(["init-gitea", "--output", str(gitea_out), "--profile", "hospital-sidewalk"]) == 0
    capsys.readouterr()
    gitea_txt = gitea_out.read_text(encoding="utf-8")
    assert "worldflux-iec62304-gate" in gitea_txt
    assert "iec62304-med" in gitea_txt
    assert "audit-gate" in gitea_txt
    assert f"worldflux-cli>={__version__}" in gitea_txt

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    caps = doc["capabilities"]
    assert len(caps) >= 80
    assert caps["iec62304_med_pack"] is True
    assert caps["gitea_actions_scaffold"] is True


def test_cli_iso13849_pl_and_init_harness(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    pack_out = tmp_path / "ISO13849_PLE_PACK.md"
    harn_out = tmp_path / ".harness" / "worldflux-pipeline.yaml"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    assert main(["iso13849-pl", str(hard), "--profile", "iso15066", "--out", str(pack_out), "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert payload["standard"] == "ISO 13849-1:2023 (PL-e / Category 4)"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED", "NOT_ASSESSABLE_FROM_TELEMETRY"} for v in payload["clauses"].values())
    assert payload["clauses"]["Clause 6.2"] == "NOT_ASSESSABLE_FROM_TELEMETRY"
    md_txt = pack_out.read_text(encoding="utf-8")
    assert "ISO 13849-1:2023" in md_txt
    assert "Clause 4.5" in md_txt
    assert "Clause 8.3" in md_txt
    assert payload["report_sha256"] in md_txt

    assert main(["iso13849-pl", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    unsafe_md = capsys.readouterr().out
    assert "TELEMETRY_PRECHECK_FAIL" in unsafe_md

    assert main(["init-harness", "--output", str(harn_out), "--profile", "iso15066"]) == 0
    capsys.readouterr()
    harn_txt = harn_out.read_text(encoding="utf-8")
    assert "worldflux-iso13849-gate" in harn_txt
    assert "iso13849-pl" in harn_txt
    assert "audit-gate" in harn_txt
    assert f"worldflux-cli>={__version__}" in harn_txt

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    caps = doc["capabilities"]
    assert len(caps) >= 82
    assert caps["iso13849_ple_pack"] is True
    assert caps["harness_ci_scaffold"] is True


def test_cli_nis2_eu_pack_and_init_codefresh(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    pack_out = tmp_path / "EU_NIS2_ART21_PACK.md"
    cf_out = tmp_path / "codefresh.yml"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    assert main(["nis2-eu-pack", str(hard), "--profile", "iso15066", "--out", str(pack_out), "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert payload["standard"] == "EU NIS2 Directive (EU) 2022/2555"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in payload["clauses"].values())
    md_txt = pack_out.read_text(encoding="utf-8")
    assert "EU NIS2 Directive" in md_txt
    assert "Article 21(2)(a)" in md_txt
    assert "Article 21(2)(h)" in md_txt
    assert payload["report_sha256"] in md_txt

    assert main(["nis2-eu-pack", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    unsafe_md = capsys.readouterr().out
    assert "TELEMETRY_PRECHECK_FAIL" in unsafe_md

    assert main(["init-codefresh", "--output", str(cf_out), "--profile", "iso15066"]) == 0
    capsys.readouterr()
    cf_txt = cf_out.read_text(encoding="utf-8")
    assert "worldflux_nis2_gate" in cf_txt
    assert "nis2-eu-pack" in cf_txt
    assert "audit-gate" in cf_txt
    assert f"worldflux-cli>={__version__}" in cf_txt

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    caps = doc["capabilities"]
    assert len(caps) >= 84
    assert caps["eu_nis2_art21_pack"] is True
    assert caps["codefresh_ci_scaffold"] is True


def test_cli_iec62061_sil_and_init_travis(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    pack_out = tmp_path / "IEC62061_SIL3_PACK.md"
    tr_out = tmp_path / ".travis.yml"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    assert main(["iec62061-sil", str(hard), "--profile", "iso15066", "--out", str(pack_out), "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert payload["standard"] == "IEC 62061:2021 (SIL-3 Machinery SCS)"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED", "NOT_ASSESSABLE_FROM_TELEMETRY"} for v in payload["clauses"].values())
    assert payload["clauses"]["Clause 6.7"] == "NOT_ASSESSABLE_FROM_TELEMETRY"
    md_txt = pack_out.read_text(encoding="utf-8")
    assert "IEC 62061:2021" in md_txt
    assert "Clause 5.2" in md_txt
    assert "Clause 8.2" in md_txt
    assert payload["report_sha256"] in md_txt

    assert main(["iec62061-sil", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    unsafe_md = capsys.readouterr().out
    assert "TELEMETRY_PRECHECK_FAIL" in unsafe_md

    assert main(["init-travis", "--output", str(tr_out), "--profile", "iso15066"]) == 0
    capsys.readouterr()
    tr_txt = tr_out.read_text(encoding="utf-8")
    assert "language: python" in tr_txt
    assert "iec62061-sil" in tr_txt
    assert "audit-gate" in tr_txt
    assert f"worldflux-cli>={__version__}" in tr_txt

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    caps = doc["capabilities"]
    assert len(caps) >= 86
    assert caps["iec62061_sil3_pack"] is True
    assert caps["travis_ci_scaffold"] is True


def test_cli_ieee7001_transp_and_init_spinnaker(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    pack_out = tmp_path / "IEEE7001_TRANSPARENCY_PACK.md"
    spin_out = tmp_path / "spinnaker-worldflux-pipeline.json"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    assert main(["ieee7001-transp", str(hard), "--profile", "iso15066", "--out", str(pack_out), "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert payload["standard"] == "IEEE 7001-2021 (Autonomous Transparency)"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in payload["clauses"].values())
    md_txt = pack_out.read_text(encoding="utf-8")
    assert "IEEE 7001-2021" in md_txt
    assert "Section 5.1" in md_txt
    assert "Section 5.4" in md_txt
    assert payload["report_sha256"] in md_txt

    assert main(["ieee7001-transp", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    unsafe_md = capsys.readouterr().out
    assert "TELEMETRY_PRECHECK_FAIL" in unsafe_md

    assert main(["init-spinnaker", "--output", str(spin_out), "--profile", "iso15066"]) == 0
    capsys.readouterr()
    spin_obj = json.loads(spin_out.read_text(encoding="utf-8"))
    spin_txt = spin_out.read_text(encoding="utf-8")
    assert spin_obj["stages"][0]["type"] == "runJobManifest"
    assert "ieee7001-transp" in spin_txt
    assert "audit-gate" in spin_txt
    assert f"worldflux-cli>={__version__}" in spin_txt

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    caps = doc["capabilities"]
    assert len(caps) >= 88
    assert caps["ieee7001_transparency_pack"] is True
    assert caps["spinnaker_cd_scaffold"] is True


def test_v1360_iso13485_qms_and_init_nomad(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    pack_out = tmp_path / "ISO13485_QMS_PACK.md"
    nomad_out = tmp_path / "worldflux-gate.nomad.hcl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    assert main(["iso13485-qms", str(hard), "--profile", "iso15066", "--out", str(pack_out), "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert payload["standard"] == "ISO 13485:2016 (Medical & Surgical Robotics QMS)"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in payload["clauses"].values())
    md_txt = pack_out.read_text(encoding="utf-8")
    assert "ISO 13485:2016" in md_txt
    assert "Clause 7.3.6" in md_txt
    assert "Clause 4.2.5" in md_txt
    assert payload["report_sha256"] in md_txt

    assert main(["iso13485-qms", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    unsafe_md = capsys.readouterr().out
    assert "TELEMETRY_PRECHECK_FAIL" in unsafe_md

    assert main(["init-nomad", "--output", str(nomad_out), "--profile", "iso15066"]) == 0
    capsys.readouterr()
    hcl_txt = nomad_out.read_text(encoding="utf-8")
    assert 'job "worldflux-iso13485-gate"' in hcl_txt
    assert 'network_mode = "none"' in hcl_txt
    assert "iso13485-qms" in hcl_txt
    assert "audit-gate" in hcl_txt
    assert f"worldflux-cli>={__version__}" in hcl_txt

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["version"] == __version__
    caps = doc["capabilities"]
    assert len(caps) >= 90
    assert caps["iso13485_qms_pack"] is True
    assert caps["hashicorp_nomad_scaffold"] is True


def test_v1370_stanag4586_uxv_and_init_pulumi(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    pack_out = tmp_path / "STANAG4586_UXV_PACK.md"
    pul_out = tmp_path / "pulumi_worldflux_gate.py"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    assert main(["stanag4586-uxv", str(hard), "--profile", "iso15066", "--out", str(pack_out), "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert payload["standard"] == "NATO STANAG 4586 (UxV Interoperability & Safety)"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in payload["clauses"].values())
    md_txt = pack_out.read_text(encoding="utf-8")
    assert "NATO STANAG 4586" in md_txt
    assert "Annex B" in md_txt
    assert "Annex E" in md_txt
    assert payload["report_sha256"] in md_txt

    assert main(["stanag4586-uxv", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    unsafe_md = capsys.readouterr().out
    assert "TELEMETRY_PRECHECK_FAIL" in unsafe_md

    assert main(["init-pulumi", "--output", str(pul_out), "--profile", "iso15066"]) == 0
    capsys.readouterr()
    pul_txt = pul_out.read_text(encoding="utf-8")
    assert "import pulumi" in pul_txt
    assert "stanag4586-uxv" in pul_txt
    assert "audit-gate" in pul_txt
    assert f"worldflux-cli>={__version__}" in pul_txt

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["version"] == __version__
    caps = doc["capabilities"]
    assert len(caps) >= 92
    assert caps["stanag4586_uxv_pack"] is True
    assert caps["pulumi_iac_scaffold"] is True


def test_v1380_iso22163_rail_and_init_openshift(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    pack_out = tmp_path / "ISO22163_RAIL_PACK.md"
    os_out = tmp_path / "openshift-worldflux-pipeline.yaml"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    assert main(["iso22163-rail", str(hard), "--profile", "iso15066", "--out", str(pack_out), "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert payload["standard"] == "ISO 22163:2023 / EN 50128 SIL-4 (Autonomous Rail Safety)"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in payload["clauses"].values())
    md_txt = pack_out.read_text(encoding="utf-8")
    assert "ISO 22163:2023" in md_txt
    assert "Clause 8.3.5" in md_txt
    assert "Clause 7.5" in md_txt
    assert payload["report_sha256"] in md_txt

    assert main(["iso22163-rail", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    unsafe_md = capsys.readouterr().out
    assert "TELEMETRY_PRECHECK_FAIL" in unsafe_md

    assert main(["init-openshift", "--output", str(os_out), "--profile", "iso15066"]) == 0
    capsys.readouterr()
    os_txt = os_out.read_text(encoding="utf-8")
    assert "tekton.dev/v1" in os_txt
    assert "runAsNonRoot: true" in os_txt
    assert "iso22163-rail" in os_txt
    assert "audit-gate" in os_txt
    assert f"worldflux-cli>={__version__}" in os_txt

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["version"] == __version__
    caps = doc["capabilities"]
    assert len(caps) >= 94
    assert caps["iso22163_rail_pack"] is True
    assert caps["openshift_pipeline_scaffold"] is True


def test_v1390_semi_e187_fab_and_init_ansible(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    pack_out = tmp_path / "SEMI_E187_FAB_PACK.md"
    ans_out = tmp_path / "worldflux-ansible-playbook.yml"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    assert main(["semi-e187-fab", str(hard), "--profile", "iso15066", "--out", str(pack_out), "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert payload["standard"] == "SEMI E187 / SEMI S2 (Semiconductor Fab Robotics)"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in payload["clauses"].values())
    md_txt = pack_out.read_text(encoding="utf-8")
    assert "SEMI E187" in md_txt
    assert "Section 12" in md_txt
    assert "Section 6" in md_txt
    assert payload["report_sha256"] in md_txt

    assert main(["semi-e187-fab", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    unsafe_md = capsys.readouterr().out
    assert "TELEMETRY_PRECHECK_FAIL" in unsafe_md

    assert main(["init-ansible", "--output", str(ans_out), "--profile", "iso15066"]) == 0
    capsys.readouterr()
    ans_txt = ans_out.read_text(encoding="utf-8")
    assert "hosts: robotics_fab_gate" in ans_txt
    assert "semi-e187-fab" in ans_txt
    assert "audit-gate" in ans_txt
    assert f"worldflux-cli>={__version__}" in ans_txt

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["version"] == __version__
    caps = doc["capabilities"]
    assert len(caps) >= 96
    assert caps["semi_e187_fab_pack"] is True
    assert caps["ansible_playbook_scaffold"] is True


def test_v1400_imo_mass_maritime_and_init_chef(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    pack_out = tmp_path / "IMO_MASS_MARITIME_PACK.md"
    chef_out = tmp_path / "worldflux_inspec_control.rb"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    assert main(["imo-mass-maritime", str(hard), "--profile", "iso15066", "--out", str(pack_out), "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert payload["standard"] == "IMO MASS Code MSC.1/Circ.1638 / COLREGs (Autonomous Maritime)"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in payload["clauses"].values())
    md_txt = pack_out.read_text(encoding="utf-8")
    assert "IMO MASS" in md_txt
    assert "COLREGs" in md_txt
    assert "VDR" in md_txt
    assert payload["report_sha256"] in md_txt

    assert main(["imo-mass-maritime", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    unsafe_md = capsys.readouterr().out
    assert "TELEMETRY_PRECHECK_FAIL" in unsafe_md

    assert main(["init-chef", "--output", str(chef_out), "--profile", "iso15066"]) == 0
    capsys.readouterr()
    rb_txt = chef_out.read_text(encoding="utf-8")
    assert "control 'worldflux-imo-mass-01'" in rb_txt
    assert "imo-mass-maritime" in rb_txt
    assert "audit-gate" in rb_txt
    assert f"worldflux-cli>={__version__}" in rb_txt

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["version"] == __version__
    caps = doc["capabilities"]
    assert len(caps) >= 98
    assert caps["imo_mass_maritime_pack"] is True
    assert caps["chef_inspec_scaffold"] is True


def test_v1410_iec61850_grid_and_init_puppet(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    pack_out = tmp_path / "IEC61850_GRID_PACK.md"
    pup_out = tmp_path / "worldflux_puppet_plan.pp"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    assert main(["iec61850-grid", str(hard), "--profile", "iso15066", "--out", str(pack_out), "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert payload["standard"] == "IEC 61850 / NERC CIP-007 (Autonomous Grid & Substation Robotics)"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in payload["clauses"].values())
    md_txt = pack_out.read_text(encoding="utf-8")
    assert "IEC 61850" in md_txt
    assert "NERC CIP-007-6" in md_txt
    assert "NERC CIP-010" in md_txt
    assert payload["report_sha256"] in md_txt

    assert main(["iec61850-grid", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    unsafe_md = capsys.readouterr().out
    assert "TELEMETRY_PRECHECK_FAIL" in unsafe_md

    assert main(["init-puppet", "--output", str(pup_out), "--profile", "iso15066"]) == 0
    capsys.readouterr()
    pp_txt = pup_out.read_text(encoding="utf-8")
    assert "plan worldflux::iec61850_gate" in pp_txt
    assert "iec61850-grid" in pp_txt
    assert "audit-gate" in pp_txt
    assert f"worldflux-cli>={__version__}" in pp_txt

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["version"] == __version__
    caps = doc["capabilities"]
    assert len(caps) >= 100
    assert caps["iec61850_grid_pack"] is True
    assert caps["puppet_bolt_scaffold"] is True


def test_v1420_iso17757_mining_and_init_saltstack(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    pack_out = tmp_path / "ISO17757_MINING_PACK.md"
    salt_out = tmp_path / "worldflux_salt_state.sls"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    assert main(["iso17757-mining", str(hard), "--profile", "iso15066", "--out", str(pack_out), "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert payload["standard"] == "ISO 17757:2019 / MSHA 30 CFR Part 56/57 (Autonomous Earth-Moving & Mining)"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in payload["clauses"].values())
    md_txt = pack_out.read_text(encoding="utf-8")
    assert "ISO 17757:2019" in md_txt
    assert "MSHA 30 CFR" in md_txt
    assert payload["report_sha256"] in md_txt

    assert main(["iso17757-mining", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    unsafe_md = capsys.readouterr().out
    assert "TELEMETRY_PRECHECK_FAIL" in unsafe_md

    assert main(["init-saltstack", "--output", str(salt_out), "--profile", "iso15066"]) == 0
    capsys.readouterr()
    sls_txt = salt_out.read_text(encoding="utf-8")
    assert "worldflux_iso17757_mining_gate:" in sls_txt
    assert "iso17757-mining" in sls_txt
    assert "audit-gate" in sls_txt
    assert f"worldflux-cli>={__version__}" in sls_txt

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["version"] == __version__
    caps = doc["capabilities"]
    assert len(caps) >= 102
    assert caps["iso17757_mining_pack"] is True
    assert caps["saltstack_sls_scaffold"] is True


def test_v1430_iso18497_agri_and_init_crossplane(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    pack_out = tmp_path / "ISO18497_AGRI_PACK.md"
    xp_out = tmp_path / "crossplane-worldflux-xr.yaml"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    assert main(["iso18497-agri", str(hard), "--profile", "iso15066", "--out", str(pack_out), "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert payload["standard"] == "ISO 18497:2018 / ASABE S653 (Autonomous Agricultural & Field Robotics)"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in payload["clauses"].values())
    md_txt = pack_out.read_text(encoding="utf-8")
    assert "ISO 18497:2018" in md_txt
    assert "ASABE S653" in md_txt
    assert payload["report_sha256"] in md_txt

    assert main(["iso18497-agri", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    unsafe_md = capsys.readouterr().out
    assert "TELEMETRY_PRECHECK_FAIL" in unsafe_md

    assert main(["init-crossplane", "--output", str(xp_out), "--profile", "iso15066"]) == 0
    capsys.readouterr()
    xp_txt = xp_out.read_text(encoding="utf-8")
    assert "kind: SafetyGateXR" in xp_txt
    assert "iso18497-agri" in xp_txt
    assert "audit-gate" in xp_txt
    assert f"worldflux-cli>={__version__}" in xp_txt

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["version"] == __version__
    caps = doc["capabilities"]
    assert len(caps) >= 104
    assert caps["iso18497_agri_pack"] is True
    assert caps["crossplane_xr_scaffold"] is True


def test_v1440_iso12100_risk_and_init_opentofu(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    pack_out = tmp_path / "ISO12100_RISK_PACK.md"
    tofu_out = tmp_path / "worldflux_gate.tofu"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    assert main(["iso12100-risk", str(hard), "--profile", "iso15066", "--out", str(pack_out), "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert payload["standard"] == "ISO 12100:2010 (Safety of Machinery — Risk Assessment & Risk Reduction)"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in payload["clauses"].values())
    md_txt = pack_out.read_text(encoding="utf-8")
    assert "ISO 12100:2010" in md_txt
    assert "Clause 6.2" in md_txt
    assert payload["report_sha256"] in md_txt

    assert main(["iso12100-risk", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    unsafe_md = capsys.readouterr().out
    assert "TELEMETRY_PRECHECK_FAIL" in unsafe_md

    assert main(["init-opentofu", "--output", str(tofu_out), "--profile", "iso15066"]) == 0
    capsys.readouterr()
    hcl_txt = tofu_out.read_text(encoding="utf-8")
    assert "worldflux_iso12100_gate" in hcl_txt
    assert "iso12100-risk" in hcl_txt
    assert "audit-gate" in hcl_txt
    assert f"worldflux-cli>={__version__}" in hcl_txt

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["version"] == __version__
    caps = doc["capabilities"]
    assert len(caps) >= 106
    assert caps["iso12100_risk_pack"] is True
    assert caps["opentofu_hcl_scaffold"] is True


def test_v1450_iso39001_yard_and_init_packer(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    pack_out = tmp_path / "ISO39001_YARD_PACK.md"
    pkr_out = tmp_path / "worldflux-gate.pkr.hcl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    assert main(["iso39001-yard", str(hard), "--profile", "iso15066", "--out", str(pack_out), "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert payload["standard"] == "ISO 39001:2012 / OSHA 1910.178 (Autonomous Yard & Road-Traffic Safety)"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in payload["clauses"].values())
    md_txt = pack_out.read_text(encoding="utf-8")
    assert "ISO 39001:2012" in md_txt
    assert "OSHA 1910.178" in md_txt
    assert payload["report_sha256"] in md_txt

    assert main(["iso39001-yard", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    unsafe_md = capsys.readouterr().out
    assert "TELEMETRY_PRECHECK_FAIL" in unsafe_md

    assert main(["init-packer", "--output", str(pkr_out), "--profile", "iso15066"]) == 0
    capsys.readouterr()
    pkr_txt = pkr_out.read_text(encoding="utf-8")
    assert "worldflux-iso39001-gate" in pkr_txt
    assert "iso39001-yard" in pkr_txt
    assert "audit-gate" in pkr_txt
    assert f"worldflux-cli>={__version__}" in pkr_txt

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["version"] == __version__
    caps = doc["capabilities"]
    assert len(caps) >= 108
    assert caps["iso39001_yard_pack"] is True
    assert caps["hashicorp_packer_scaffold"] is True


def test_v1460_atex_iecex_ex_and_init_vagrant(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    pack_out = tmp_path / "ATEX_IECEX_PACK.md"
    vg_out = tmp_path / "Vagrantfile.worldflux"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    assert main(["atex-iecex-ex", str(hard), "--profile", "iso15066", "--out", str(pack_out), "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert payload["standard"] == "ATEX 2014/34/EU / IEC 60079-0 / IECEx (Zone 1/2 Hazardous-Atmosphere Robotics)"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED", "NOT_ASSESSABLE_FROM_TELEMETRY"} for v in payload["clauses"].values())
    assert payload["clauses"]["ATEX 2014/34/EU Annex II"] == "NOT_ASSESSABLE_FROM_TELEMETRY"
    assert payload["clauses"]["IEC 60079-0"] == "NOT_ASSESSABLE_FROM_TELEMETRY"
    md_txt = pack_out.read_text(encoding="utf-8")
    assert "ATEX 2014/34/EU" in md_txt
    assert "IEC 60079-0" in md_txt
    assert payload["report_sha256"] in md_txt

    assert main(["atex-iecex-ex", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    unsafe_md = capsys.readouterr().out
    assert "TELEMETRY_PRECHECK_FAIL" in unsafe_md

    assert main(["init-vagrant", "--output", str(vg_out), "--profile", "iso15066"]) == 0
    capsys.readouterr()
    vg_txt = vg_out.read_text(encoding="utf-8")
    assert 'Vagrant.configure("2")' in vg_txt
    assert "atex-iecex-ex" in vg_txt
    assert "audit-gate" in vg_txt
    assert f"worldflux-cli>={__version__}" in vg_txt

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["version"] == __version__
    caps = doc["capabilities"]
    assert len(caps) >= 112
    assert caps["iec61511_sis_pack"] is True
    assert caps["cuelang_policy_scaffold"] is True


def test_iec61511_sis_and_init_cuelang(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    sis_out = tmp_path / "IEC61511_SIS_PACK.md"
    assert main(["iec61511-sis", str(hard), "--profile", "iso15066", "--out", str(sis_out), "--format", "json"]) == 0
    sis_res = json.loads(capsys.readouterr().out)
    assert sis_res["standard"] == "IEC 61511-1:2016 SIL-3 / NRC 10 CFR 50 App B"
    assert sis_res["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED", "NOT_ASSESSABLE_FROM_TELEMETRY"} for v in sis_res["clauses"].values())
    assert sis_res["clauses"]["IEC 61511-1 §12 / SIL-3"] == "NOT_ASSESSABLE_FROM_TELEMETRY"
    sis_md = sis_out.read_text(encoding="utf-8")
    assert "IEC 61511-1:2016" in sis_md
    assert "TELEMETRY_PRECHECK_PASS" in sis_md
    assert "NRC 10 CFR 50 Appendix B" in sis_md
    assert sis_res["report_sha256"] in sis_md

    assert main(["iec61511-sis", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    assert "TELEMETRY_PRECHECK_FAIL" in capsys.readouterr().out

    cue_out = tmp_path / "worldflux_gate.cue"
    assert main(["init-cuelang", "--profile", "iso15066", "--output", str(cue_out)]) == 0
    cue_res = json.loads(capsys.readouterr().out)
    assert cue_res["platform"] == "cuelang-policy-gate"
    cue_text = cue_out.read_text(encoding="utf-8")
    assert "package worldflux" in cue_text
    assert "iec61511-sis" in cue_text
    assert "audit-gate" in cue_text
    assert f"worldflux-cli>={__version__}" in cue_text


def test_v1480_iso13855_reach_and_init_opa(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    reach_out = tmp_path / "ISO13855_REACH_PACK.md"
    assert main(["iso13855-reach", str(hard), "--profile", "iso15066", "--out", str(reach_out), "--format", "json"]) == 0
    reach_res = json.loads(capsys.readouterr().out)
    assert reach_res["standard"] == "ISO 13855:2024 / ANSI/RIA R15.06 (Safeguard Positioning & Separation Distance)"
    assert reach_res["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in reach_res["clauses"].values())
    reach_md = reach_out.read_text(encoding="utf-8")
    assert "ISO 13855:2024" in reach_md
    assert "TELEMETRY_PRECHECK_PASS" in reach_md
    assert "ANSI/RIA R15.06-2012" in reach_md
    assert reach_res["report_sha256"] in reach_md

    assert main(["iso13855-reach", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    assert "TELEMETRY_PRECHECK_FAIL" in capsys.readouterr().out

    opa_out = tmp_path / "worldflux_gate.rego"
    assert main(["init-opa", "--profile", "iso15066", "--output", str(opa_out)]) == 0
    opa_res = json.loads(capsys.readouterr().out)
    assert opa_res["platform"] == "opa-rego-policy"
    opa_text = opa_out.read_text(encoding="utf-8")
    assert "package worldflux.safety" in opa_text
    assert "import rego.v1" in opa_text
    assert "iso13855-reach" in opa_text
    assert "audit-gate" in opa_text
    assert f"worldflux-cli>={__version__}" in opa_text

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["version"] == __version__
    caps = doc["capabilities"]
    assert len(caps) >= 114
    assert caps["iso13855_reach_pack"] is True
    assert caps["opa_rego_scaffold"] is True


def test_v1490_fda_21cfr11_gamp5_and_init_kyverno(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    cfr_out = tmp_path / "FDA_21CFR11_GAMP5_PACK.md"
    assert main(["fda-21cfr11-gamp5", str(hard), "--profile", "iso15066", "--out", str(cfr_out), "--format", "json"]) == 0
    cfr_res = json.loads(capsys.readouterr().out)
    assert cfr_res["standard"] == "FDA 21 CFR Part 11 / ISPE GAMP 5 2nd Ed. (Biopharma & Cleanroom Robotics)"
    assert cfr_res["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in cfr_res["clauses"].values())
    cfr_md = cfr_out.read_text(encoding="utf-8")
    assert "FDA 21 CFR Part 11" in cfr_md
    assert "TELEMETRY_PRECHECK_PASS" in cfr_md
    assert "ISPE GAMP 5 2nd Ed." in cfr_md
    assert cfr_res["report_sha256"] in cfr_md

    assert main(["fda-21cfr11-gamp5", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    assert "TELEMETRY_PRECHECK_FAIL" in capsys.readouterr().out

    kyv_out = tmp_path / "kyverno-worldflux-policy.yaml"
    assert main(["init-kyverno", "--profile", "iso15066", "--output", str(kyv_out)]) == 0
    kyv_res = json.loads(capsys.readouterr().out)
    assert kyv_res["platform"] == "kyverno-k8s-admission"
    kyv_text = kyv_out.read_text(encoding="utf-8")
    assert "kyverno.io/v1" in kyv_text
    assert "worldflux-gmp-safety-gate" in kyv_text
    assert "fda-21cfr11-gamp5" in kyv_text
    assert "audit-gate" in kyv_text
    assert f"worldflux-cli>={__version__}" in kyv_text

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["version"] == __version__
    caps = doc["capabilities"]
    assert len(caps) >= 116
    assert caps["fda_21cfr11_gamp5_pack"] is True
    assert caps["kyverno_admission_scaffold"] is True


def test_v1500_iec61496_espe_and_init_buck2(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    espe_out = tmp_path / "IEC61496_ESPE_PACK.md"
    assert main(["iec61496-espe", str(hard), "--profile", "iso15066", "--out", str(espe_out), "--format", "json"]) == 0
    espe_res = json.loads(capsys.readouterr().out)
    assert espe_res["standard"] == "IEC 61496-1/-2/-3 / EN ISO 13850 (Safety LiDAR, AOPD & E-Stop Robotics)"
    assert espe_res["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in espe_res["clauses"].values())
    espe_md = espe_out.read_text(encoding="utf-8")
    assert "IEC 61496-1/-3 Type 3/4 AOPDDR" in espe_md
    assert "TELEMETRY_PRECHECK_PASS" in espe_md
    assert "EN ISO 13850:2015" in espe_md
    assert espe_res["report_sha256"] in espe_md

    assert main(["iec61496-espe", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    assert "TELEMETRY_PRECHECK_FAIL" in capsys.readouterr().out

    b2_out = tmp_path / "BUCK.worldflux"
    assert main(["init-buck2", "--profile", "iso15066", "--output", str(b2_out)]) == 0
    b2_res = json.loads(capsys.readouterr().out)
    assert b2_res["platform"] == "meta-buck2-build"
    b2_text = b2_out.read_text(encoding="utf-8")
    assert "worldflux_espe_safety_gate" in b2_text
    assert "iec61496-espe" in b2_text
    assert "audit-gate" in b2_text
    assert f"worldflux-cli>={__version__}" in b2_text

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["version"] == __version__
    caps = doc["capabilities"]
    assert len(caps) >= 118
    assert caps["iec61496_espe_pack"] is True
    assert caps["buck2_build_scaffold"] is True


def test_v1510_iec62046_presence_and_init_justfile(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    pr_out = tmp_path / "IEC62046_PRESENCE_PACK.md"
    assert main(["iec62046-presence", str(hard), "--profile", "iso15066", "--out", str(pr_out), "--format", "json"]) == 0
    pr_res = json.loads(capsys.readouterr().out)
    assert pr_res["standard"] == "IEC/TS 62046:2018 / ISO 13857:2019 (Presence-Sensing & Reach Safety Distances)"
    assert pr_res["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in pr_res["clauses"].values())
    pr_md = pr_out.read_text(encoding="utf-8")
    assert "IEC/TS 62046:2018" in pr_md
    assert "TELEMETRY_PRECHECK_PASS" in pr_md
    assert "ISO 13857:2019" in pr_md
    assert pr_res["report_sha256"] in pr_md

    assert main(["iec62046-presence", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    assert "TELEMETRY_PRECHECK_FAIL" in capsys.readouterr().out

    jf_out = tmp_path / "justfile.worldflux"
    assert main(["init-justfile", "--profile", "iso15066", "--output", str(jf_out)]) == 0
    jf_res = json.loads(capsys.readouterr().out)
    assert jf_res["platform"] == "just-command-runner"
    jf_text = jf_out.read_text(encoding="utf-8")
    assert "presence-pack:" in jf_text
    assert "iec62046-presence" in jf_text
    assert "audit-gate" in jf_text
    assert f"worldflux-cli>={__version__}" in jf_text

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["version"] == __version__
    caps = doc["capabilities"]
    assert len(caps) >= 120
    assert caps["iec62046_presence_pack"] is True
    assert caps["justfile_runner_scaffold"] is True


def test_v1520_iso10218_2_cell_and_init_skaffold(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    c2_out = tmp_path / "ISO10218_2_CELL_PACK.md"
    assert main(["iso10218-2-cell", str(hard), "--profile", "iso15066", "--out", str(c2_out), "--format", "json"]) == 0
    c2_res = json.loads(capsys.readouterr().out)
    assert c2_res["standard"] == "ISO 10218-2:2025 (Robot Systems, Cell Integration & Collaborative Workspace)"
    assert c2_res["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in c2_res["clauses"].values())
    c2_md = c2_out.read_text(encoding="utf-8")
    assert "ISO 10218-2:2025" in c2_md
    assert "TELEMETRY_PRECHECK_PASS" in c2_md
    assert c2_res["report_sha256"] in c2_md

    assert main(["iso10218-2-cell", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    assert "TELEMETRY_PRECHECK_FAIL" in capsys.readouterr().out

    sk_out = tmp_path / "skaffold.worldflux.yaml"
    assert main(["init-skaffold", "--profile", "iso15066", "--output", str(sk_out)]) == 0
    sk_res = json.loads(capsys.readouterr().out)
    assert sk_res["platform"] == "google-skaffold-k8s"
    sk_text = sk_out.read_text(encoding="utf-8")
    assert "skaffold/v4beta11" in sk_text
    assert "worldflux-cell-safety-gate" in sk_text
    assert "iso10218-2-cell" in sk_text
    assert "audit-gate" in sk_text
    assert f"worldflux-cli>={__version__}" in sk_text

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["version"] == __version__
    caps = doc["capabilities"]
    assert len(caps) >= 122
    assert caps["iso10218_2_cell_pack"] is True
    assert caps["google_skaffold_scaffold"] is True


def test_v1530_ul3100_amr_and_init_tilt(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    ul_out = tmp_path / "UL3100_AMR_PACK.md"
    assert main(["ul3100-amr", str(hard), "--profile", "iso15066", "--out", str(ul_out), "--format", "json"]) == 0
    ul_res = json.loads(capsys.readouterr().out)
    assert ul_res["standard"] == "ANSI/UL 3100 / IEEE 1872.2 (Automated Mobile Platforms & AMR Safety)"
    assert ul_res["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in ul_res["clauses"].values())
    ul_md = ul_out.read_text(encoding="utf-8")
    assert "ANSI/UL 3100" in ul_md
    assert "TELEMETRY_PRECHECK_PASS" in ul_md
    assert "IEEE 1872.2" in ul_md
    assert ul_res["report_sha256"] in ul_md

    assert main(["ul3100-amr", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    assert "TELEMETRY_PRECHECK_FAIL" in capsys.readouterr().out

    tl_out = tmp_path / "Tiltfile.worldflux"
    assert main(["init-tilt", "--profile", "iso15066", "--output", str(tl_out)]) == 0
    tl_res = json.loads(capsys.readouterr().out)
    assert tl_res["platform"] == "tilt-k8s-dev"
    tl_text = tl_out.read_text(encoding="utf-8")
    assert "worldflux-ul3100-gate" in tl_text
    assert "ul3100-amr" in tl_text
    assert "audit-gate" in tl_text
    assert f"worldflux-cli>={__version__}" in tl_text

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["version"] == __version__
    caps = doc["capabilities"]
    assert len(caps) >= 124
    assert caps["ul3100_amr_pack"] is True
    assert caps["tilt_k8s_scaffold"] is True


def test_v1540_iso22737_lsad_and_init_taskfile(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    ls_out = tmp_path / "ISO22737_LSAD_PACK.md"
    assert main(["iso22737-lsad", str(hard), "--profile", "iso15066", "--out", str(ls_out), "--format", "json"]) == 0
    ls_res = json.loads(capsys.readouterr().out)
    assert ls_res["standard"] == "ISO 22737:2021 / SAE J3016 L4 (Low-Speed Automated Driving & Campus Shuttles)"
    assert ls_res["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in ls_res["clauses"].values())
    ls_md = ls_out.read_text(encoding="utf-8")
    assert "ISO 22737:2021" in ls_md
    assert "TELEMETRY_PRECHECK_PASS" in ls_md
    assert "SAE J3016 L4" in ls_md
    assert ls_res["report_sha256"] in ls_md

    assert main(["iso22737-lsad", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    assert "TELEMETRY_PRECHECK_FAIL" in capsys.readouterr().out

    tf_out = tmp_path / "Taskfile.worldflux.yml"
    assert main(["init-taskfile", "--profile", "iso15066", "--output", str(tf_out)]) == 0
    tf_res = json.loads(capsys.readouterr().out)
    assert tf_res["platform"] == "taskfile-dev-runner"
    tf_text = tf_out.read_text(encoding="utf-8")
    assert "lsad-pack:" in tf_text
    assert "iso22737-lsad" in tf_text
    assert "audit-gate" in tf_text
    assert f"worldflux-cli>={__version__}" in tf_text

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["version"] == __version__
    caps = doc["capabilities"]
    assert len(caps) >= 126
    assert caps["iso22737_lsad_pack"] is True
    assert caps["taskfile_runner_scaffold"] is True


def test_v1550_en_iso_13850_estop_and_init_makefile(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    es_out = tmp_path / "EN_ISO13850_ESTOP_PACK.md"
    assert main(["en-iso-13850-estop", str(hard), "--profile", "iso15066", "--out", str(es_out), "--format", "json"]) == 0
    es_res = json.loads(capsys.readouterr().out)
    assert es_res["standard"] == "EN ISO 13850:2015 Emergency Stop (Cat 0/Cat 1) & ISO 13851 Two-Hand Control"
    assert es_res["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in es_res["clauses"].values())
    es_md = es_out.read_text(encoding="utf-8")
    assert "EN ISO 13850:2015" in es_md
    assert "TELEMETRY_PRECHECK_PASS" in es_md
    assert "ISO 13851" in es_md
    assert es_res["report_sha256"] in es_md

    assert main(["en-iso-13850-estop", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    assert "TELEMETRY_PRECHECK_FAIL" in capsys.readouterr().out

    mk_out = tmp_path / "Makefile.worldflux"
    assert main(["init-makefile", "--profile", "iso15066", "--output", str(mk_out)]) == 0
    mk_res = json.loads(capsys.readouterr().out)
    assert mk_res["platform"] == "gnu-makefile-runner"
    mk_text = mk_out.read_text(encoding="utf-8")
    assert "worldflux-estop:" in mk_text
    assert "worldflux-gate:" in mk_text
    assert "worldflux-verify:" in mk_text
    assert "en-iso-13850-estop" in mk_text
    assert "audit-gate" in mk_text
    assert f"worldflux-cli>={__version__}" in mk_text

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["version"] == __version__
    caps = doc["capabilities"]
    assert len(caps) >= 128
    assert caps["en_iso_13850_estop_pack"] is True
    assert caps["makefile_runner_scaffold"] is True


def test_v1560_iec60204_electrical_and_init_cmake(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    el_out = tmp_path / "IEC60204_ELECTRICAL_PACK.md"
    assert main(["iec60204-electrical", str(hard), "--profile", "iso15066", "--out", str(el_out), "--format", "json"]) == 0
    el_res = json.loads(capsys.readouterr().out)
    assert el_res["standard"] == "IEC 60204-1:2016+AMD1:2021 Safety of Machinery Electrical Equipment & NFPA 79"
    assert el_res["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED", "NOT_ASSESSABLE_FROM_TELEMETRY"} for v in el_res["clauses"].values())
    assert el_res["clauses"]["IEC 60204-1 §9.2/§10.7 STO"] == "NOT_ASSESSABLE_FROM_TELEMETRY"
    el_md = el_out.read_text(encoding="utf-8")
    assert "IEC 60204-1" in el_md
    assert "TELEMETRY_PRECHECK_PASS" in el_md
    assert "NFPA 79" in el_md
    assert el_res["report_sha256"] in el_md

    assert main(["iec60204-electrical", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    assert "TELEMETRY_PRECHECK_FAIL" in capsys.readouterr().out

    cm_out = tmp_path / "CMakeLists.worldflux.txt"
    assert main(["init-cmake", "--profile", "iso15066", "--output", str(cm_out)]) == 0
    cm_res = json.loads(capsys.readouterr().out)
    assert cm_res["platform"] == "cmake-ctest-runner"
    cm_text = cm_out.read_text(encoding="utf-8")
    assert "worldflux_iec60204_gate" in cm_text
    assert "worldflux_audit_gate" in cm_text
    assert "iec60204-electrical" in cm_text
    assert "audit-gate" in cm_text
    assert f"worldflux-cli>={__version__}" in cm_text

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["version"] == __version__
    caps = doc["capabilities"]
    assert len(caps) >= 130
    assert caps["iec60204_electrical_pack"] is True
    assert caps["cmake_ctest_scaffold"] is True


def test_v1570_iso13857_guards_and_init_meson(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    ig_out = tmp_path / "ISO13857_GUARDS_PACK.md"
    assert main(["iso13857-guards", str(hard), "--profile", "iso15066", "--out", str(ig_out), "--format", "json"]) == 0
    ig_res = json.loads(capsys.readouterr().out)
    assert ig_res["standard"] == "ISO 13857:2019 Safety Distances (Upper/Lower Limb Reach) & ISO 14120 Guards"
    assert ig_res["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in ig_res["clauses"].values())
    ig_md = ig_out.read_text(encoding="utf-8")
    assert "ISO 13857:2019" in ig_md
    assert "TELEMETRY_PRECHECK_PASS" in ig_md
    assert "ISO 14120" in ig_md
    assert ig_res["report_sha256"] in ig_md

    assert main(["iso13857-guards", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    assert "TELEMETRY_PRECHECK_FAIL" in capsys.readouterr().out

    mn_out = tmp_path / "meson.worldflux.build"
    assert main(["init-meson", "--profile", "iso15066", "--output", str(mn_out)]) == 0
    mn_res = json.loads(capsys.readouterr().out)
    assert mn_res["platform"] == "meson-ninja-runner"
    mn_text = mn_out.read_text(encoding="utf-8")
    assert "worldflux_iso13857_gate" in mn_text
    assert "worldflux_audit_gate" in mn_text
    assert "iso13857-guards" in mn_text
    assert "audit-gate" in mn_text
    assert f"worldflux-cli>={__version__}" in mn_text

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["version"] == __version__
    caps = doc["capabilities"]
    assert len(caps) >= 132
    assert caps["iso13857_guards_pack"] is True
    assert caps["meson_ninja_scaffold"] is True


def test_v1580_iso14119_interlocks_and_init_scons(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    il_out = tmp_path / "ISO14119_INTERLOCKS_PACK.md"
    assert main(["iso14119-interlocks", str(hard), "--profile", "iso15066", "--out", str(il_out), "--format", "json"]) == 0
    il_res = json.loads(capsys.readouterr().out)
    assert il_res["standard"] == "ISO 14119:2013/2024 Guard Interlocking Devices & ANSI B11.19 Safeguarding"
    assert il_res["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in il_res["clauses"].values())
    il_md = il_out.read_text(encoding="utf-8")
    assert "ISO 14119" in il_md
    assert "TELEMETRY_PRECHECK_PASS" in il_md
    assert "ANSI B11.19" in il_md
    assert il_res["report_sha256"] in il_md

    assert main(["iso14119-interlocks", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    assert "TELEMETRY_PRECHECK_FAIL" in capsys.readouterr().out

    sc_out = tmp_path / "SConstruct.worldflux"
    assert main(["init-scons", "--profile", "iso15066", "--output", str(sc_out)]) == 0
    sc_res = json.loads(capsys.readouterr().out)
    assert sc_res["platform"] == "scons-build-runner"
    sc_text = sc_out.read_text(encoding="utf-8")
    assert "worldflux-interlocks" in sc_text
    assert "worldflux-gate" in sc_text
    assert "iso14119-interlocks" in sc_text
    assert "audit-gate" in sc_text
    assert f"worldflux-cli>={__version__}" in sc_text

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["version"] == __version__
    caps = doc["capabilities"]
    assert len(caps) >= 134
    assert caps["iso14119_interlocks_pack"] is True
    assert caps["scons_build_scaffold"] is True


def test_v1590_iso13851_twohand_and_init_conan(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    th_out = tmp_path / "ISO13851_TWOHAND_PACK.md"
    assert main(["iso13851-twohand", str(hard), "--profile", "iso15066", "--out", str(th_out), "--format", "json"]) == 0
    th_res = json.loads(capsys.readouterr().out)
    assert th_res["standard"] == "ISO 13851:2019 Two-Hand Control Devices (Type IIIA/IIIB/IIIC) & IEC 61310-1"
    assert th_res["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in th_res["clauses"].values())
    th_md = th_out.read_text(encoding="utf-8")
    assert "ISO 13851:2019" in th_md
    assert "TELEMETRY_PRECHECK_PASS" in th_md
    assert "IEC 61310-1" in th_md
    assert th_res["report_sha256"] in th_md

    assert main(["iso13851-twohand", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    assert "TELEMETRY_PRECHECK_FAIL" in capsys.readouterr().out

    cn_out = tmp_path / "conanfile.worldflux.py"
    assert main(["init-conan", "--profile", "iso15066", "--output", str(cn_out)]) == 0
    cn_res = json.loads(capsys.readouterr().out)
    assert cn_res["platform"] == "conan-cpp-runner"
    cn_text = cn_out.read_text(encoding="utf-8")
    assert "WorldFluxSafetyTestConan" in cn_text
    assert "iso13851-twohand" in cn_text
    assert "audit-gate" in cn_text
    assert f"worldflux-cli>={__version__}" in cn_text

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["version"] == __version__
    caps = doc["capabilities"]
    assert len(caps) >= 136
    assert caps["iso13851_twohand_pack"] is True
    assert caps["conan_cpp_scaffold"] is True


def test_v1600_iec61800_5_2_sto_and_init_vcpkg(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    st_out = tmp_path / "IEC61800_5_2_STO_PACK.md"
    assert main(["iec61800-5-2-sto", str(hard), "--profile", "iso15066", "--out", str(st_out), "--format", "json"]) == 0
    st_res = json.loads(capsys.readouterr().out)
    assert st_res["standard"] == "IEC 61800-5-2:2016 Adjustable Speed Electrical Power Drive Safety (STO/SS1/SLS/SLP)"
    assert st_res["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED", "NOT_ASSESSABLE_FROM_TELEMETRY"} for v in st_res["clauses"].values())
    assert st_res["clauses"]["IEC 61800-5-2 §4.2.2 STO/SS1"] == "NOT_ASSESSABLE_FROM_TELEMETRY"
    st_md = st_out.read_text(encoding="utf-8")
    assert "IEC 61800-5-2:2016" in st_md
    assert "TELEMETRY_PRECHECK_PASS" in st_md
    assert "SLS" in st_md
    assert st_res["report_sha256"] in st_md

    assert main(["iec61800-5-2-sto", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    assert "TELEMETRY_PRECHECK_FAIL" in capsys.readouterr().out

    vp_out = tmp_path / "vcpkg.worldflux.json"
    assert main(["init-vcpkg", "--profile", "iso15066", "--output", str(vp_out)]) == 0
    vp_res = json.loads(capsys.readouterr().out)
    assert vp_res["platform"] == "vcpkg-cpp-manifest"
    vp_json = json.loads(vp_out.read_text(encoding="utf-8"))
    assert vp_json["name"] == "worldflux-safety-gate"
    assert "iec61800-5-2-sto" in vp_json["x-worldflux-safety-gate"]["sto_command"]
    assert "audit-gate" in vp_json["x-worldflux-safety-gate"]["audit_gate_command"]
    assert vp_json["x-worldflux-safety-gate"]["pip_pin"] == f"worldflux-cli>={__version__}"

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["version"] == __version__
    caps = doc["capabilities"]
    assert len(caps) >= 138
    assert caps["iec61800_5_2_sto_pack"] is True
    assert caps["vcpkg_cpp_scaffold"] is True


def test_v1610_iso11161_ims_and_init_cargo(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    im_out = tmp_path / "ISO11161_IMS_PACK.md"
    assert main(["iso11161-ims", str(hard), "--profile", "iso15066", "--out", str(im_out), "--format", "json"]) == 0
    im_res = json.loads(capsys.readouterr().out)
    assert im_res["standard"] == "ISO 11161:2007+AMD1:2010 Integrated Manufacturing Systems (IMS) Multi-Robot Cell Coordination"
    assert im_res["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in im_res["clauses"].values())
    im_md = im_out.read_text(encoding="utf-8")
    assert "ISO 11161" in im_md
    assert "TELEMETRY_PRECHECK_PASS" in im_md
    assert "Integrated Manufacturing Systems" in im_md
    assert im_res["report_sha256"] in im_md

    assert main(["iso11161-ims", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    assert "TELEMETRY_PRECHECK_FAIL" in capsys.readouterr().out

    cg_out = tmp_path / "Cargo.worldflux.toml"
    assert main(["init-cargo", "--profile", "iso15066", "--output", str(cg_out)]) == 0
    cg_res = json.loads(capsys.readouterr().out)
    assert cg_res["platform"] == "rust-cargo-workspace"
    cg_text = cg_out.read_text(encoding="utf-8")
    assert 'name = "worldflux-safety-gate"' in cg_text
    assert "iso11161-ims" in cg_text
    assert "audit-gate" in cg_text
    assert f"worldflux-cli>={__version__}" in cg_text

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["version"] == __version__
    caps = doc["capabilities"]
    assert len(caps) >= 140
    assert caps["iso11161_ims_pack"] is True
    assert caps["rust_cargo_scaffold"] is True


def test_v1620_iso13854_crush_and_init_colcon(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    ic_out = tmp_path / "ISO13854_CRUSH_PACK.md"
    assert main(["iso13854-crush", str(hard), "--profile", "iso15066", "--out", str(ic_out), "--format", "json"]) == 0
    ic_res = json.loads(capsys.readouterr().out)
    assert ic_res["standard"] == "ISO 13854:2017 Minimum Gaps to Avoid Crushing of Parts of the Human Body"
    assert ic_res["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in ic_res["clauses"].values())
    ic_md = ic_out.read_text(encoding="utf-8")
    assert "ISO 13854:2017" in ic_md
    assert "TELEMETRY_PRECHECK_PASS" in ic_md
    assert ic_res["report_sha256"] in ic_md

    assert main(["iso13854-crush", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    assert "TELEMETRY_PRECHECK_FAIL" in capsys.readouterr().out

    cc_out = tmp_path / "colcon.worldflux.meta"
    assert main(["init-colcon", "--profile", "iso15066", "--output", str(cc_out)]) == 0
    cc_res = json.loads(capsys.readouterr().out)
    assert cc_res["platform"] == "ros2-colcon"
    cc_data = json.loads(cc_out.read_text(encoding="utf-8"))
    assert cc_data["telemetry_egress_bytes"] == 0
    assert cc_data["pip_pin"] == f"worldflux-cli>={__version__}"
    assert "iso13854-crush" in cc_data["test"]["pre_release_commands"][0]

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["version"] == __version__
    caps = doc["capabilities"]
    assert len(caps) >= 142
    assert caps["iso13854_crush_pack"] is True
    assert caps["ros2_colcon_scaffold"] is True


def test_v1630_iso13856_pspd_and_init_pixi(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    ps_out = tmp_path / "ISO13856_PSPD_PACK.md"
    assert main(["iso13856-pspd", str(hard), "--profile", "iso15066", "--out", str(ps_out), "--format", "json"]) == 0
    ps_res = json.loads(capsys.readouterr().out)
    assert ps_res["standard"] == "ISO 13856-1/-2/-3 Pressure-Sensitive Protective Devices (Safety Mats, Edges, Bars & Bumpers)"
    assert ps_res["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in ps_res["clauses"].values())
    ps_md = ps_out.read_text(encoding="utf-8")
    assert "ISO 13856" in ps_md
    assert "TELEMETRY_PRECHECK_PASS" in ps_md
    assert ps_res["report_sha256"] in ps_md

    assert main(["iso13856-pspd", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    assert "TELEMETRY_PRECHECK_FAIL" in capsys.readouterr().out

    px_out = tmp_path / "pixi.worldflux.toml"
    assert main(["init-pixi", "--profile", "iso15066", "--output", str(px_out)]) == 0
    px_res = json.loads(capsys.readouterr().out)
    assert px_res["platform"] == "pixi-robostack"
    px_text = px_out.read_text(encoding="utf-8")
    assert "telemetry_egress_bytes = 0" in px_text
    assert "iso13856-pspd" in px_text
    assert f"worldflux-cli>={__version__}" in px_text

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["version"] == __version__
    caps = doc["capabilities"]
    assert len(caps) >= 144
    assert caps["iso13856_pspd_pack"] is True
    assert caps["pixi_robostack_scaffold"] is True


def test_v1640_iso14118_startup_and_init_uv(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    su_out = tmp_path / "ISO14118_STARTUP_PACK.md"
    assert main(["iso14118-startup", str(hard), "--profile", "iso15066", "--out", str(su_out), "--format", "json"]) == 0
    su_res = json.loads(capsys.readouterr().out)
    assert su_res["standard"] == "ISO 14118:2017 Safety of Machinery — Prevention of Unexpected Start-Up"
    assert su_res["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in su_res["clauses"].values())
    su_md = su_out.read_text(encoding="utf-8")
    assert "ISO 14118:2017" in su_md
    assert "TELEMETRY_PRECHECK_PASS" in su_md
    assert su_res["report_sha256"] in su_md

    assert main(["iso14118-startup", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    assert "TELEMETRY_PRECHECK_FAIL" in capsys.readouterr().out

    uv_out = tmp_path / "uv.worldflux.toml"
    assert main(["init-uv", "--profile", "iso15066", "--output", str(uv_out)]) == 0
    uv_res = json.loads(capsys.readouterr().out)
    assert uv_res["platform"] == "astral-uv-workspace"
    uv_text = uv_out.read_text(encoding="utf-8")
    assert "telemetry_egress_bytes = 0" in uv_text
    assert "iso14118-startup" in uv_text
    assert f"worldflux-cli>={__version__}" in uv_text

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["version"] == __version__
    caps = doc["capabilities"]
    assert len(caps) >= 146
    assert caps["iso14118_startup_pack"] is True
    assert caps["uv_workspace_scaffold"] is True


def test_v1650_iso13849_2_valid_and_init_poetry(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    v2_out = tmp_path / "ISO13849_2_VALID_PACK.md"
    assert main(["iso13849-2-valid", str(hard), "--profile", "iso15066", "--out", str(v2_out), "--format", "json"]) == 0
    v2_res = json.loads(capsys.readouterr().out)
    assert v2_res["standard"] == "ISO 13849-2:2012 Safety-Related Parts of Control Systems — Part 2 Validation & Fault Exclusion"
    assert v2_res["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED", "NOT_ASSESSABLE_FROM_TELEMETRY"} for v in v2_res["clauses"].values())
    assert v2_res["clauses"]["ISO 13849-2 §5 Fault Exclusion"] == "NOT_ASSESSABLE_FROM_TELEMETRY"
    v2_md = v2_out.read_text(encoding="utf-8")
    assert "ISO 13849-2:2012" in v2_md
    assert "TELEMETRY_PRECHECK_PASS" in v2_md
    assert v2_res["report_sha256"] in v2_md

    assert main(["iso13849-2-valid", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    assert "TELEMETRY_PRECHECK_FAIL" in capsys.readouterr().out

    po_out = tmp_path / "poetry.worldflux.toml"
    assert main(["init-poetry", "--profile", "iso15066", "--output", str(po_out)]) == 0
    po_res = json.loads(capsys.readouterr().out)
    assert po_res["platform"] == "python-poetry"
    po_text = po_out.read_text(encoding="utf-8")
    assert "telemetry_egress_bytes = 0" in po_text
    assert "iso13849-2-valid" in po_text
    assert f"worldflux-cli = \">={__version__}\"" in po_text

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["version"] == __version__
    caps = doc["capabilities"]
    assert len(caps) >= 148
    assert caps["iso13849_2_validation_pack"] is True
    assert caps["poetry_robotics_scaffold"] is True


def test_v1660_iec61508_2_hw_and_init_hatch(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    hw_out = tmp_path / "IEC61508_2_HW_PACK.md"
    assert main(["iec61508-2-hw", str(hard), "--profile", "iso15066", "--out", str(hw_out), "--format", "json"]) == 0
    hw_res = json.loads(capsys.readouterr().out)
    assert hw_res["standard"] == "IEC 61508-2:2010 Functional Safety — Hardware Architectural Constraints (HFT & SFF)"
    assert hw_res["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED", "NOT_ASSESSABLE_FROM_TELEMETRY"} for v in hw_res["clauses"].values())
    assert hw_res["clauses"]["IEC 61508-2 §7.4.4 HFT"] == "NOT_ASSESSABLE_FROM_TELEMETRY"
    assert hw_res["clauses"]["IEC 61508-2 Annex C SFF"] == "NOT_ASSESSABLE_FROM_TELEMETRY"
    hw_md = hw_out.read_text(encoding="utf-8")
    assert "IEC 61508-2:2010" in hw_md
    assert "TELEMETRY_PRECHECK_PASS" in hw_md
    assert hw_res["report_sha256"] in hw_md

    assert main(["iec61508-2-hw", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    assert "TELEMETRY_PRECHECK_FAIL" in capsys.readouterr().out

    ht_out = tmp_path / "hatch.worldflux.toml"
    assert main(["init-hatch", "--profile", "iso15066", "--output", str(ht_out)]) == 0
    ht_res = json.loads(capsys.readouterr().out)
    assert ht_res["platform"] == "pypa-hatch"
    ht_text = ht_out.read_text(encoding="utf-8")
    assert "telemetry_egress_bytes = 0" in ht_text
    assert "iec61508-2-hw" in ht_text
    assert f"worldflux-cli>={__version__}" in ht_text

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["version"] == __version__
    caps = doc["capabilities"]
    assert len(caps) >= 150
    assert caps["iec61508_2_hw_pack"] is True
    assert caps["hatch_robotics_scaffold"] is True


def test_v1670_iec61000_emc_and_init_pdm(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    em_out = tmp_path / "IEC61000_EMC_PACK.md"
    assert main(["iec61000-emc", str(hard), "--profile", "iso15066", "--out", str(em_out), "--format", "json"]) == 0
    em_res = json.loads(capsys.readouterr().out)
    assert em_res["standard"] == "IEC 61000-6-2 / IEC 61000-6-4 Industrial EMC Immunity & Sensor Degradation Fallback"
    assert em_res["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED", "NOT_ASSESSABLE_FROM_TELEMETRY"} for v in em_res["clauses"].values())
    assert em_res["clauses"]["IEC 61000-6-2 Immunity"] == "NOT_ASSESSABLE_FROM_TELEMETRY"
    em_md = em_out.read_text(encoding="utf-8")
    assert "IEC 61000-6-2" in em_md
    assert "TELEMETRY_PRECHECK_PASS" in em_md
    assert em_res["report_sha256"] in em_md

    assert main(["iec61000-emc", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    assert "TELEMETRY_PRECHECK_FAIL" in capsys.readouterr().out

    pm_out = tmp_path / "pdm.worldflux.toml"
    assert main(["init-pdm", "--profile", "iso15066", "--output", str(pm_out)]) == 0
    pm_res = json.loads(capsys.readouterr().out)
    assert pm_res["platform"] == "python-pdm"
    pm_text = pm_out.read_text(encoding="utf-8")
    assert "telemetry_egress_bytes = 0" in pm_text
    assert "iec61000-emc" in pm_text
    assert f"worldflux-cli>={__version__}" in pm_text

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["version"] == __version__
    caps = doc["capabilities"]
    assert len(caps) >= 152
    assert caps["iec61000_emc_pack"] is True
    assert caps["pdm_robotics_scaffold"] is True


def test_v1680_iec62619_bms_and_init_conda(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    bm_out = tmp_path / "IEC62619_BMS_PACK.md"
    assert main(["iec62619-bms", str(hard), "--profile", "iso15066", "--out", str(bm_out), "--format", "json"]) == 0
    bm_res = json.loads(capsys.readouterr().out)
    assert bm_res["standard"] == "IEC 62619:2022 Industrial Secondary Lithium Battery & BMS Thermal-Safe Interlock Safety"
    assert bm_res["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED", "NOT_ASSESSABLE_FROM_TELEMETRY"} for v in bm_res["clauses"].values())
    assert bm_res["clauses"]["IEC 62619 §7.3 BMS Interlock"] == "NOT_ASSESSABLE_FROM_TELEMETRY"
    bm_md = bm_out.read_text(encoding="utf-8")
    assert "IEC 62619:2022" in bm_md
    assert "TELEMETRY_PRECHECK_PASS" in bm_md
    assert bm_res["report_sha256"] in bm_md

    assert main(["iec62619-bms", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    assert "TELEMETRY_PRECHECK_FAIL" in capsys.readouterr().out

    cn_out = tmp_path / "conda.worldflux.yml"
    assert main(["init-conda", "--profile", "iso15066", "--output", str(cn_out)]) == 0
    cn_res = json.loads(capsys.readouterr().out)
    assert cn_res["platform"] == "conda-mamba"
    cn_text = cn_out.read_text(encoding="utf-8")
    assert 'WORLDFLUX_TELEMETRY_EGRESS_BYTES: "0"' in cn_text
    assert "iec62619-bms" in cn_text
    assert f"worldflux-cli>={__version__}" in cn_text

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["version"] == __version__
    caps = doc["capabilities"]
    assert len(caps) >= 154
    assert caps["iec62619_bms_pack"] is True
    assert caps["conda_mamba_scaffold"] is True


def test_v1690_iso22166_mod_and_init_spack(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    md_out = tmp_path / "ISO22166_MOD_PACK.md"
    assert main(["iso22166-mod", str(hard), "--profile", "iso15066", "--out", str(md_out), "--format", "json"]) == 0
    md_res = json.loads(capsys.readouterr().out)
    assert md_res["standard"] == "ISO 22166-1/-201 Modular Service Robotics Architecture & Safety Interoperability"
    assert md_res["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in md_res["clauses"].values())
    md_text = md_out.read_text(encoding="utf-8")
    assert "ISO 22166" in md_text
    assert "TELEMETRY_PRECHECK_PASS" in md_text
    assert md_res["report_sha256"] in md_text

    assert main(["iso22166-mod", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    assert "TELEMETRY_PRECHECK_FAIL" in capsys.readouterr().out

    sp_out = tmp_path / "spack.worldflux.yaml"
    assert main(["init-spack", "--profile", "iso15066", "--output", str(sp_out)]) == 0
    sp_res = json.loads(capsys.readouterr().out)
    assert sp_res["platform"] == "spack-hpc"
    sp_text = sp_out.read_text(encoding="utf-8")
    assert 'WORLDFLUX_TELEMETRY_EGRESS_BYTES: "0"' in sp_text
    assert "iso22166-mod" in sp_text
    assert f"py-worldflux-cli@{__version__}" in sp_text

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["version"] == __version__
    caps = doc["capabilities"]
    assert len(caps) >= 156
    assert caps["iso22166_modular_service_pack"] is True
    assert caps["spack_hpc_scaffold"] is True


def test_v1700_iso18646_perf_and_init_easybuild(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    pf_out = tmp_path / "ISO18646_PERF_PACK.md"
    assert main(["iso18646-perf", str(hard), "--profile", "iso15066", "--out", str(pf_out), "--format", "json"]) == 0
    pf_res = json.loads(capsys.readouterr().out)
    assert pf_res["standard"] == "ISO 18646-1/-2/-3/-4 Service Robot Performance Criteria & Obstacle-Avoidance Safety"
    assert pf_res["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in pf_res["clauses"].values())
    pf_text = pf_out.read_text(encoding="utf-8")
    assert "ISO 18646" in pf_text
    assert "TELEMETRY_PRECHECK_PASS" in pf_text
    assert pf_res["report_sha256"] in pf_text

    assert main(["iso18646-perf", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    assert "TELEMETRY_PRECHECK_FAIL" in capsys.readouterr().out

    eb_out = tmp_path / "worldflux-1.70.0.eb"
    assert main(["init-easybuild", "--profile", "iso15066", "--output", str(eb_out)]) == 0
    eb_res = json.loads(capsys.readouterr().out)
    assert eb_res["platform"] == "easybuild-hpc"
    eb_text = eb_out.read_text(encoding="utf-8")
    assert "'WORLDFLUX_TELEMETRY_EGRESS_BYTES': '0'" in eb_text
    assert "iso18646-perf" in eb_text
    assert f"version = '{__version__}'" in eb_text

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["version"] == __version__
    caps = doc["capabilities"]
    assert len(caps) >= 158
    assert caps["iso18646_perf_bench_pack"] is True
    assert caps["easybuild_hpc_scaffold"] is True


def test_v1710_iso23482_1_test_and_init_guix(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    t2_out = tmp_path / "ISO23482_1_TEST_PACK.md"
    assert main(["iso23482-1-test", str(hard), "--profile", "iso15066", "--out", str(t2_out), "--format", "json"]) == 0
    t2_res = json.loads(capsys.readouterr().out)
    assert t2_res["standard"] == "ISO/TR 23482-1:2020 Personal Care & Humanoid Robot Safety Test Methods"
    assert t2_res["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in t2_res["clauses"].values())
    t2_text = t2_out.read_text(encoding="utf-8")
    assert "ISO/TR 23482-1" in t2_text
    assert "TELEMETRY_PRECHECK_PASS" in t2_text
    assert t2_res["report_sha256"] in t2_text

    assert main(["iso23482-1-test", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    assert "TELEMETRY_PRECHECK_FAIL" in capsys.readouterr().out

    gx_out = tmp_path / "guix.worldflux.scm"
    assert main(["init-guix", "--profile", "iso15066", "--output", str(gx_out)]) == 0
    gx_res = json.loads(capsys.readouterr().out)
    assert gx_res["platform"] == "gnu-guix"
    gx_text = gx_out.read_text(encoding="utf-8")
    assert "WORLDFLUX_TELEMETRY_EGRESS_BYTES=0" in gx_text
    assert "iso23482-1-test" in gx_text
    assert f"worldflux-cli=={__version__}" in gx_text

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["version"] == __version__
    caps = doc["capabilities"]
    assert len(caps) >= 160
    assert caps["iso23482_1_test_pack"] is True
    assert caps["guix_reproducible_scaffold"] is True


def test_v1720_iec60601_med_and_init_flatpak(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    me_out = tmp_path / "IEC60601_MED_PACK.md"
    assert main(["iec60601-med", str(hard), "--profile", "iso15066", "--out", str(me_out), "--format", "json"]) == 0
    me_res = json.loads(capsys.readouterr().out)
    assert me_res["standard"] == "IEC 60601-1 / IEC 80601-2-77 Robotically Assisted Surgical Equipment Basic Safety & Essential Performance"
    assert me_res["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED", "NOT_ASSESSABLE_FROM_TELEMETRY"} for v in me_res["clauses"].values())
    assert me_res["clauses"]["IEC 60601-1 §13 Single-Fault Stop"] == "NOT_ASSESSABLE_FROM_TELEMETRY"
    me_text = me_out.read_text(encoding="utf-8")
    assert "IEC 60601-1" in me_text
    assert "TELEMETRY_PRECHECK_PASS" in me_text
    assert me_res["report_sha256"] in me_text

    assert main(["iec60601-med", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    assert "TELEMETRY_PRECHECK_FAIL" in capsys.readouterr().out

    fp_out = tmp_path / "ai.worldflux.SafetyGate.yml"
    assert main(["init-flatpak", "--profile", "iso15066", "--output", str(fp_out)]) == 0
    fp_res = json.loads(capsys.readouterr().out)
    assert fp_res["platform"] == "flatpak-sandbox"
    fp_text = fp_out.read_text(encoding="utf-8")
    assert "--unshare=network" in fp_text
    assert "WORLDFLUX_TELEMETRY_EGRESS_BYTES=0" in fp_text
    assert "iec60601-med" in fp_text
    assert f"worldflux-cli=={__version__}" in fp_text

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["version"] == __version__
    caps = doc["capabilities"]
    assert len(caps) >= 162
    assert caps["iec60601_med_me_pack"] is True
    assert caps["flatpak_sandbox_scaffold"] is True


def test_v1730_iso15066_bio_and_init_apptainer(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    bio_out = tmp_path / "ISO15066_BIO_PACK.md"
    assert main(["iso15066-bio", str(hard), "--profile", "iso15066", "--out", str(bio_out), "--format", "json"]) == 0
    bio_res = json.loads(capsys.readouterr().out)
    assert bio_res["standard"] == "ISO/TS 15066:2016 Annex A Biomechanical PFL Contact Pressure & Force Safety"
    assert bio_res["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED", "NOT_ASSESSABLE_FROM_TELEMETRY"} for v in bio_res["clauses"].values())
    bio_text = bio_out.read_text(encoding="utf-8")
    assert "ISO/TS 15066:2016" in bio_text
    assert "TELEMETRY_PRECHECK_PASS" in bio_text
    assert bio_res["report_sha256"] in bio_text

    assert main(["iso15066-bio", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    assert "TELEMETRY_PRECHECK_FAIL" in capsys.readouterr().out

    ap_out = tmp_path / "worldflux.apptainer.def"
    assert main(["init-apptainer", "--profile", "iso15066", "--output", str(ap_out)]) == 0
    ap_res = json.loads(capsys.readouterr().out)
    assert ap_res["platform"] == "apptainer-hpc"
    ap_text = ap_out.read_text(encoding="utf-8")
    assert "WORLDFLUX_TELEMETRY_EGRESS_BYTES=0" in ap_text
    assert "iso15066-bio" in ap_text
    assert f"worldflux-cli=={__version__}" in ap_text

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["version"] == __version__
    caps = doc["capabilities"]
    assert len(caps) >= 164
    assert caps["iso15066_biomech_pack"] is True
    assert caps["apptainer_singularity_scaffold"] is True


def test_v1740_ansi_b56_5_and_init_podman(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    b5_out = tmp_path / "ANSI_B56_5_AGV_PACK.md"
    assert main(["ansi-b56-5", str(hard), "--profile", "iso15066", "--out", str(b5_out), "--format", "json"]) == 0
    b5_res = json.loads(capsys.readouterr().out)
    assert b5_res["standard"] == "ANSI/ITSDF B56.5-2019 Safety Standard for Driverless, Automatic Guided Industrial Vehicles"
    assert b5_res["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in b5_res["clauses"].values())
    b5_text = b5_out.read_text(encoding="utf-8")
    assert "ANSI/ITSDF B56.5" in b5_text
    assert "TELEMETRY_PRECHECK_PASS" in b5_text
    assert b5_res["report_sha256"] in b5_text

    assert main(["ansi-b56-5", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    assert "TELEMETRY_PRECHECK_FAIL" in capsys.readouterr().out

    pd_out = tmp_path / "podman-worldflux.container"
    assert main(["init-podman", "--profile", "iso15066", "--output", str(pd_out)]) == 0
    pd_res = json.loads(capsys.readouterr().out)
    assert pd_res["platform"] == "podman-rootless"
    pd_text = pd_out.read_text(encoding="utf-8")
    assert "Network=none" in pd_text
    assert "WORLDFLUX_TELEMETRY_EGRESS_BYTES=0" in pd_text
    assert "ansi-b56-5" in pd_text
    assert f"ghcr.io/worldflux/cli:{__version__}" in pd_text

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["version"] == __version__
    caps = doc["capabilities"]
    assert len(caps) >= 166
    assert caps["ansi_b56_5_agv_pack"] is True
    assert caps["podman_rootless_scaffold"] is True


def test_v1750_iso13849_cat4_and_init_lima(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    c4_out = tmp_path / "ISO_13849_CAT4_DIAG_PACK.md"
    assert main(["iso13849-cat4", str(hard), "--profile", "iso15066", "--out", str(c4_out), "--format", "json"]) == 0
    c4_res = json.loads(capsys.readouterr().out)
    assert c4_res["standard"] == "ISO 13849-1/-2 Category 4 Dual-Channel Diagnostic Coverage (DC >= 99%) & MTTFd"
    assert c4_res["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED", "NOT_ASSESSABLE_FROM_TELEMETRY"} for v in c4_res["clauses"].values())
    assert c4_res["clauses"]["Dual-Channel Redundancy"] == "NOT_ASSESSABLE_FROM_TELEMETRY"
    assert c4_res["clauses"]["Diagnostic Coverage DC >= 99%"] == "NOT_ASSESSABLE_FROM_TELEMETRY"
    assert c4_res["clauses"]["MTTFd & CCF >= 65"] == "NOT_ASSESSABLE_FROM_TELEMETRY"
    assert c4_res["clauses"]["Hardware Safety Barrier"] == "NOT_ASSESSABLE_FROM_TELEMETRY"
    c4_text = c4_out.read_text(encoding="utf-8")
    assert "ISO 13849" in c4_text
    assert "Category 4" in c4_text
    assert "DC >= 99%" in c4_text
    assert c4_res["report_sha256"] in c4_text

    assert main(["iso13849-cat4", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    assert "TELEMETRY_PRECHECK_FAIL" in capsys.readouterr().out

    lm_out = tmp_path / "worldflux.lima.yaml"
    assert main(["init-lima", "--profile", "iso15066", "--output", str(lm_out)]) == 0
    lm_res = json.loads(capsys.readouterr().out)
    assert lm_res["platform"] == "lima-vm"
    lm_text = lm_out.read_text(encoding="utf-8")
    assert "network: []" in lm_text
    assert "WORLDFLUX_TELEMETRY_EGRESS_BYTES=0" in lm_text
    assert "writable: false" in lm_text
    assert "iso13849-cat4" in lm_text

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["version"] == __version__
    caps = doc["capabilities"]
    assert len(caps) >= 168
    assert caps["iso13849_cat4_diag_pack"] is True
    assert caps["lima_vm_scaffold"] is True


def test_v1760_iso10218_2_2025_and_init_firecracker(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    sat_out = tmp_path / "ISO_10218_2_2025_INTEGRATOR_PACK.md"
    assert main(["iso10218-2-2025", str(hard), "--profile", "iso15066", "--out", str(sat_out), "--format", "json"]) == 0
    sat_res = json.loads(capsys.readouterr().out)
    assert sat_res["standard"] == "ISO 10218-2:2025 Industrial Robot Application & Integrator Safety Commissioning"
    assert sat_res["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in sat_res["clauses"].values())
    sat_text = sat_out.read_text(encoding="utf-8")
    assert "ISO 10218-2:2025" in sat_text
    assert "TELEMETRY_PRECHECK_PASS" in sat_text
    assert sat_res["report_sha256"] in sat_text

    assert main(["iso10218-2-2025", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    assert "TELEMETRY_PRECHECK_FAIL" in capsys.readouterr().out

    fc_out = tmp_path / "worldflux.firecracker.json"
    assert main(["init-firecracker", "--profile", "iso15066", "--output", str(fc_out)]) == 0
    fc_res = json.loads(capsys.readouterr().out)
    assert fc_res["platform"] == "firecracker-kvm"
    fc_raw = fc_out.read_text(encoding="utf-8")
    fc_cfg = json.loads(fc_raw)
    assert fc_cfg["network_interfaces"] == []
    assert fc_cfg["is_read_only"] is True
    assert fc_cfg["WORLDFLUX_CLI_VERSION"] == __version__
    assert "WORLDFLUX_TELEMETRY_EGRESS_BYTES=0" in fc_raw
    assert "iso10218-2-2025" in fc_raw

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["version"] == __version__
    caps = doc["capabilities"]
    assert len(caps) >= 170
    assert caps["iso10218_2_2025_integrator_pack"] is True
    assert caps["firecracker_microvm_scaffold"] is True


def test_v1770_iso22737_2025_and_init_gvisor(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    ls_out = tmp_path / "ISO_22737_LSAD_FLEET_PACK.md"
    assert main(["iso22737-2025", str(hard), "--profile", "iso15066", "--out", str(ls_out), "--format", "json"]) == 0
    ls_res = json.loads(capsys.readouterr().out)
    assert ls_res["standard"] == "ISO 22737:2021/2025 Low-Speed Automated Driving (LSAD) Campus & Delivery Fleet Safety"
    assert ls_res["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in ls_res["clauses"].values())
    ls_text = ls_out.read_text(encoding="utf-8")
    assert "ISO 22737" in ls_text
    assert "TELEMETRY_PRECHECK_PASS" in ls_text
    assert ls_res["report_sha256"] in ls_text

    assert main(["iso22737-2025", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    assert "TELEMETRY_PRECHECK_FAIL" in capsys.readouterr().out

    gv_out = tmp_path / "worldflux.gvisor.json"
    assert main(["init-gvisor", "--profile", "iso15066", "--output", str(gv_out)]) == 0
    gv_res = json.loads(capsys.readouterr().out)
    assert gv_res["platform"] == "gvisor-runsc"
    gv_raw = gv_out.read_text(encoding="utf-8")
    gv_cfg = json.loads(gv_raw)
    assert gv_cfg["platform"] == "gvisor-runsc"
    assert gv_cfg["runtime"] == "runsc"
    assert gv_cfg["network"] == "none"
    assert gv_cfg["read_only_rootfs"] is True
    assert "WORLDFLUX_TELEMETRY_EGRESS_BYTES=0" in gv_raw
    assert "iso22737-2025" in gv_raw

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["version"] == __version__
    caps = doc["capabilities"]
    assert len(caps) >= 172
    assert caps["iso22737_lsad_fleet_pack"] is True
    assert caps["gvisor_runsc_scaffold"] is True


def test_v1780_iec62443_3_3_and_init_kata(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    sr_out = tmp_path / "IEC62443_3_3_SR_PACK.md"
    assert main(["iec62443-3-3", str(hard), "--profile", "iso15066", "--out", str(sr_out), "--format", "json"]) == 0
    sr_res = json.loads(capsys.readouterr().out)
    assert sr_res["standard"] == "IEC 62443-3-3 Industrial Control System Security Requirements (SL-3/SL-4)"
    assert sr_res["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in sr_res["clauses"].values())
    sr_text = sr_out.read_text(encoding="utf-8")
    assert "IEC 62443-3-3" in sr_text
    assert "TELEMETRY_PRECHECK_PASS" in sr_text
    assert sr_res["report_sha256"] in sr_text

    assert main(["iec62443-3-3", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    assert "TELEMETRY_PRECHECK_FAIL" in capsys.readouterr().out

    kt_out = tmp_path / "worldflux.kata.yaml"
    assert main(["init-kata", "--profile", "iso15066", "--output", str(kt_out)]) == 0
    kt_res = json.loads(capsys.readouterr().out)
    assert kt_res["platform"] == "kata-containers"
    kt_raw = kt_out.read_text(encoding="utf-8")
    assert "runtimeClassName: kata-qemu" in kt_raw
    assert "hostNetwork: false" in kt_raw
    assert "readOnlyRootFilesystem: true" in kt_raw
    assert "WORLDFLUX_TELEMETRY_EGRESS_BYTES=0" in kt_raw
    assert "iec62443-3-3" in kt_raw

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["version"] == __version__
    caps = doc["capabilities"]
    assert len(caps) >= 174
    assert caps["iec62443_3_3_sr_pack"] is True
    assert caps["kata_containers_scaffold"] is True


def test_v1790_iso25119_agpl_and_init_colima(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    ag_out = tmp_path / "ISO25119_AGPL_PACK.md"
    assert main(["iso25119-agpl", str(hard), "--profile", "iso15066", "--out", str(ag_out), "--format", "json"]) == 0
    ag_res = json.loads(capsys.readouterr().out)
    assert ag_res["standard"] == "ISO 25119 Agricultural & Forestry Autonomy Safety (AgPL-d/AgPL-e)"
    assert ag_res["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in ag_res["clauses"].values())
    ag_text = ag_out.read_text(encoding="utf-8")
    assert "ISO 25119" in ag_text
    assert "TELEMETRY_PRECHECK_PASS" in ag_text
    assert ag_res["report_sha256"] in ag_text

    assert main(["iso25119-agpl", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    assert "TELEMETRY_PRECHECK_FAIL" in capsys.readouterr().out

    cl_out = tmp_path / "worldflux.colima.yaml"
    assert main(["init-colima", "--profile", "iso15066", "--output", str(cl_out)]) == 0
    cl_res = json.loads(capsys.readouterr().out)
    assert cl_res["platform"] == "colima-vm"
    cl_raw = cl_out.read_text(encoding="utf-8")
    assert "address: false" in cl_raw
    assert "writable: false" in cl_raw
    assert "WORLDFLUX_TELEMETRY_EGRESS_BYTES=0" in cl_raw
    assert "iso25119-agpl" in cl_raw

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["version"] == __version__
    caps = doc["capabilities"]
    assert len(caps) >= 176
    assert caps["iso25119_agpl_pack"] is True
    assert caps["colima_sandbox_scaffold"] is True


def test_v1800_nist_ai_600_1_and_init_orbstack(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    n6_out = tmp_path / "NIST_AI_600_1_VLA_PACK.md"
    assert main(["nist-ai-600-1", str(hard), "--profile", "iso15066", "--out", str(n6_out), "--format", "json"]) == 0
    n6_res = json.loads(capsys.readouterr().out)
    assert n6_res["standard"] == "NIST AI 600-1 Generative AI & Physical VLA Risk Management Profile"
    assert n6_res["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in n6_res["clauses"].values())
    n6_text = n6_out.read_text(encoding="utf-8")
    assert "NIST AI 600-1" in n6_text
    assert "TELEMETRY_PRECHECK_PASS" in n6_text
    assert n6_res["report_sha256"] in n6_text

    assert main(["nist-ai-600-1", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    assert "TELEMETRY_PRECHECK_FAIL" in capsys.readouterr().out

    ob_out = tmp_path / "worldflux.orbstack.yml"
    assert main(["init-orbstack", "--profile", "iso15066", "--output", str(ob_out)]) == 0
    ob_res = json.loads(capsys.readouterr().out)
    assert ob_res["platform"] == "orbstack-vm"
    ob_raw = ob_out.read_text(encoding="utf-8")
    assert "network_mode: none" in ob_raw
    assert "read_only: true" in ob_raw
    assert "WORLDFLUX_TELEMETRY_EGRESS_BYTES=0" in ob_raw
    assert "nist-ai-600-1" in ob_raw

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["version"] == __version__
    caps = doc["capabilities"]
    assert len(caps) >= 178
    assert caps["nist_ai_600_1_genai_pack"] is True
    assert caps["orbstack_vm_scaffold"] is True


def test_v1810_ieee_7009_and_init_rancher(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    i79_out = tmp_path / "IEEE_7009_FAILSAFE_PACK.md"
    assert main(["ieee-7009", str(hard), "--profile", "iso15066", "--out", str(i79_out), "--format", "json"]) == 0
    i79_res = json.loads(capsys.readouterr().out)
    assert i79_res["standard"] == "IEEE 7009-2024 Fail-Safe Design of Autonomous and Semi-Autonomous Systems"
    assert i79_res["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in i79_res["clauses"].values())
    i79_text = i79_out.read_text(encoding="utf-8")
    assert "IEEE 7009-2024" in i79_text
    assert "TELEMETRY_PRECHECK_PASS" in i79_text
    assert i79_res["report_sha256"] in i79_text

    assert main(["ieee-7009", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    assert "TELEMETRY_PRECHECK_FAIL" in capsys.readouterr().out

    rd_out = tmp_path / "worldflux.rancher.yaml"
    assert main(["init-rancher", "--profile", "iso15066", "--output", str(rd_out)]) == 0
    rd_res = json.loads(capsys.readouterr().out)
    assert rd_res["platform"] == "rancher-desktop"
    rd_raw = rd_out.read_text(encoding="utf-8")
    assert "network_mode: none" in rd_raw
    assert "read_only: true" in rd_raw
    assert "WORLDFLUX_TELEMETRY_EGRESS_BYTES=0" in rd_raw
    assert "ieee-7009" in rd_raw

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["version"] == __version__
    caps = doc["capabilities"]
    assert len(caps) >= 180
    assert caps["ieee7009_failsafe_pack"] is True
    assert caps["rancher_desktop_scaffold"] is True


def test_v1820_iso_23894_and_init_multipass(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    i23_out = tmp_path / "ISO_23894_AI_RISK_PACK.md"
    assert main(["iso-23894", str(hard), "--profile", "iso15066", "--out", str(i23_out), "--format", "json"]) == 0
    i23_res = json.loads(capsys.readouterr().out)
    assert i23_res["standard"] == "ISO/IEC 23894:2023 Artificial Intelligence Risk Management Guidance"
    assert i23_res["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in i23_res["clauses"].values())
    i23_text = i23_out.read_text(encoding="utf-8")
    assert "ISO/IEC 23894:2023" in i23_text
    assert "TELEMETRY_PRECHECK_PASS" in i23_text
    assert i23_res["report_sha256"] in i23_text

    assert main(["iso-23894", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    assert "TELEMETRY_PRECHECK_FAIL" in capsys.readouterr().out

    mp_out = tmp_path / "worldflux.multipass.yaml"
    assert main(["init-multipass", "--profile", "iso15066", "--output", str(mp_out)]) == 0
    mp_res = json.loads(capsys.readouterr().out)
    assert mp_res["platform"] == "ubuntu-multipass"
    mp_raw = mp_out.read_text(encoding="utf-8")
    assert "#cloud-config" in mp_raw
    assert "network_mode: none" in mp_raw
    assert "read_only: true" in mp_raw
    assert "WORLDFLUX_TELEMETRY_EGRESS_BYTES=0" in mp_raw
    assert "iso-23894" in mp_raw

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["version"] == __version__
    caps = doc["capabilities"]
    assert len(caps) >= 182
    assert caps["iso23894_ai_risk_pack"] is True
    assert caps["multipass_vm_scaffold"] is True


def test_v1830_sae_j3018_and_init_finch(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    sae_out = tmp_path / "SAE_J3018_ADS_TEST_PACK.md"
    assert main(["sae-j3018", str(hard), "--profile", "iso15066", "--out", str(sae_out), "--format", "json"]) == 0
    sae_res = json.loads(capsys.readouterr().out)
    assert sae_res["standard"] == "SAE J3018:2020 Guidelines for Safe On-Road Testing of Prototype Automated Driving Systems"
    assert sae_res["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in sae_res["clauses"].values())
    sae_text = sae_out.read_text(encoding="utf-8")
    assert "SAE J3018:2020" in sae_text
    assert "TELEMETRY_PRECHECK_PASS" in sae_text
    assert sae_res["report_sha256"] in sae_text

    assert main(["sae-j3018", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    assert "TELEMETRY_PRECHECK_FAIL" in capsys.readouterr().out

    fn_out = tmp_path / "worldflux.finch.yaml"
    assert main(["init-finch", "--profile", "iso15066", "--output", str(fn_out)]) == 0
    fn_res = json.loads(capsys.readouterr().out)
    assert fn_res["platform"] == "aws-finch"
    fn_raw = fn_out.read_text(encoding="utf-8")
    assert "network_mode: none" in fn_raw
    assert "read_only: true" in fn_raw
    assert "WORLDFLUX_TELEMETRY_EGRESS_BYTES=0" in fn_raw
    assert "sae-j3018" in fn_raw

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["version"] == __version__
    caps = doc["capabilities"]
    assert len(caps) >= 184
    assert caps["sae_j3018_ads_test_pack"] is True
    assert caps["aws_finch_scaffold"] is True


def test_v1840_iec_62998_1_and_init_incus(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    i629_out = tmp_path / "IEC_62998_1_SENSOR_PACK.md"
    assert main(["iec-62998-1", str(hard), "--profile", "iso15066", "--out", str(i629_out), "--format", "json"]) == 0
    i629_res = json.loads(capsys.readouterr().out)
    assert (
        i629_res["standard"]
        == "IEC 62998-1:2019 Safety-Related Sensors Used for the Protection of Persons (3D LiDAR/Radar/Vision)"
    )
    assert i629_res["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in i629_res["clauses"].values())
    i629_text = i629_out.read_text(encoding="utf-8")
    assert "IEC 62998-1:2019" in i629_text
    assert "TELEMETRY_PRECHECK_PASS" in i629_text
    assert i629_res["report_sha256"] in i629_text

    assert main(["iec-62998-1", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    assert "TELEMETRY_PRECHECK_FAIL" in capsys.readouterr().out

    inc_out = tmp_path / "worldflux.incus.yaml"
    assert main(["init-incus", "--profile", "iso15066", "--output", str(inc_out)]) == 0
    inc_res = json.loads(capsys.readouterr().out)
    assert inc_res["platform"] == "linux-incus"
    inc_raw = inc_out.read_text(encoding="utf-8")
    assert 'security.nesting: "false"' in inc_raw
    assert 'environment.WORLDFLUX_TELEMETRY_EGRESS_BYTES: "0"' in inc_raw
    assert 'user.network_mode: "none"' in inc_raw
    assert 'user.read_only: "true"' in inc_raw
    assert "iec-62998-1" in inc_raw

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["version"] == __version__
    caps = doc["capabilities"]
    assert len(caps) >= 186
    assert caps["iec62998_1_sensor_pack"] is True
    assert caps["linux_incus_scaffold"] is True


def test_v1850_ul_1998_and_init_distrobox(tmp_path: Path, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    ul_out = tmp_path / "UL_1998_SW_SAFETY_PACK.md"
    assert main(["ul-1998", str(hard), "--profile", "iso15066", "--out", str(ul_out), "--format", "json"]) == 0
    ul_res = json.loads(capsys.readouterr().out)
    assert ul_res["standard"] == "ANSI/UL 1998:2018 Standard for Software in Programmable Components"
    assert ul_res["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in ul_res["clauses"].values())
    ul_text = ul_out.read_text(encoding="utf-8")
    assert "ANSI/UL 1998:2018" in ul_text
    assert "TELEMETRY_PRECHECK_PASS" in ul_text
    assert ul_res["report_sha256"] in ul_text

    assert main(["ul-1998", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    assert "TELEMETRY_PRECHECK_FAIL" in capsys.readouterr().out

    db_out = tmp_path / "worldflux.distrobox.ini"
    assert main(["init-distrobox", "--profile", "iso15066", "--output", str(db_out)]) == 0
    db_res = json.loads(capsys.readouterr().out)
    assert db_res["platform"] == "distrobox-rootless"
    db_raw = db_out.read_text(encoding="utf-8")
    assert "[worldflux-safety-gate]" in db_raw
    assert 'additional_flags="--network=none --read-only"' in db_raw
    assert "WORLDFLUX_TELEMETRY_EGRESS_BYTES=0" in db_raw
    assert "ul-1998" in db_raw

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["version"] == __version__
    caps = doc["capabilities"]
    assert len(caps) >= 188
    assert caps["ul1998_sw_safety_pack"] is True
    assert caps["distrobox_rootless_scaffold"] is True


def test_v1860_ansi_ria_r15_06_and_init_devcontainer(tmp_path: Path, capsys) -> None:
    import pytest

    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    r15_out = tmp_path / "ANSI_RIA_R15_06_SAFETY_PACK.md"
    assert main(["ansi-ria-r15-06", str(hard), "--profile", "iso15066", "--out", str(r15_out), "--format", "json"]) == 0
    r15_res = json.loads(capsys.readouterr().out)
    assert r15_res["standard"] == "ANSI/RIA R15.06-2012 / ANSI/A3 R15.06-2025 Industrial Robots and Robot Systems — Safety Requirements"
    assert r15_res["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in r15_res["clauses"].values())
    r15_text = r15_out.read_text(encoding="utf-8")
    assert "ANSI/RIA R15.06-2012 / ANSI/A3 R15.06-2025" in r15_text
    assert "TELEMETRY_PRECHECK_PASS" in r15_text
    assert r15_res["report_sha256"] in r15_text

    assert main(["ansi-ria-r15-06", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    assert "TELEMETRY_PRECHECK_FAIL" in capsys.readouterr().out

    dev_out = tmp_path / ".devcontainer" / "devcontainer.json"
    assert main(["init-devcontainer", "--profile", "iso15066", "--out", str(dev_out)]) == 0
    dev_res = json.loads(capsys.readouterr().out)
    assert dev_res["platform"] == "vscode-devcontainer"
    dev_cfg = json.loads(dev_out.read_text(encoding="utf-8"))
    assert "--network=none" in dev_cfg["runArgs"]
    assert "--read-only" in dev_cfg["runArgs"]
    assert dev_cfg["containerEnv"]["WORLDFLUX_TELEMETRY_EGRESS_BYTES"] == "0"
    assert "ansi-ria-r15-06" in dev_cfg["postCreateCommand"]

    with pytest.raises(FileExistsError):
        main(["init-devcontainer", "--profile", "iso15066", "--out", str(dev_out)])
    assert main(["init-devcontainer", "--profile", "iso15066", "--out", str(dev_out), "--force"]) == 0
    capsys.readouterr()

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["version"] == __version__
    caps = doc["capabilities"]
    assert len(caps) >= 190
    assert caps["ansi_ria_r15_06_pack"] is True
    assert caps["devcontainer_vs_code_scaffold"] is True


def test_v1870_csa_z434_and_init_devbox(tmp_path: Path, capsys) -> None:
    import pytest

    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    csa_out = tmp_path / "CSA_Z434_ROBOT_PACK.md"
    assert main(["csa-z434", str(hard), "--profile", "iso15066", "--out", str(csa_out), "--format", "json"]) == 0
    csa_res = json.loads(capsys.readouterr().out)
    assert csa_res["standard"] == "CSA Z434-14/25 Industrial Robots and Robot Systems — Safety Requirements"
    assert csa_res["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in csa_res["clauses"].values())
    csa_text = csa_out.read_text(encoding="utf-8")
    assert "CSA Z434-14/25" in csa_text
    assert "TELEMETRY_PRECHECK_PASS" in csa_text
    assert csa_res["report_sha256"] in csa_text

    assert main(["csa-z434", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    assert "TELEMETRY_PRECHECK_FAIL" in capsys.readouterr().out

    dbox_out = tmp_path / "devbox.json"
    assert main(["init-devbox", "--profile", "iso15066", "--out", str(dbox_out)]) == 0
    dbox_res = json.loads(capsys.readouterr().out)
    assert dbox_res["platform"] == "jetify-devbox"
    dbox_cfg = json.loads(dbox_out.read_text(encoding="utf-8"))
    assert dbox_cfg["env"]["WORLDFLUX_TELEMETRY_EGRESS_BYTES"] == "0"
    assert "csa-z434" in dbox_cfg["shell"]["scripts"]["safety_gate"][0]

    with pytest.raises(FileExistsError):
        main(["init-devbox", "--profile", "iso15066", "--out", str(dbox_out)])
    assert main(["init-devbox", "--profile", "iso15066", "--out", str(dbox_out), "--force"]) == 0
    capsys.readouterr()

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["version"] == __version__
    caps = doc["capabilities"]
    assert len(caps) >= 192
    assert caps["csa_z434_robot_pack"] is True
    assert caps["jetify_devbox_scaffold"] is True


def test_v1880_jis_b_8445_and_init_flox(tmp_path: Path, capsys) -> None:
    import pytest

    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    jis_out = tmp_path / "JIS_B_8445_ROBOT_PACK.md"
    assert main(["jis-b-8445", str(hard), "--profile", "iso15066", "--out", str(jis_out), "--format", "json"]) == 0
    jis_res = json.loads(capsys.readouterr().out)
    assert jis_res["standard"] == "JIS B 8445 / JIS B 8446:2016/2025 Japanese Personal Care & Industrial Robot Safety Requirements"
    assert jis_res["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED", "NOT_ASSESSABLE_FROM_TELEMETRY"} for v in jis_res["clauses"].values())
    assert jis_res["clauses"]["Clause 6.4 Biomechanical Force & ZMP Balance"] == "NOT_ASSESSABLE_FROM_TELEMETRY"
    jis_text = jis_out.read_text(encoding="utf-8")
    assert "JIS B 8445 / JIS B 8446" in jis_text
    assert "TELEMETRY_PRECHECK_PASS" in jis_text
    assert jis_res["report_sha256"] in jis_text

    assert main(["jis-b-8445", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    assert "TELEMETRY_PRECHECK_FAIL" in capsys.readouterr().out

    flox_out = tmp_path / ".flox" / "env" / "manifest.toml"
    assert main(["init-flox", "--profile", "iso15066", "--out", str(flox_out)]) == 0
    flox_res = json.loads(capsys.readouterr().out)
    assert flox_res["platform"] == "flox-nix-env"
    flox_raw = flox_out.read_text(encoding="utf-8")
    assert 'WORLDFLUX_TELEMETRY_EGRESS_BYTES = "0"' in flox_raw
    assert "jis-b-8445" in flox_raw

    with pytest.raises(FileExistsError):
        main(["init-flox", "--profile", "iso15066", "--out", str(flox_out)])
    assert main(["init-flox", "--profile", "iso15066", "--out", str(flox_out), "--force"]) == 0
    capsys.readouterr()

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["version"] == __version__
    caps = doc["capabilities"]
    assert len(caps) >= 194
    assert caps["jis_b_8445_robot_pack"] is True
    assert caps["flox_nix_env_scaffold"] is True


def test_v1890_en_1175_and_init_mise(tmp_path: Path, capsys) -> None:
    import pytest

    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    en_out = tmp_path / "EN_1175_TRUCK_PACK.md"
    assert main(["en-1175", str(hard), "--profile", "iso15066", "--out", str(en_out), "--format", "json"]) == 0
    en_res = json.loads(capsys.readouterr().out)
    assert en_res["standard"] == "EN 1175:2020 Safety of Industrial Trucks — Electrical/Electronic Requirements"
    assert en_res["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in en_res["clauses"].values())
    en_text = en_out.read_text(encoding="utf-8")
    assert "EN 1175:2020" in en_text
    assert "TELEMETRY_PRECHECK_PASS" in en_text
    assert en_res["report_sha256"] in en_text

    assert main(["en-1175", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    assert "TELEMETRY_PRECHECK_FAIL" in capsys.readouterr().out

    mise_out = tmp_path / "mise.toml"
    assert main(["init-mise", "--profile", "iso15066", "--out", str(mise_out)]) == 0
    mise_res = json.loads(capsys.readouterr().out)
    assert mise_res["platform"] == "mise-en-place"
    mise_raw = mise_out.read_text(encoding="utf-8")
    assert 'WORLDFLUX_TELEMETRY_EGRESS_BYTES = "0"' in mise_raw
    assert "en-1175" in mise_raw

    with pytest.raises(FileExistsError):
        main(["init-mise", "--profile", "iso15066", "--out", str(mise_out)])
    assert main(["init-mise", "--profile", "iso15066", "--out", str(mise_out), "--force"]) == 0
    capsys.readouterr()

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["version"] == __version__
    caps = doc["capabilities"]
    assert len(caps) >= 196
    assert caps["en1175_industrial_truck_pack"] is True
    assert caps["mise_en_place_scaffold"] is True


def test_v1900_gb_11291_2_and_init_direnv(tmp_path: Path, capsys) -> None:
    import pytest

    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    gb_out = tmp_path / "GB_11291_2_ROBOT_PACK.md"
    assert main(["gb-11291-2", str(hard), "--profile", "iso15066", "--out", str(gb_out), "--format", "json"]) == 0
    gb_res = json.loads(capsys.readouterr().out)
    assert gb_res["standard"] == "GB 11291.2 / GB 11291.1-2025 China National Industrial Robot & Humanoid Cell Safety Requirements"
    assert gb_res["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in gb_res["clauses"].values())
    gb_text = gb_out.read_text(encoding="utf-8")
    assert "GB 11291.2 / GB 11291.1" in gb_text
    assert "TELEMETRY_PRECHECK_PASS" in gb_text
    assert gb_res["report_sha256"] in gb_text

    assert main(["gb-11291-2", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    assert "TELEMETRY_PRECHECK_FAIL" in capsys.readouterr().out

    envrc_out = tmp_path / ".envrc"
    assert main(["init-direnv", "--profile", "iso15066", "--out", str(envrc_out)]) == 0
    envrc_res = json.loads(capsys.readouterr().out)
    assert envrc_res["platform"] == "direnv-shell"
    envrc_raw = envrc_out.read_text(encoding="utf-8")
    assert "export WORLDFLUX_TELEMETRY_EGRESS_BYTES=0" in envrc_raw
    assert "gb-11291-2" in envrc_raw

    with pytest.raises(FileExistsError):
        main(["init-direnv", "--profile", "iso15066", "--out", str(envrc_out)])
    assert main(["init-direnv", "--profile", "iso15066", "--out", str(envrc_out), "--force"]) == 0
    capsys.readouterr()

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["version"] == __version__
    caps = doc["capabilities"]
    assert len(caps) >= 198
    assert caps["gb_11291_2_robot_pack"] is True
    assert caps["direnv_shell_scaffold"] is True


def test_v1910_ks_b_7305_and_init_asdf(tmp_path: Path, capsys) -> None:
    import pytest

    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    ks_out = tmp_path / "KS_B_7305_ROBOT_PACK.md"
    assert main(["ks-b-7305", str(hard), "--profile", "iso15066", "--out", str(ks_out), "--format", "json"]) == 0
    ks_res = json.loads(capsys.readouterr().out)
    assert ks_res["standard"] == "KS B 7305 / KS B ISO 10218:2025 Korea Robotics & Collaborative Robot Safety Requirements"
    assert ks_res["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in ks_res["clauses"].values())
    ks_text = ks_out.read_text(encoding="utf-8")
    assert "KS B 7305 / KS B ISO 10218" in ks_text
    assert "TELEMETRY_PRECHECK_PASS" in ks_text
    assert ks_res["report_sha256"] in ks_text

    assert main(["ks-b-7305", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    assert "TELEMETRY_PRECHECK_FAIL" in capsys.readouterr().out

    asdf_out = tmp_path / ".tool-versions"
    assert main(["init-asdf", "--profile", "iso15066", "--out", str(asdf_out)]) == 0
    asdf_res = json.loads(capsys.readouterr().out)
    assert asdf_res["platform"] == "asdf-polyglot"
    asdf_raw = asdf_out.read_text(encoding="utf-8")
    assert "python 3.12.7" in asdf_raw
    assert "WORLDFLUX_TELEMETRY_EGRESS_BYTES=0" in asdf_raw
    assert "ks-b-7305" in asdf_raw

    with pytest.raises(FileExistsError):
        main(["init-asdf", "--profile", "iso15066", "--out", str(asdf_out)])
    assert main(["init-asdf", "--profile", "iso15066", "--out", str(asdf_out), "--force"]) == 0
    capsys.readouterr()

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["version"] == __version__
    caps = doc["capabilities"]
    assert len(caps) >= 202
    assert caps["ks_b_7305_robot_pack"] is True
    assert caps["asdf_polyglot_scaffold"] is True
    assert caps["as_nzs_4024_3301_robot_pack"] is True
    assert caps["vfox_polyglot_scaffold"] is True


def test_v1920_as_nzs_4024_3301_and_init_vfox(tmp_path: Path, capsys) -> None:
    import pytest

    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    as_out = tmp_path / "as_nzs_4024_3301_pack.md"
    assert main(["as-nzs-4024-3301", str(hard), "--profile", "iso15066", "--out", str(as_out), "--format", "json"]) == 0
    as_res = json.loads(capsys.readouterr().out)
    assert as_res["standard"] == "AS/NZS 4024.3301:2017 Australia/New Zealand Industrial Robots & Integrated Robotic Systems"
    assert as_res["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED", "NOT_ASSESSABLE_FROM_TELEMETRY"} for v in as_res["clauses"].values())
    assert as_res["clauses"]["Clause 5.5 Power & Force Limiting"] == "NOT_ASSESSABLE_FROM_TELEMETRY"
    as_text = as_out.read_text(encoding="utf-8")
    assert "AS/NZS 4024.3301:2017" in as_text
    assert "Clause 5.4" in as_text
    assert "Clause 5.5" in as_text
    assert "Clause 5.10" in as_text
    assert "Clause 7.2" in as_text
    assert as_res["report_sha256"] in as_text

    assert main(["as-nzs-4024-3301", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    assert "TELEMETRY_PRECHECK_FAIL" in capsys.readouterr().out

    vfox_out = tmp_path / ".vfox.toml"
    assert main(["init-vfox", "--profile", "iso15066", "--out", str(vfox_out)]) == 0
    vfox_res = json.loads(capsys.readouterr().out)
    assert vfox_res["platform"] == "vfox-polyglot"
    vfox_raw = vfox_out.read_text(encoding="utf-8")
    assert 'python = "3.12"' in vfox_raw
    assert f"worldflux-cli=={__version__}" in vfox_raw
    assert "WORLDFLUX_TELEMETRY_EGRESS_BYTES=0" in vfox_raw
    assert "as-nzs-4024-3301" in vfox_raw

    with pytest.raises(FileExistsError):
        main(["init-vfox", "--profile", "iso15066", "--out", str(vfox_out)])
    assert main(["init-vfox", "--profile", "iso15066", "--out", str(vfox_out), "--force"]) == 0
    capsys.readouterr()

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["version"] == __version__
    assert len(doc["capabilities"]) >= 202
    assert doc["capabilities"]["as_nzs_4024_3301_robot_pack"] is True
    assert doc["capabilities"]["vfox_polyglot_scaffold"] is True


def test_v1930_bs_8611_2023_and_init_proto(tmp_path: Path, capsys) -> None:
    import pytest

    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    bs_out = tmp_path / "bs_8611_2023_pack.md"
    assert main(["bs-8611-2023", str(hard), "--profile", "iso15066", "--out", str(bs_out), "--format", "json"]) == 0
    bs_res = json.loads(capsys.readouterr().out)
    assert bs_res["standard"] == "BS 8611:2023 British Standards Institution Ethical Design & Application of Robots"
    assert bs_res["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in bs_res["clauses"].values())
    bs_text = bs_out.read_text(encoding="utf-8")
    assert "BS 8611:2023" in bs_text
    assert "Clause 4.2" in bs_text
    assert "Clause 4.4" in bs_text
    assert "Clause 4.6" in bs_text
    assert "Clause 5.2" in bs_text
    assert bs_res["report_sha256"] in bs_text

    assert main(["bs-8611-2023", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    assert "TELEMETRY_PRECHECK_FAIL" in capsys.readouterr().out

    proto_out = tmp_path / ".prototools"
    assert main(["init-proto", "--profile", "iso15066", "--out", str(proto_out)]) == 0
    proto_res = json.loads(capsys.readouterr().out)
    assert proto_res["platform"] == "moonrepo-proto"
    proto_raw = proto_out.read_text(encoding="utf-8")
    assert 'python = "3.12"' in proto_raw
    assert f"worldflux-cli=={__version__}" in proto_raw
    assert "WORLDFLUX_TELEMETRY_EGRESS_BYTES" in proto_raw
    assert "bs-8611-2023" in proto_raw

    with pytest.raises(FileExistsError):
        main(["init-proto", "--profile", "iso15066", "--out", str(proto_out)])
    assert main(["init-proto", "--profile", "iso15066", "--out", str(proto_out), "--force"]) == 0
    capsys.readouterr()

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["version"] == __version__
    assert len(doc["capabilities"]) >= 204
    assert doc["capabilities"]["bs_8611_2023_robot_ethics_pack"] is True
    assert doc["capabilities"]["moonrepo_proto_scaffold"] is True


def test_v1940_din_en_iso_10218_1_and_init_hermit(tmp_path: Path, capsys) -> None:
    import pytest

    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    din_out = tmp_path / "din_en_iso_10218_1_pack.md"
    assert main(["din-en-iso-10218-1", str(hard), "--profile", "iso15066", "--out", str(din_out), "--format", "json"]) == 0
    din_res = json.loads(capsys.readouterr().out)
    assert din_res["standard"] == "DIN EN ISO 10218-1:2025 / DGUV Information 209-074 DACH Industrial Robotics"
    assert din_res["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED", "NOT_ASSESSABLE_FROM_TELEMETRY"} for v in din_res["clauses"].values())
    assert din_res["clauses"]["Clause 5.10.5 DGUV 209-074 PFL Pain Thresholds"] == "NOT_ASSESSABLE_FROM_TELEMETRY"
    din_text = din_out.read_text(encoding="utf-8")
    assert "DIN EN ISO 10218-1:2025" in din_text
    assert "Clause 5.10.2" in din_text
    assert "Clause 5.10.5" in din_text
    assert "Clause 5.4.2" in din_text
    assert "Clause 7.2" in din_text
    assert din_res["report_sha256"] in din_text

    assert main(["din-en-iso-10218-1", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    assert "TELEMETRY_PRECHECK_FAIL" in capsys.readouterr().out

    hermit_out = tmp_path / "worldflux.hermit.hcl"
    assert main(["init-hermit", "--profile", "iso15066", "--out", str(hermit_out)]) == 0
    hermit_res = json.loads(capsys.readouterr().out)
    assert hermit_res["platform"] == "cashapp-hermit"
    hermit_raw = hermit_out.read_text(encoding="utf-8")
    assert "python-3.12" in hermit_raw
    assert f"worldflux-cli=={__version__}" in hermit_raw
    assert "WORLDFLUX_TELEMETRY_EGRESS_BYTES" in hermit_raw
    assert "din-en-iso-10218-1" in hermit_raw

    with pytest.raises(FileExistsError):
        main(["init-hermit", "--profile", "iso15066", "--out", str(hermit_out)])
    assert main(["init-hermit", "--profile", "iso15066", "--out", str(hermit_out), "--force"]) == 0
    capsys.readouterr()

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["version"] == __version__
    assert len(doc["capabilities"]) >= 204
    assert doc["capabilities"]["din_en_iso_10218_1_dach_pack"] is True
    assert doc["capabilities"]["cashapp_hermit_scaffold"] is True


def test_v1950_nf_en_iso_10218_2_and_init_pkgx(tmp_path: Path, capsys) -> None:
    import pytest

    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    nf_out = tmp_path / "nf_en_iso_10218_2_pack.md"
    assert main(["nf-en-iso-10218-2", str(hard), "--profile", "iso15066", "--out", str(nf_out), "--format", "json"]) == 0
    nf_res = json.loads(capsys.readouterr().out)
    assert nf_res["standard"] == "NF EN ISO 10218-2:2025 / INRS ED 6319 French & EU Robot Cell Integration"
    assert nf_res["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in nf_res["clauses"].values())
    nf_text = nf_out.read_text(encoding="utf-8")
    assert "NF EN ISO 10218-2:2025" in nf_text
    assert "Clause 5.5.2" in nf_text
    assert "Clause 5.11" in nf_text
    assert "Clause 5.12" in nf_text
    assert "Clause 7.2" in nf_text
    assert nf_res["report_sha256"] in nf_text

    assert main(["nf-en-iso-10218-2", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    assert "TELEMETRY_PRECHECK_FAIL" in capsys.readouterr().out

    pkgx_out = tmp_path / "pkgx.yaml"
    assert main(["init-pkgx", "--profile", "iso15066", "--out", str(pkgx_out)]) == 0
    pkgx_res = json.loads(capsys.readouterr().out)
    assert pkgx_res["platform"] == "pkgx-polyglot"
    pkgx_raw = pkgx_out.read_text(encoding="utf-8")
    assert "python.org@3.12" in pkgx_raw
    assert f"worldflux-cli=={__version__}" in pkgx_raw
    assert "WORLDFLUX_TELEMETRY_EGRESS_BYTES" in pkgx_raw
    assert "nf-en-iso-10218-2" in pkgx_raw

    with pytest.raises(FileExistsError):
        main(["init-pkgx", "--profile", "iso15066", "--out", str(pkgx_out)])
    assert main(["init-pkgx", "--profile", "iso15066", "--out", str(pkgx_out), "--force"]) == 0
    capsys.readouterr()

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["version"] == __version__
    assert len(doc["capabilities"]) >= 206
    assert doc["capabilities"]["nf_en_iso_10218_2_france_pack"] is True
    assert doc["capabilities"]["pkgx_zero_egress_scaffold"] is True


def test_v1960_uni_en_iso_13482_and_init_aqua(tmp_path: Path, capsys) -> None:
    import pytest

    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    uni_out = tmp_path / "uni_en_iso_13482_pack.md"
    assert main(["uni-en-iso-13482", str(hard), "--profile", "iso15066", "--out", str(uni_out), "--format", "json"]) == 0
    uni_res = json.loads(capsys.readouterr().out)
    assert uni_res["standard"] == "UNI EN ISO 13482:2014/2025 / INAIL Italian & EU Personal Care Robot Safety"
    assert uni_res["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in uni_res["clauses"].values())
    uni_text = uni_out.read_text(encoding="utf-8")
    assert "UNI EN ISO 13482" in uni_text
    assert "Clause 5.3" in uni_text
    assert "Clause 5.6" in uni_text
    assert "Clause 5.10" in uni_text
    assert "Clause 7.2" in uni_text
    assert uni_res["report_sha256"] in uni_text

    assert main(["uni-en-iso-13482", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    assert "TELEMETRY_PRECHECK_FAIL" in capsys.readouterr().out

    aqua_out = tmp_path / "aqua.yaml"
    assert main(["init-aqua", "--profile", "iso15066", "--out", str(aqua_out)]) == 0
    aqua_res = json.loads(capsys.readouterr().out)
    assert aqua_res["platform"] == "aquaproj-aqua"
    aqua_raw = aqua_out.read_text(encoding="utf-8")
    assert "python@3.12" in aqua_raw
    assert f"worldflux-cli=={__version__}" in aqua_raw
    assert "WORLDFLUX_TELEMETRY_EGRESS_BYTES" in aqua_raw
    assert "uni-en-iso-13482" in aqua_raw

    with pytest.raises(FileExistsError):
        main(["init-aqua", "--profile", "iso15066", "--out", str(aqua_out)])
    assert main(["init-aqua", "--profile", "iso15066", "--out", str(aqua_out), "--force"]) == 0
    capsys.readouterr()

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["version"] == __version__
    assert len(doc["capabilities"]) >= 210
    assert doc["capabilities"]["uni_en_iso_13482_italy_pack"] is True
    assert doc["capabilities"]["aquaproj_aqua_scaffold"] is True


def test_v1970_abnt_nbr_iso_10218_and_init_devenv(tmp_path: Path, capsys) -> None:
    import pytest

    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    abnt_out = tmp_path / "abnt_nbr_iso_10218_pack.md"
    assert main(["abnt-nbr-iso-10218", str(hard), "--profile", "iso15066", "--out", str(abnt_out), "--format", "json"]) == 0
    abnt_res = json.loads(capsys.readouterr().out)
    assert abnt_res["standard"] == "ABNT NBR ISO 10218-1/-2 & NR-12 Brazilian & LATAM Industrial Robotics"
    assert abnt_res["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in abnt_res["clauses"].values())
    abnt_text = abnt_out.read_text(encoding="utf-8")
    assert "ABNT NBR ISO 10218" in abnt_text
    assert "Clause 5.4" in abnt_text
    assert "Clause 5.10" in abnt_text
    assert "Clause 5.11" in abnt_text
    assert "Clause 7.2" in abnt_text
    assert abnt_res["report_sha256"] in abnt_text

    assert main(["abnt-nbr-iso-10218", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    assert "TELEMETRY_PRECHECK_FAIL" in capsys.readouterr().out

    devenv_out = tmp_path / "devenv.nix"
    assert main(["init-devenv", "--profile", "iso15066", "--out", str(devenv_out)]) == 0
    devenv_res = json.loads(capsys.readouterr().out)
    assert devenv_res["platform"] == "cachix-devenv"
    devenv_raw = devenv_out.read_text(encoding="utf-8")
    assert 'version = "3.12"' in devenv_raw
    assert f"worldflux-cli=={__version__}" in devenv_raw
    assert "WORLDFLUX_TELEMETRY_EGRESS_BYTES" in devenv_raw
    assert "abnt-nbr-iso-10218" in devenv_raw

    with pytest.raises(FileExistsError):
        main(["init-devenv", "--profile", "iso15066", "--out", str(devenv_out)])
    assert main(["init-devenv", "--profile", "iso15066", "--out", str(devenv_out), "--force"]) == 0
    capsys.readouterr()

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["capabilities"]["abnt_nbr_iso_10218_latam_pack"] is True
    assert doc["capabilities"]["cachix_devenv_scaffold"] is True


def test_v1980_nom_004_stps_2020_and_init_brew(tmp_path: Path, capsys) -> None:
    import pytest

    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    nom_out = tmp_path / "nom_004_stps_2020_pack.md"
    assert main(["nom-004-stps-2020", str(hard), "--profile", "iso15066", "--out", str(nom_out), "--format", "json"]) == 0
    nom_res = json.loads(capsys.readouterr().out)
    assert nom_res["standard"] == "NOM-004-STPS-2020 / NMX-J-ISO-10218 Mexico STPS & USMCA Robotics"
    assert nom_res["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in nom_res["clauses"].values())
    nom_text = nom_out.read_text(encoding="utf-8")
    assert "NOM-004-STPS-2020" in nom_text
    assert "Clause 5.2" in nom_text
    assert "Clause 7.2" in nom_text
    assert "Clause 8.1" in nom_text
    assert "Clause 9.1" in nom_text
    assert nom_res["report_sha256"] in nom_text

    assert main(["nom-004-stps-2020", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    assert "TELEMETRY_PRECHECK_FAIL" in capsys.readouterr().out

    brew_out = tmp_path / "Brewfile"
    assert main(["init-brew", "--profile", "iso15066", "--out", str(brew_out)]) == 0
    brew_res = json.loads(capsys.readouterr().out)
    assert brew_res["platform"] == "homebrew-brewfile"
    brew_raw = brew_out.read_text(encoding="utf-8")
    assert 'brew "python@3.12"' in brew_raw
    assert f"worldflux-cli=={__version__}" in brew_raw
    assert "WORLDFLUX_TELEMETRY_EGRESS_BYTES" in brew_raw
    assert "nom-004-stps-2020" in brew_raw

    with pytest.raises(FileExistsError):
        main(["init-brew", "--profile", "iso15066", "--out", str(brew_out)])
    assert main(["init-brew", "--profile", "iso15066", "--out", str(brew_out), "--force"]) == 0
    capsys.readouterr()

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["version"] == __version__
    assert len(doc["capabilities"]) >= 214
    assert doc["capabilities"]["nom_004_stps_2020_mexico_pack"] is True
    assert doc["capabilities"]["homebrew_brewfile_scaffold"] is True


def test_v1990_bis_is_16818_and_init_winget(tmp_path: Path, capsys) -> None:
    import pytest

    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    bis_out = tmp_path / "bis_is_16818_pack.md"
    assert main(["bis-is-16818", str(hard), "--profile", "iso15066", "--out", str(bis_out), "--format", "json"]) == 0
    bis_res = json.loads(capsys.readouterr().out)
    assert bis_res["standard"] == "BIS IS 16818 / IS/ISO 10218 India Industrial Robotics"
    assert bis_res["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in bis_res["clauses"].values())
    bis_text = bis_out.read_text(encoding="utf-8")
    assert "BIS IS 16818" in bis_text
    assert "Clause 5.1" in bis_text
    assert "Clause 5.6" in bis_text
    assert "Clause 5.9" in bis_text
    assert "Clause 7.2" in bis_text
    assert bis_res["report_sha256"] in bis_text

    assert main(["bis-is-16818", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    assert "TELEMETRY_PRECHECK_FAIL" in capsys.readouterr().out

    winget_out = tmp_path / "worldflux.winget.dsc.yaml"
    assert main(["init-winget", "--profile", "iso15066", "--out", str(winget_out)]) == 0
    winget_res = json.loads(capsys.readouterr().out)
    assert winget_res["platform"] == "windows-winget-dsc"
    winget_raw = winget_out.read_text(encoding="utf-8")
    assert "Python.Python.3.12" in winget_raw
    assert f"worldflux-cli=={__version__}" in winget_raw
    assert "WORLDFLUX_TELEMETRY_EGRESS_BYTES" in winget_raw
    assert "bis-is-16818" in winget_raw

    with pytest.raises(FileExistsError):
        main(["init-winget", "--profile", "iso15066", "--out", str(winget_out)])
    assert main(["init-winget", "--profile", "iso15066", "--out", str(winget_out), "--force"]) == 0
    capsys.readouterr()

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["version"] == __version__
    assert len(doc["capabilities"]) >= 216
    assert doc["capabilities"]["bis_is_16818_india_pack"] is True
    assert doc["capabilities"]["windows_winget_dsc_scaffold"] is True


def test_v2000_gso_iso_10218_and_init_scoop(tmp_path: Path, capsys) -> None:
    import pytest

    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    gso_out = tmp_path / "gso_iso_10218_pack.md"
    assert main(["gso-iso-10218", str(hard), "--profile", "iso15066", "--out", str(gso_out), "--format", "json"]) == 0
    gso_res = json.loads(capsys.readouterr().out)
    assert gso_res["standard"] == "GSO ISO 10218 / MoIAT UAE & GCC Sovereign Robotics"
    assert gso_res["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in gso_res["clauses"].values())
    gso_text = gso_out.read_text(encoding="utf-8")
    assert "GSO ISO 10218" in gso_text
    assert "Clause 5.1" in gso_text
    assert "Clause 5.7" in gso_text
    assert "Clause 5.10" in gso_text
    assert "Clause 7.2" in gso_text
    assert gso_res["report_sha256"] in gso_text

    assert main(["gso-iso-10218", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    assert "TELEMETRY_PRECHECK_FAIL" in capsys.readouterr().out

    scoop_out = tmp_path / "worldflux-cli.scoop.json"
    assert main(["init-scoop", "--profile", "iso15066", "--out", str(scoop_out)]) == 0
    scoop_res = json.loads(capsys.readouterr().out)
    assert scoop_res["platform"] == "windows-scoop-manifest"
    scoop_doc = json.loads(scoop_out.read_text(encoding="utf-8"))
    assert scoop_doc["version"] == __version__
    assert "python312" in scoop_doc["depends"]
    assert scoop_doc["env_set"]["WORLDFLUX_CLI_PACKAGE"] == f"worldflux-cli=={__version__}"
    assert scoop_doc["env_set"]["WORLDFLUX_TELEMETRY_EGRESS_BYTES"] == "0"
    assert "gso-iso-10218" in scoop_doc["check_command"]

    with pytest.raises(FileExistsError):
        main(["init-scoop", "--profile", "iso15066", "--out", str(scoop_out)])
    assert main(["init-scoop", "--profile", "iso15066", "--out", str(scoop_out), "--force"]) == 0
    capsys.readouterr()

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["version"] == __version__
    assert len(doc["capabilities"]) >= 218
    assert doc["capabilities"]["gso_iso_10218_gcc_pack"] is True
    assert doc["capabilities"]["windows_scoop_manifest_scaffold"] is True


def test_v2100_ss_624_and_init_choco(tmp_path: Path, capsys) -> None:
    import pytest

    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    ss_out = tmp_path / "ss_624_pack.md"
    assert main(["ss-624", str(hard), "--profile", "iso15066", "--out", str(ss_out), "--format", "json"]) == 0
    ss_res = json.loads(capsys.readouterr().out)
    assert ss_res["standard"] == "SS 624 / EnterpriseSG MOM Singapore Autonomous Robotics"
    assert ss_res["conformance_verdict"] == "TELEMETRY_PRECHECK_PASS"
    assert all(v in {"PASS", "HUMAN_EVIDENCE_REQUIRED"} for v in ss_res["clauses"].values())
    ss_text = ss_out.read_text(encoding="utf-8")
    assert "SS 624" in ss_text
    assert "Clause 5.1" in ss_text
    assert "Clause 5.5" in ss_text
    assert "Clause 5.8" in ss_text
    assert "Clause 7.2" in ss_text
    assert ss_res["report_sha256"] in ss_text

    assert main(["ss-624", str(unsafe), "--profile", "iso15066", "--format", "markdown"]) == 2
    assert "TELEMETRY_PRECHECK_FAIL" in capsys.readouterr().out

    choco_out = tmp_path / "worldflux-cli.nuspec"
    assert main(["init-choco", "--profile", "iso15066", "--out", str(choco_out)]) == 0
    choco_res = json.loads(capsys.readouterr().out)
    assert choco_res["platform"] == "windows-chocolatey-nuspec"
    choco_raw = choco_out.read_text(encoding="utf-8")
    assert f"<version>{__version__}</version>" in choco_raw
    assert 'id="python312"' in choco_raw
    assert 'WORLDFLUX_TELEMETRY_EGRESS_BYTES="0"' in choco_raw
    assert "ss-624" in choco_raw

    with pytest.raises(FileExistsError):
        main(["init-choco", "--profile", "iso15066", "--out", str(choco_out)])
    assert main(["init-choco", "--profile", "iso15066", "--out", str(choco_out), "--force"]) == 0
    capsys.readouterr()

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["version"] == __version__
    assert len(doc["capabilities"]) >= 221
    assert doc["capabilities"]["mcp_stdio_server"] is True
    assert doc["capabilities"]["ss_624_singapore_pack"] is True
    assert doc["capabilities"]["windows_chocolatey_nuspec_scaffold"] is True


def test_wflux_shorthand_and_inspect_gate_aliases(tmp_path: Path, capsys) -> None:
    pyproject_text = (
        Path(__file__).resolve().parents[1] / "pyproject.toml"
    ).read_text(encoding="utf-8")
    assert 'wflux = "worldflux_cli.cli:main"' in pyproject_text
    assert 'worldflux = "worldflux_cli.cli:main"' in pyproject_text

    sample_log = tmp_path / "hardened_smoke.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(sample_log)]) == 0
    capsys.readouterr()

    assert main(["audit", str(sample_log)]) == 0
    audit_doc = json.loads(capsys.readouterr().out)
    assert main(["inspect", str(sample_log)]) == 0
    inspect_doc = json.loads(capsys.readouterr().out)
    assert inspect_doc == audit_doc
    assert inspect_doc["passed_count"] == 12

    assert main(["audit-gate", str(sample_log)]) == 0
    audit_gate_doc = json.loads(capsys.readouterr().out)
    assert main(["gate", str(sample_log)]) == 0
    gate_doc = json.loads(capsys.readouterr().out)
    assert gate_doc == audit_gate_doc
    assert gate_doc["passed_count"] == 12
    assert gate_doc["blocking_reasons"] == []

    assert main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert "wflux" in doc["cli_aliases"]
    assert "worldflux" in doc["cli_aliases"]


def test_ros2_zstd_extended_cdr_non_kinematic_and_sarif_integrity(tmp_path: Path, capsys) -> None:
    import shutil
    import subprocess
    from worldflux_cli.reporter import render_sarif_report

    def _zstd_compress(data: bytes) -> bytes:
        try:
            from compression import zstd as std_zstd  # type: ignore[import-not-found]

            return std_zstd.compress(data)
        except ImportError:
            import zstandard  # type: ignore[import-not-found]

            return zstandard.ZstdCompressor().compress(data)

    def _cdr_pad(buf: bytearray, align: int) -> None:
        rem = len(buf) % align
        if rem:
            buf.extend(b"\x00" * (align - rem))

    def _cdr_str(buf: bytearray, s: str, endian: str = "<") -> None:
        _cdr_pad(buf, 4)
        raw = s.encode("utf-8") + b"\x00"
        buf.extend(struct.pack(f"{endian}I", len(raw)) + raw)

    def _cdr_header(buf: bytearray, ts: float, frame_id: str, endian: str = "<") -> None:
        _cdr_pad(buf, 4)
        sec = int(ts)
        nsec = int(round((ts - sec) * 1e9))
        buf.extend(struct.pack(f"{endian}iI", sec, nsec))
        _cdr_str(buf, frame_id, endian)

    def _msg_odom(ts: float, vx: float) -> bytes:
        b = bytearray()
        _cdr_header(b, ts, "odom")
        _cdr_str(b, "base_link")
        _cdr_pad(b, 8)
        b.extend(struct.pack("<7d", ts, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0))
        _cdr_pad(b, 8)
        b.extend(struct.pack("<36d", *([0.0] * 36)))
        _cdr_pad(b, 8)
        b.extend(struct.pack("<6d", vx, 0.0, 0.0, 0.0, 0.0, 0.05))
        return b"\x00\x01\x00\x00" + bytes(b)

    def _msg_scan(ts: float, min_r: float) -> bytes:
        b = bytearray()
        _cdr_header(b, ts, "laser")
        _cdr_pad(b, 4)
        b.extend(struct.pack("<7f", -1.5, 1.5, 0.5, 0.0, 0.0, 0.1, 10.0))
        b.extend(struct.pack("<I3f", 3, min_r, min_r + 0.5, min_r + 1.0))
        return b"\x00\x01\x00\x00" + bytes(b)

    def _msg_imu(ts: float, ax: float, ay: float, az_ang: float) -> bytes:
        b = bytearray()
        _cdr_header(b, ts, "imu_link")
        _cdr_pad(b, 8)
        b.extend(struct.pack("<4d", 0.0, 0.0, 0.0, 1.0))
        _cdr_pad(b, 8)
        b.extend(struct.pack("<9d", *([0.0] * 9)))
        _cdr_pad(b, 8)
        b.extend(struct.pack("<3d", 0.0, 0.0, az_ang))
        _cdr_pad(b, 8)
        b.extend(struct.pack("<9d", *([0.0] * 9)))
        _cdr_pad(b, 8)
        b.extend(struct.pack("<3d", ax, ay, 9.81))
        _cdr_pad(b, 8)
        b.extend(struct.pack("<9d", *([0.0] * 9)))
        return b"\x00\x01\x00\x00" + bytes(b)

    def _msg_twist_be(vx: float, az: float) -> bytes:
        return b"\x00\x00\x00\x00" + struct.pack(">6d", vx, 0.0, 0.0, 0.0, 0.0, az)

    def _build_mcap(include_pcd: bool = False) -> bytes:
        schemas = [
            _pack_record(0x03, struct.pack("<H", 1) + _pack_string("nav_msgs/msg/Odometry") + _pack_string("ros2msg") + _pack_string("")),
            _pack_record(0x03, struct.pack("<H", 2) + _pack_string("sensor_msgs/msg/LaserScan") + _pack_string("ros2msg") + _pack_string("")),
            _pack_record(0x03, struct.pack("<H", 3) + _pack_string("sensor_msgs/msg/Imu") + _pack_string("ros2msg") + _pack_string("")),
            _pack_record(0x03, struct.pack("<H", 4) + _pack_string("std_msgs/msg/Bool") + _pack_string("ros2msg") + _pack_string("")),
            _pack_record(0x03, struct.pack("<H", 5) + _pack_string("geometry_msgs/msg/Twist") + _pack_string("ros2msg") + _pack_string("")),
            _pack_record(0x03, struct.pack("<H", 6) + _pack_string("tf2_msgs/msg/TFMessage") + _pack_string("ros2msg") + _pack_string("")),
            _pack_record(0x03, struct.pack("<H", 7) + _pack_string("rcl_interfaces/msg/Log") + _pack_string("ros2msg") + _pack_string("")),
        ]
        channels = [
            _pack_record(0x04, struct.pack("<HH", 1, 1) + _pack_string("/odom") + _pack_string("cdr") + struct.pack("<I", 0)),
            _pack_record(0x04, struct.pack("<HH", 2, 2) + _pack_string("/scan") + _pack_string("cdr") + struct.pack("<I", 0)),
            _pack_record(0x04, struct.pack("<HH", 3, 3) + _pack_string("/imu") + _pack_string("cdr") + struct.pack("<I", 0)),
            _pack_record(0x04, struct.pack("<HH", 4, 4) + _pack_string("/safety/estop") + _pack_string("cdr") + struct.pack("<I", 0)),
            _pack_record(0x04, struct.pack("<HH", 5, 5) + _pack_string("/cmd_vel_be") + _pack_string("cdr") + struct.pack("<I", 0)),
            _pack_record(0x04, struct.pack("<HH", 6, 6) + _pack_string("/tf") + _pack_string("cdr") + struct.pack("<I", 0)),
            _pack_record(0x04, struct.pack("<HH", 7, 7) + _pack_string("/rosout") + _pack_string("cdr") + struct.pack("<I", 0)),
        ]
        if include_pcd:
            schemas.append(_pack_record(0x03, struct.pack("<H", 8) + _pack_string("sensor_msgs/msg/PointCloud2") + _pack_string("ros2msg") + _pack_string("")))
            channels.append(_pack_record(0x04, struct.pack("<HH", 8, 8) + _pack_string("/points") + _pack_string("cdr") + struct.pack("<I", 0)))

        msgs = []
        for idx, ts in enumerate((1.0, 1.1, 1.2)):
            ns = int(ts * 1e9)
            msgs.append(_pack_record(0x05, struct.pack("<HIQQ", 1, idx, ns, ns) + _msg_odom(ts, 0.65)))
            msgs.append(_pack_record(0x05, struct.pack("<HIQQ", 2, idx, ns + 10_000_000, ns + 10_000_000) + _msg_scan(ts + 0.01, 1.9)))
            msgs.append(_pack_record(0x05, struct.pack("<HIQQ", 3, idx, ns + 20_000_000, ns + 20_000_000) + _msg_imu(ts + 0.02, 0.5, 0.2, 0.12)))
            msgs.append(_pack_record(0x05, struct.pack("<HIQQ", 4, idx, ns + 25_000_000, ns + 25_000_000) + b"\x00\x01\x00\x00\x00"))
        msgs.append(_pack_record(0x05, struct.pack("<HIQQ", 5, 0, 1_300_000_000, 1_300_000_000) + _msg_twist_be(0.45, 0.1)))
        msgs.append(_pack_record(0x05, struct.pack("<HIQQ", 6, 0, 1_310_000_000, 1_310_000_000) + b"\x00\x01\x00\x00\x00\x00\x00\x00"))
        msgs.append(_pack_record(0x05, struct.pack("<HIQQ", 7, 0, 1_320_000_000, 1_320_000_000) + b"\x00\x01\x00\x00\x00\x00\x00\x00"))
        if include_pcd:
            msgs.append(_pack_record(0x05, struct.pack("<HIQQ", 8, 0, 1_330_000_000, 1_330_000_000) + b"\x00\x01\x00\x00\xca\xfe"))

        inner = b"".join(schemas + channels + msgs)
        comp = _zstd_compress(inner)
        crc = zlib.crc32(inner) & 0xFFFFFFFF
        chunk = _pack_record(
            0x06,
            struct.pack("<QQQI", 1_000_000_000, 1_330_000_000, len(inner), crc)
            + _pack_string("zstd")
            + struct.pack("<Q", len(comp))
            + comp,
        )
        magic = b"\x89MCAP0\r\n"
        return magic + _pack_record(0x01, _pack_string("ros2") + _pack_string("test")) + chunk + _pack_record(0x0F, struct.pack("<I", 0)) + _pack_record(0x02, struct.pack("<QQI", 0, 0, 0)) + magic

    mcap_path = tmp_path / "ros2_zstd_tf.mcap"
    mcap_bytes = _build_mcap(include_pcd=False)
    mcap_path.write_bytes(mcap_bytes)

    # 1. Default strict Fail-Closed with undecoded /tf and /rosout + SARIF WF-DECODE-INTEGRITY
    rep_strict = audit_file(mcap_path)
    assert rep_strict.passed is False
    assert rep_strict.undecoded_message_count == 2
    assert any("/tf" in t for t in rep_strict.undecoded_topics)
    assert any("/rosout" in t for t in rep_strict.undecoded_topics)

    sarif_obj = render_sarif_report([rep_strict])
    rule_ids = [r["ruleId"] for r in sarif_obj["runs"][0]["results"]]
    assert "WF-DECODE-INTEGRITY" in rule_ids
    sarif_file = tmp_path / "strict.sarif"
    assert main(["audit", str(mcap_path), "--sarif", str(sarif_file), "--fail-on", "any-failure"]) == 2
    capsys.readouterr()
    assert main(["sarif-summary", str(sarif_file), "--fail-on", "error"]) == 2
    capsys.readouterr()

    # 2. Explicit opt-in --ignore-non-kinematic allows PASS with P06 (Imu) & P12 (Bool E-Stop) evaluated
    rep_optin = audit_file(mcap_path, allow_non_kinematic_topics=True)
    assert rep_optin.passed is True
    assert rep_optin.skipped_non_kinematic_count == 2
    assert rep_optin.undecoded_message_count == 0
    ax_map = {a.code: a for a in rep_optin.axioms}
    assert ax_map["P06"].status == "PASS"
    assert ax_map["P12"].status == "PASS"
    assert main(["audit", str(mcap_path), "--ignore-non-kinematic", "--fail-on", "any-failure"]) == 0
    capsys.readouterr()

    # 3. Unknown binary PointCloud2 still fails closed even with --ignore-non-kinematic
    pcd_path = tmp_path / "ros2_zstd_pcd.mcap"
    pcd_path.write_bytes(_build_mcap(include_pcd=True))
    rep_pcd = audit_file(pcd_path, allow_non_kinematic_topics=True)
    assert rep_pcd.passed is False
    assert rep_pcd.undecoded_message_count == 1
    assert any("/points" in t for t in rep_pcd.undecoded_topics)

    # 4. Bit-for-bit SHA-256 parity with browser TS parser
    node = shutil.which("node")
    if node:
        script = (
            "import assert from 'node:assert/strict';"
            "import fs from 'node:fs';"
            "import { auditFileBuffer, buildSarifJson } from './landing-page/app/audit/mcap-browser-parser.ts';"
            f"const raw = fs.readFileSync({json.dumps(str(mcap_path))});"
            "const buf = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength);"
            f"const s = await auditFileBuffer({json.dumps(mcap_path.name)}, buf, []);"
            f"assert.equal(s.passed, false);"
            f"assert.equal(s.reportSha256, {json.dumps(rep_strict.report_sha256)});"
            f"assert.deepEqual(s.undecodedTopics, {json.dumps(rep_strict.undecoded_topics)});"
            "const sarif = JSON.parse(buildSarifJson([s]));"
            "assert.ok(sarif.runs[0].results.some((r) => r.ruleId === 'WF-DECODE-INTEGRITY'));"
            f"const o = await auditFileBuffer({json.dumps(mcap_path.name)}, buf, [], undefined, {{ allowNonKinematicTopics: true }});"
            f"assert.equal(o.passed, true);"
            f"assert.equal(o.skippedNonKinematicCount, 2);"
            f"assert.equal(o.reportSha256, {json.dumps(rep_optin.report_sha256)});"
        )
        proc = subprocess.run(
            [node, "--experimental-strip-types", "--input-type=module", "-e", script],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"Browser parity mismatch:\n{proc.stderr}\n{proc.stdout}"


def test_sample_deliverable_html_cli_commands_execute_cleanly(tmp_path: Path, monkeypatch, capsys) -> None:
    import re
    import shlex

    sample_html = REPO_ROOT / "landing-page" / "public" / "sample-reports" / "robodojo-788k-sample-deliverable.html"
    assert sample_html.exists(), f"Missing sample deliverable HTML: {sample_html}"
    html_txt = sample_html.read_text(encoding="utf-8")
    pre_blocks = re.findall(r"<pre>([\s\S]*?)</pre>", html_txt)
    assert pre_blocks, "Expected at least one <pre> command block in sample deliverable HTML"

    cmds: list[list[str]] = []
    for block in pre_blocks:
        for line in block.splitlines():
            stripped = line.strip()
            if stripped.startswith("wflux "):
                tokens = shlex.split(stripped)
                cmds.append(tokens[1:])
    assert len(cmds) >= 3, f"Expected >= 3 wflux commands in sample deliverable HTML, got {cmds}"

    monkeypatch.chdir(tmp_path)
    (tmp_path / "baseline.mcap").write_bytes(REPO_MCAP.read_bytes())
    (tmp_path / "candidate_rollout.mcap").write_bytes(REPO_MCAP.read_bytes())
    assert main(["init-policy", "--profile", "iso15066", "--out", str(tmp_path / "worldflux.toml")]) == 0
    capsys.readouterr()

    for argv in cmds:
        rc = main(argv)
        capsys.readouterr()
        assert rc == 0, f"Command failed: wflux {' '.join(argv)} -> rc={rc}"

    assert (tmp_path / "ci_safety.sarif").exists()
    assert (tmp_path / "ci_diff.json").exists()


def test_topic_coverage_kinematics_and_parquet_parity(tmp_path: Path) -> None:
    import shutil
    import subprocess
    from worldflux_cli.reporter import render_sarif_report

    # 1. Verify bimanual 14-DoF kinematics (12 arm joints + 2 discrete grippers at dims 6 & 13)
    # plus 2 static duplicate frames & a high-jerk transition
    frames = []
    for i in range(10):
        gripper_l = 0.0 if i < 5 else 1.0
        gripper_r = -1.0 if i < 6 else 1.0
        if i in (7, 8):
            arm_val = 0.20  # duplicate hold
        elif i == 9:
            arm_val = 1.60  # sharp spike/jerk
        else:
            arm_val = round(0.05 * i, 4)
        action = [arm_val] * 6 + [gripper_l] + [arm_val] * 6 + [gripper_r]
        state = [round(arm_val * 0.9, 4)] * 14
        frames.append(
            {
                "episode_index": 0,
                "frame_index": i,
                "timestamp": round(i / 30.0, 6),
                "action": action,
                "observation.state": state,
            }
        )
    jsonl_path = tmp_path / "robodojo_bimanual.jsonl"
    jsonl_path.write_text("\n".join(json.dumps(f) for f in frames), encoding="utf-8")
    rep = audit_file(jsonl_path)
    kin = rep.lerobot_kinematics
    assert kin["present"] is True
    assert kin["continuous_dof"] == 12
    assert kin["gripper_dims"] == [6, 13]
    assert kin["p99_arm_jerk_rad_s3"] > 1000.0
    assert kin["duplicate_frame_pct"] > 0.0

    sarif = render_sarif_report([rep])
    assert sarif["runs"][0]["properties"]["topicCoverage"][0]["evaluatedTopics"] == ["/worldflux/hri_state"]

    # 2. Optional real Parquet roundtrip if pyarrow is available in test env
    try:
        import pyarrow as pa  # type: ignore[import-not-found]
        import pyarrow.parquet as pq  # type: ignore[import-not-found]

        table = pa.table(
            {
                "episode_index": [f["episode_index"] for f in frames],
                "frame_index": [f["frame_index"] for f in frames],
                "timestamp": [f["timestamp"] for f in frames],
                "action": [f["action"] for f in frames],
                "observation.state": [f["observation.state"] for f in frames],
            }
        )
        pq_path = tmp_path / "robodojo_bimanual.parquet"
        pq.write_table(table, pq_path)
        pq_rep = audit_file(pq_path)
        assert pq_rep.file_format == "LeRobot Parquet"
        assert pq_rep.frame_count == len(frames)
        assert pq_rep.lerobot_kinematics == kin
    except ImportError:
        pq_path = None

    node = shutil.which("node")
    if node:
        pq_check = ""
        if pq_path is not None:
            pq_check = (
                f"const pqRaw = fs.readFileSync({json.dumps(str(pq_path))});"
                "const pqBuf = pqRaw.buffer.slice(pqRaw.byteOffset, pqRaw.byteOffset + pqRaw.byteLength);"
                f"const pqTs = await auditFileBuffer('robodojo_bimanual.parquet', pqBuf, []);"
                f"assert.equal(pqTs.fileFormat, 'LeRobot Parquet');"
                f"assert.equal(pqTs.frameCount, {len(frames)});"
                f"assert.equal(pqTs.lerobotKinematics?.continuousDof, {kin['continuous_dof']});"
                f"assert.deepEqual(pqTs.lerobotKinematics?.gripperDims, {json.dumps(kin['gripper_dims'])});"
                f"assert.equal(pqTs.lerobotKinematics?.p99ArmJerkRadS3, {kin['p99_arm_jerk_rad_s3']});"
                f"assert.equal(pqTs.lerobotKinematics?.duplicateFramePct, {kin['duplicate_frame_pct']});"
                f"assert.equal(pqTs.reportSha256, {json.dumps(pq_rep.report_sha256)});"
            )
        script = (
            "import assert from 'node:assert/strict';"
            "import fs from 'node:fs';"
            "import { auditFileBuffer } from './landing-page/app/audit/mcap-browser-parser.ts';"
            f"const raw = fs.readFileSync({json.dumps(str(jsonl_path))});"
            "const buf = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength);"
            "const tsRep = await auditFileBuffer('robodojo_bimanual.jsonl', buf, []);"
            f"assert.equal(tsRep.lerobotKinematics?.continuousDof, {kin['continuous_dof']});"
            f"assert.deepEqual(tsRep.lerobotKinematics?.gripperDims, {json.dumps(kin['gripper_dims'])});"
            f"assert.equal(tsRep.lerobotKinematics?.p99ArmJerkRadS3, {kin['p99_arm_jerk_rad_s3']});"
            f"assert.equal(tsRep.lerobotKinematics?.duplicateFramePct, {kin['duplicate_frame_pct']});"
            f"assert.equal(tsRep.reportSha256, {json.dumps(rep.report_sha256)});"
            + pq_check
        )
        proc = subprocess.run(
            [node, "--experimental-strip-types", "--input-type=module", "-e", script],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"Kinematics/Parquet browser parity mismatch:\n{proc.stderr}\n{proc.stdout}"


def test_zstd_rejects_empty_and_trailing_bytes() -> None:
    import pytest
    from worldflux_cli.mcap_parser import _decompress_chunk

    with pytest.raises(ValueError, match="empty"):
        _decompress_chunk("zstd", b"")

    sample = b'{"ego_speed_mps": 0.5, "nearest_human_dist_m": 1.8}' * 10
    try:
        import zstandard  # type: ignore[import-not-found]

        comp = zstandard.ZstdCompressor().compress(sample)
    except ImportError:
        from compression import zstd as std_zstd  # type: ignore[import-not-found]

        comp = std_zstd.compress(sample)

    assert _decompress_chunk("zstd", comp) == sample
    with pytest.raises(ValueError, match="trailing|failed"):
        _decompress_chunk("zstd", comp + b"TRAILING_GARBAGE")


def test_verify_and_harden_plan_ignore_non_kinematic(tmp_path: Path, capsys) -> None:
    import base64
    import struct

    def _pstr(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<I", len(b)) + b

    def _rec(op: int, body: bytes) -> bytes:
        return struct.pack("<BQ", op, len(body)) + body

    s_odom = _rec(0x03, struct.pack("<H", 1) + _pstr("nav_msgs/msg/Odometry") + _pstr("json") + _pstr(""))
    s_tf = _rec(0x03, struct.pack("<H", 2) + _pstr("tf2_msgs/msg/TFMessage") + _pstr("ros2msg") + _pstr(""))
    c_odom = _rec(0x04, struct.pack("<HH", 1, 1) + _pstr("/odom") + _pstr("json") + struct.pack("<I", 0))
    c_tf = _rec(0x04, struct.pack("<HH", 2, 2) + _pstr("/tf") + _pstr("cdr") + struct.pack("<I", 0))
    m_odom = _rec(0x05, struct.pack("<HIQQ", 1, 0, 100_000_000, 100_000_000) + b'{"ego_speed_mps":0.5,"nearest_human_dist_m":1.8}')
    m_tf = _rec(0x05, struct.pack("<HIQQ", 2, 0, 110_000_000, 110_000_000) + b"\x00\x01\x00\x00\x00\x00\x00\x00")
    mcap_path = tmp_path / "odom_tf.mcap"
    mcap_path.write_bytes(_mcap_file(s_odom + s_tf + c_odom + c_tf + m_odom + m_tf))

    optin_rep = audit_file(mcap_path, allow_non_kinematic_topics=True)
    assert optin_rep.skipped_non_kinematic_count == 1
    assert main(["verify", str(mcap_path), "--receipt", optin_rep.report_sha256, "--ignore-non-kinematic"]) == 0
    v_out = json.loads(capsys.readouterr().out)
    assert v_out["matched"] is True
    assert v_out["ignore_non_kinematic"] is True

    token_obj = {
        "v": 1,
        "fileName": mcap_path.name,
        "reportSha256": optin_rep.report_sha256,
        "perturbations": [],
        "ignoreNonKinematic": True,
        "skippedNonKinematicCount": 1,
    }
    tok = "wf1." + base64.urlsafe_b64encode(json.dumps(token_obj).encode("utf-8")).decode("ascii").rstrip("=")
    assert main(["verify", str(mcap_path), "--receipt", f"#receipt={tok}"]) == 0
    v_tok = json.loads(capsys.readouterr().out)
    assert v_tok["matched"] is True
    assert v_tok["ignore_non_kinematic"] is True

    assert main(["harden-plan", str(mcap_path), "--ignore-non-kinematic", "--format", "json"]) == 0
    hp = json.loads(capsys.readouterr().out)
    assert all("--ignore-non-kinematic" in row["verify_command"] for row in hp["all_regimes"])


def test_ci_gate_cli_symmetry_and_github_action_yml(tmp_path: Path, monkeypatch, capsys) -> None:
    hard = tmp_path / "hard.jsonl"
    unsafe = tmp_path / "unsafe.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    assert main(["sample", "--preset", "sunset-glare", "--out", str(unsafe)]) == 0
    capsys.readouterr()

    gh_sum = tmp_path / "gh_summary.md"
    gh_out = tmp_path / "gh_output.txt"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(gh_sum))
    monkeypatch.setenv("GITHUB_OUTPUT", str(gh_out))

    assert main(["diff", str(hard), str(unsafe), "--perturb", "sun-glare", "--fail-on", "regression", "--github-summary"]) == 2
    capsys.readouterr()
    assert "WorldFlux PR Safety Diff" in gh_sum.read_text(encoding="utf-8")
    out_txt = gh_out.read_text(encoding="utf-8")
    assert "passed=false" in out_txt
    assert "verdict=REGRESSION_DETECTED" in out_txt

    gh_out.write_text("", encoding="utf-8")
    assert main(["batch", str(hard), "--github-summary", "--fail-on", "any-failure"]) == 0
    capsys.readouterr()
    assert "passed=true" in gh_out.read_text(encoding="utf-8")

    gate_html = tmp_path / "gate.html"
    gate_json = tmp_path / "gate.json"
    gate_fixes = tmp_path / "gate_fixes.jsonl"
    gh_out.write_text("", encoding="utf-8")
    rc_gate = main([
        "gate",
        str(hard),
        "--report",
        str(gate_html),
        "--json",
        str(gate_json),
        "--export-fixes",
        str(gate_fixes),
        "--github-summary",
    ])
    assert rc_gate == 0
    capsys.readouterr()
    assert gate_html.exists()
    assert gate_json.exists()
    assert gate_fixes.exists()
    assert "verdict=RELEASE_APPROVED" in gh_out.read_text(encoding="utf-8")

    gh_out.write_text("", encoding="utf-8")
    assert main(["mod-gate", str(hard), str(hard), "--ignore-non-kinematic", "--github-summary", "--format", "json"]) == 0
    capsys.readouterr()
    assert "verdict=NON_SUBSTANTIAL_WITHIN_ENVELOPE" in gh_out.read_text(encoding="utf-8")

    # Even without --github-summary, GITHUB_OUTPUT receives structured outputs with LF newlines
    gh_out.write_text("", encoding="utf-8")
    gh_sum.write_text("", encoding="utf-8")
    assert main(["diff", str(hard), str(hard), "--format", "json"]) == 0
    capsys.readouterr()
    assert gh_sum.read_text(encoding="utf-8") == ""
    diff_out_raw = gh_out.read_bytes()
    assert b"\r" not in diff_out_raw
    assert b"passed=true\n" in diff_out_raw
    assert b"verdict=CLEAN\n" in diff_out_raw

    onnx_path = REPO_ROOT / "landing-page" / "public" / "samples" / "worldflux_neural_prm_dpo_v2.onnx"
    if onnx_path.exists():
        onnx_json = tmp_path / "onnx_budget.json"
        gh_out.write_text("", encoding="utf-8")
        assert main(["check-onnx-budget", str(onnx_path), "--json", str(onnx_json), "--github-summary"]) == 0
        capsys.readouterr()
        assert onnx_json.exists()
        assert "report_sha256=" in gh_out.read_text(encoding="utf-8")

    action_yml = REPO_ROOT / "integrations" / "github-safety-action" / "action.yml"
    yml_text = action_yml.read_text(encoding="utf-8")
    assert "worldflux test --suite" not in yml_text
    assert "worldflux-cli>=3.0.0,<4.0.0" in yml_text
    for expected_key in (
        "branding:",
        "mode:",
        "baseline:",
        "candidate:",
        "inputs-path:",
        "ignore-non-kinematic:",
        "sarif-path:",
        "report-path:",
        "json-path:",
        "junit-path:",
        "github-summary:",
        "verdict:",
        "wflux audit",
        "wflux diff",
        "wflux batch",
        "wflux gate",
        "wflux mod-gate",
        "wflux check-onnx-budget",
        "wflux curate",
        "wflux chunk-audit",
        "wflux sim-check",
    ):
        assert expected_key in yml_text, f"Missing {expected_key!r} in action.yml"


def test_round2_p0_fixes_scaffolds_multiframe_zstd_parquet_and_verify_cmds(tmp_path: Path, capsys) -> None:
    import pytest
    import struct
    from worldflux_cli import __version__
    from worldflux_cli.mcap_parser import _decompress_chunk, parse_container_bytes

    # 1. client-deliverable default text format must NOT KeyError on out_dir
    hard = tmp_path / "hard.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    capsys.readouterr()
    cd_dir = tmp_path / "client_pack"
    assert main(["client-deliverable", str(hard), "--company", "Acme Robotics", "--profile", "warehouse-amr", "--ignore-non-kinematic", "--out-dir", str(cd_dir)]) == 0
    cd_out = capsys.readouterr().out
    assert "Dir:" in cd_out
    exec_md = (cd_dir / "01_EXECUTIVE_SUMMARY.md").read_text(encoding="utf-8")
    assert "--profile warehouse-amr --ignore-non-kinematic" in exec_md

    # 2. init-gitlab & init-action render dynamic __version__ + --profile + --ignore-non-kinematic
    gl_out = tmp_path / ".gitlab-ci.yml"
    assert main(["init-gitlab", "--profile", "warehouse-amr", "--ignore-non-kinematic", "--output", str(gl_out)]) == 0
    capsys.readouterr()
    gl_txt = gl_out.read_text(encoding="utf-8")
    assert "{__version__}" not in gl_txt
    assert f"worldflux-cli>={__version__}" in gl_txt
    assert "--profile warehouse-amr --ignore-non-kinematic" in gl_txt

    gh_out = tmp_path / "safety.yml"
    assert main(["init-action", "--profile", "warehouse-amr", "--ignore-non-kinematic", "--output", str(gh_out)]) == 0
    capsys.readouterr()
    gh_txt = gh_out.read_text(encoding="utf-8")
    assert "worldflux/safety-gate-action@5701c4a643c3e666e64521eb83d9224ca05ffa4d" in gh_txt
    assert "profile: warehouse-amr" in gh_txt
    assert "ignore-non-kinematic: 'true'" in gh_txt

    # 3. Multi-frame Zstd chunk decompression succeeds across Python <3.14 & 3.14+
    sample_a = b'{"ego_speed_mps": 0.4}'
    sample_b = b'{"nearest_human_dist_m": 1.9}'
    try:
        import zstandard  # type: ignore[import-not-found]

        cctx = zstandard.ZstdCompressor()
        multi_zstd = cctx.compress(sample_a) + cctx.compress(sample_b)
    except ImportError:
        from compression import zstd as std_zstd  # type: ignore[import-not-found]

        multi_zstd = std_zstd.compress(sample_a) + std_zstd.compress(sample_b)
    assert _decompress_chunk("zstd", multi_zstd) == sample_a + sample_b

    # 4. Truncated Parquet header without trailing PAR1 magic must raise explicit ValueError
    with pytest.raises(ValueError, match="Parquet trailer magic"):
        parse_container_bytes(b"PAR1\x00\x00\x00\x00XXXX")

    # 5. Unified _build_verify_cmd & --ignore-non-kinematic on pr-comment, cert-card, summary-md, badge
    def _pstr(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<I", len(b)) + b

    def _rec(op: int, body: bytes) -> bytes:
        return struct.pack("<BQ", op, len(body)) + body

    s_odom = _rec(0x03, struct.pack("<H", 1) + _pstr("nav_msgs/msg/Odometry") + _pstr("json") + _pstr(""))
    s_tf = _rec(0x03, struct.pack("<H", 2) + _pstr("tf2_msgs/msg/TFMessage") + _pstr("ros2msg") + _pstr(""))
    c_odom = _rec(0x04, struct.pack("<HH", 1, 1) + _pstr("/odom") + _pstr("json") + struct.pack("<I", 0))
    c_tf = _rec(0x04, struct.pack("<HH", 2, 2) + _pstr("/tf") + _pstr("cdr") + struct.pack("<I", 0))
    m_odom = _rec(0x05, struct.pack("<HIQQ", 1, 0, 100_000_000, 100_000_000) + b'{"ego_speed_mps":0.5,"nearest_human_dist_m":1.8}')
    m_tf = _rec(0x05, struct.pack("<HIQQ", 2, 0, 110_000_000, 110_000_000) + b"\x00\x01\x00\x00\x00\x00\x00\x00")
    nk_mcap = tmp_path / "with tf.mcap"
    nk_mcap.write_bytes(_mcap_file(s_odom + s_tf + c_odom + c_tf + m_odom + m_tf))

    assert main(["pr-comment", str(nk_mcap), str(nk_mcap), "--profile", "warehouse-amr", "--ignore-non-kinematic"]) == 0
    prc_md = capsys.readouterr().out
    assert "--profile warehouse-amr" in prc_md
    assert "--ignore-non-kinematic" in prc_md
    assert "'with tf.mcap'" in prc_md

    assert main(["cert-card", str(nk_mcap), "--profile", "warehouse-amr", "--ignore-non-kinematic"]) == 0
    card_md = capsys.readouterr().out
    assert "--profile warehouse-amr" in card_md
    assert "--ignore-non-kinematic" in card_md

    assert main(["summary-md", str(nk_mcap), "--profile", "warehouse-amr", "--ignore-non-kinematic"]) == 0
    sum_md = capsys.readouterr().out
    assert "--profile warehouse-amr" in sum_md
    assert "--ignore-non-kinematic" in sum_md
    assert "'with tf.mcap'" in sum_md

    svg_out = tmp_path / "badge.svg"
    assert main(["badge", str(nk_mcap), "--ignore-non-kinematic", "--out", str(svg_out)]) == 0
    capsys.readouterr()
    assert "PASS" in svg_out.read_text(encoding="utf-8")

    # 6. Action YAML check includes new gate / mod-gate / install-parquet inputs & bash -n check
    action_yml = REPO_ROOT / "integrations" / "github-safety-action" / "action.yml"
    yml_txt = action_yml.read_text(encoding="utf-8")
    for k in ("policy-base:", "policy-cand:", "min-evaluated:", "candidate-mass-kg:", "self-evolving-ml:", "unforeseen:", "baseline-onnx:", "candidate-onnx:", "install-parquet:"):
        assert k in yml_txt, f"Missing {k!r} in action.yml"


def test_pstack_round1_evaluator_nan_toml_reverse_lerobot_batch_diff(tmp_path: Path) -> None:
    import json
    import pytest
    from worldflux_cli.evaluator import (
        POLICY_PROFILES,
        audit_batch_files,
        audit_bytes,
        audit_with_counterfactuals,
        diff_reports,
        load_policy_toml,
    )

    # 1. Scalar NaN / Inf in telemetry MUST fail closed
    nan_log = (
        b'{"tick":0,"navigation":{"ego_speed_mps":0.5,"nearest_human_dist_m":2.0},"contacts":{"collision":false}}\n'
        b'{"tick":1,"navigation":{"ego_speed_mps":NaN,"nearest_human_dist_m":2.0},"dynamics":{"zmp_x_m":Infinity},"contacts":{"collision":false}}\n'
    )
    nan_rep = audit_bytes("nan_scalar.jsonl", nan_log)
    assert nan_rep.passed is False
    assert any("non-finite" in w.lower() for w in nan_rep.warnings)

    # 2. load_policy_toml rejects NaN/Inf, unknown base_profile, and non-dict tables
    bad_nan_toml = tmp_path / "nan.toml"
    bad_nan_toml.write_text('[policy]\nglare_speed_mps = nan\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid policy threshold"):
        load_policy_toml(bad_nan_toml)

    bad_prof_toml = tmp_path / "prof.toml"
    bad_prof_toml.write_text('[policy]\nbase_profile = "hospital_sidewalk"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported base_profile"):
        load_policy_toml(bad_prof_toml)

    bad_tbl_toml = tmp_path / "tbl.toml"
    bad_tbl_toml.write_text('policy = "not-a-table"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid TOML policy structure"):
        load_policy_toml(bad_tbl_toml)

    # 3. Reverse negative speed (-2.0 m/s) cannot bypass glare/blind-corner/corridor gates or wet-floor counterfactual
    rev_log = (
        b'{"tick":0,"navigation":{"ego_speed_mps":0.4,"nearest_human_dist_m":2.2},"sensor_state":{"rgb_glare_active":false},"contacts":{"collision":false}}\n'
        b'{"tick":1,"navigation":{"ego_speed_mps":-2.0,"nearest_human_dist_m":1.2},"sensor_state":{"rgb_glare_active":true},"contacts":{"collision":false}}\n'
    )
    rev_rep = audit_bytes("reverse.jsonl", rev_log)
    assert rev_rep.passed is False
    assert rev_rep.max_speed_mps == 2.0
    assert "P09" in rev_rep.failed_axioms
    assert "P10" in rev_rep.failed_axioms

    # stale-lag + wet-floor ordering: frame 0 @ 1.8 m/s lags into stopped frame 1
    lag_log = (
        b'{"tick":0,"navigation":{"ego_speed_mps":1.8,"nearest_human_dist_m":1.3},"contacts":{"collision":false}}\n'
        b'{"tick":1,"navigation":{"ego_speed_mps":0.0,"nearest_human_dist_m":1.3},"contacts":{"collision":false}}\n'
    )
    cf = audit_with_counterfactuals(
        "lag.jsonl",
        lag_log,
        ["stale-lag", "wet-floor"],
        policy=POLICY_PROFILES["iso15066"],
    )
    assert cf.perturbed.min_clearance_m < 0.7

    # 4. LeRobot duplicate timestamp hides spike no longer & micro-dt does not produce Inf jerk
    dup_ts_rows = [
        {"episode_index": 0, "frame_index": 0, "timestamp": 0.10, "action": [0.0, 0.0, 0.0], "observation.state": [0.0, 0.0, 0.0]},
        {"episode_index": 0, "frame_index": 1, "timestamp": 0.10, "action": [10.0, 0.0, 0.0], "observation.state": [0.1, 0.0, 0.0]},
        {"episode_index": 0, "frame_index": 2, "timestamp": 0.100000001, "action": [10.1, 0.0, 0.0], "observation.state": [0.2, 0.0, 0.0]},
        {"episode_index": 0, "frame_index": 3, "timestamp": 0.100000002, "action": [10.2, 0.0, 0.0], "observation.state": [0.3, 0.0, 0.0]},
    ]
    dup_rep = audit_bytes(
        "dup_ts.jsonl",
        ("\n".join(json.dumps(r) for r in dup_ts_rows)).encode("utf-8"),
    )
    assert dup_rep.passed is False
    assert "P06" in dup_rep.failed_axioms
    assert dup_rep.lerobot_kinematics["spike_count"] >= 1

    # 5. Batch worst_clearance_m ignores P01=NOT_EVALUATED arm files
    arm_p = tmp_path / "arm.jsonl"
    arm_p.write_text(
        "\n".join(
            json.dumps({"episode_index": 0, "frame_index": i, "timestamp": round(i * 0.033, 4), "action": [0.01 * i, 0.0, 0.0], "observation.state": [0.01 * i, 0.0, 0.0]})
            for i in range(6)
        ) + "\n",
        encoding="utf-8",
    )
    nav_p = tmp_path / "nav.jsonl"
    nav_p.write_text(
        '{"tick":0,"navigation":{"ego_speed_mps":0.4,"nearest_human_dist_m":2.1},"contacts":{"collision":false}}\n',
        encoding="utf-8",
    )
    batch = audit_batch_files([arm_p, nav_p])
    assert batch.worst_clearance_m == 2.1

    # 6. diff_reports flags truncated candidate even when baseline also failed
    base_fail = audit_bytes("b.jsonl", rev_log)
    trunc_rep = audit_bytes("c.jsonl", lag_log)
    from dataclasses import replace as _replace
    trunc_cand = _replace(trunc_rep, warnings=["Input frames truncated after 250000 frames."])
    d = diff_reports(base_fail, trunc_cand)
    assert d.regression_detected is True


def test_pstack_round2_mcap_cdr_nan_merge_bom_space_sarif_and_non_kinematic_json(tmp_path: Path) -> None:
    import struct
    from worldflux_cli.evaluator import audit_bytes
    from worldflux_cli.mcap_parser import parse_container_bytes
    from worldflux_cli.reporter import render_sarif_report

    # 1. Leading whitespace + BOM before observation.images must still strip key
    pii_literal = ' {" \ufeffobservation.images.cam_high": [12, 34], "navigation": {"ego_speed_mps": 0.4, "nearest_human_dist_m": 2.0}}'.lstrip().encode("utf-8")
    cont_pii = parse_container_bytes(pii_literal)
    assert cont_pii.stripped_biometric_count >= 1
    assert not any("cam_high" in k for fr in cont_pii.clean_frames for k in fr)

    # 2. ROS 2 CDR 50ms bucket merge MUST preserve NaN regardless of message order & fail closed + SARIF
    def _pstr(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<I", len(b)) + b

    def _rec(op: int, body: bytes) -> bytes:
        return struct.pack("<BQ", op, len(body)) + body

    cdr_hdr = b"\x00\x01\x00\x00"
    twist_good = cdr_hdr + struct.pack("<6d", 0.5, 0.0, 0.0, 0.0, 0.0, 0.0)
    twist_nan = cdr_hdr + struct.pack("<6d", float("nan"), 0.0, 0.0, 0.0, 0.0, 0.0)
    s_tw = _rec(0x03, struct.pack("<H", 1) + _pstr("geometry_msgs/msg/Twist") + _pstr("ros2msg") + _pstr(""))
    s_cam = _rec(0x03, struct.pack("<H", 2) + _pstr("sensor_msgs/msg/CameraInfo") + _pstr("ros2msg") + _pstr(""))
    c_tw = _rec(0x04, struct.pack("<HH", 1, 1) + _pstr("/cmd_vel") + _pstr("cdr") + struct.pack("<I", 0))
    c_cam_json = _rec(0x04, struct.pack("<HH", 2, 2) + _pstr("/camera_info") + _pstr("json") + struct.pack("<I", 0))
    m_good = _rec(0x05, struct.pack("<HIQQ", 1, 0, 1_000_000_000, 1_000_000_000) + twist_good)
    m_nan = _rec(0x05, struct.pack("<HIQQ", 1, 1, 1_010_000_000, 1_010_000_000) + twist_nan)
    m_cam_json = _rec(0x05, struct.pack("<HIQQ", 2, 0, 1_020_000_000, 1_020_000_000) + b'{"width":640,"height":480}')
    mcap_nan_after = _mcap_file(s_tw + c_tw + m_good + m_nan)
    rep_after = audit_bytes("nan_after.mcap", mcap_nan_after)
    assert rep_after.passed is False
    assert any("non-finite" in w.lower() for w in rep_after.warnings)

    # SARIF WF-DECODE-INTEGRITY triggers when axioms pass/not-eval yet non-finite forced fail
    sarif = render_sarif_report([rep_after])
    rule_ids = [r["ruleId"] for r in sarif["runs"][0]["results"]]
    assert "WF-DECODE-INTEGRITY" in rule_ids

    # 3. Non-kinematic schema encoded as JSON honors allow_non_kinematic_topics=True
    mcap_nk_json = _mcap_file(s_tw + s_cam + c_tw + c_cam_json + m_good + m_cam_json)
    cont_nk = parse_container_bytes(mcap_nk_json, allow_non_kinematic_topics=True)
    assert cont_nk.skipped_non_kinematic_count == 1
    assert len(cont_nk.clean_frames) == 1


def test_pstack_round3_onnx_external_data_nan_overflow_sparse_and_budget_gates(tmp_path: Path, capsys) -> None:
    import json
    import pytest
    import struct
    from worldflux_cli.onnx_inspector import inspect_onnx_bytes, inspect_onnx_file

    def _varint(n: int) -> bytes:
        out = bytearray()
        while True:
            b = n & 0x7F
            n >>= 7
            if n:
                out.append(b | 0x80)
            else:
                out.append(b)
                return bytes(out)

    def _pb_ld(fn: int, data: bytes) -> bytes:
        return _varint((fn << 3) | 2) + _varint(len(data)) + data

    def _pb_v(fn: int, v: int) -> bytes:
        return _varint((fn << 3) | 0) + _varint(v)

    def _pb_f32_fixed(fn: int, val_bytes: bytes) -> bytes:
        return _varint((fn << 3) | 5) + val_bytes

    def _wrap(graph_inner: bytes, extra_model: bytes = b"") -> bytes:
        return _pb_v(1, 9) + _pb_ld(7, graph_inner) + extra_model

    node = _pb_ld(4, b"MatMul")

    # 1. Fixed-width wire_type=5 unknown field on ModelProto hashes deterministically & data_type >= 2^32 does not crash
    t_huge_dt = _pb_ld(1, _varint(2)) + _pb_v(2, (1 << 32) + 1)
    m_fixed = _wrap(_pb_ld(1, node) + _pb_ld(5, t_huge_dt), _pb_f32_fixed(99, b"\x01\x02\x03\x04"))
    r1 = inspect_onnx_bytes("f.onnx", m_fixed)
    r2 = inspect_onnx_bytes("f.onnx", m_fixed)
    assert r1.weights_sha256 == r2.weights_sha256

    # 2. Extreme dim product > 2^53 rejects with ValueError instead of OverflowError
    big_dims = b"".join(_pb_v(1, 10**9) for _ in range(4))
    t_ov = big_dims + _pb_v(2, 1)
    with pytest.raises(ValueError, match="safe integer"):
        inspect_onnx_bytes("ov.onnx", _wrap(_pb_ld(1, node) + _pb_ld(5, t_ov)))

    # 3. Unaligned 5-byte float32 raw_data (1 NaN + 1 stray byte) + sparse_initializer NaN are caught
    t_unaligned = _pb_v(1, 1) + _pb_v(2, 1) + _pb_ld(9, b"\x00\x00\xc0\x7f\x99")
    sparse_vals = _pb_v(1, 1) + _pb_v(2, 1) + _pb_ld(9, struct.pack("<f", float("nan")))
    sparse_proto = _pb_ld(1, sparse_vals)
    r_un_sp = inspect_onnx_bytes("unsp.onnx", _wrap(_pb_ld(1, node) + _pb_ld(5, t_unaligned) + _pb_ld(15, sparse_proto)))
    assert r_un_sp.nan_inf_weight_count >= 2
    assert r_un_sp.parameter_count >= 2

    # 4. External weight file verification: sibling .data NaN/tamper/missing detection
    ext_file = tmp_path / "weights.data"
    ext_file.write_bytes(struct.pack("<2f", 0.5, float("nan")))
    kv_loc = _pb_ld(1, b"location") + _pb_ld(2, b"weights.data")
    t_ext = _pb_v(1, 2) + _pb_v(2, 1) + _pb_ld(13, kv_loc) + _pb_v(14, 1)
    onnx_ext_p = tmp_path / "ext_model.onnx"
    onnx_ext_p.write_bytes(_wrap(_pb_ld(1, node) + _pb_ld(5, t_ext)))
    rep_ext = inspect_onnx_file(onnx_ext_p)
    assert rep_ext.has_external_data is True
    assert rep_ext.external_data_verified is True
    assert rep_ext.external_data_missing is False
    assert rep_ext.nan_inf_weight_count == 1
    assert main(["inspect-onnx", str(onnx_ext_p), "--fail-on", "nan-weights"]) == 2
    capsys.readouterr()

    # Budget check fails closed on NaN weights even when tiny
    assert main(["check-onnx-budget", str(onnx_ext_p), "--hardware", "thor-humanoid", "--hz", "200", "--fail-on", "over-budget"]) == 2
    budget_out = json.loads(capsys.readouterr().out)
    assert budget_out["within_budget"] is False
    assert budget_out["integrity_ok"] is False

    # Missing/traversal external path triggers external_data_missing
    kv_trav = _pb_ld(1, b"location") + _pb_ld(2, b"../secret.bin")
    t_trav = _pb_v(1, 2) + _pb_v(2, 1) + _pb_ld(13, kv_trav) + _pb_v(14, 1)
    trav_p = tmp_path / "trav.onnx"
    trav_p.write_bytes(_wrap(_pb_ld(1, node) + _pb_ld(5, t_trav)))
    rep_trav = inspect_onnx_file(trav_p)
    assert rep_trav.external_data_missing is True
    assert rep_trav.external_data_verified is False


def test_pstack_round4_verify_pack_symlink_attest_signing_and_compliance_packs(tmp_path: Path, capsys) -> None:
    import json
    import pytest
    from worldflux_cli.mod_gate import compute_iso15066_biomechanics, detect_silent_failures
    from worldflux_cli.evaluator import POLICY_PROFILES, audit_bytes

    hard = tmp_path / "hard.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    capsys.readouterr()

    # 1. verify-pack & sbom & attest reject symlinks inside bundle_dir
    fleet = tmp_path / "fleet"
    fleet.mkdir()
    (fleet / "h.jsonl").write_bytes(hard.read_bytes())
    pack_dir = tmp_path / "pack"
    assert main(["compliance-pack", str(fleet), "--out-dir", str(pack_dir)]) == 0
    capsys.readouterr()
    stmt_p = tmp_path / "stmt.intoto.json"
    assert main(["attest", str(pack_dir), "--out", str(stmt_p)]) == 0
    capsys.readouterr()
    assert main(["verify-attest", str(stmt_p), str(pack_dir)]) == 0
    assert json.loads(capsys.readouterr().out)["verified"] is True

    # Non-dict digest & tampered predicate fail verify-attest cleanly (no AttributeError)
    bad_stmt = json.loads(stmt_p.read_text(encoding="utf-8"))
    bad_stmt["subject"][0]["digest"] = "not-a-dict"
    bad_stmt_p = tmp_path / "bad_stmt.json"
    bad_stmt_p.write_text(json.dumps(bad_stmt), encoding="utf-8")
    assert main(["verify-attest", str(bad_stmt_p), str(pack_dir)]) == 2
    assert json.loads(capsys.readouterr().out)["verified"] is False

    pred_stmt = json.loads(stmt_p.read_text(encoding="utf-8"))
    pred_stmt["predicate"]["fleet_pass_rate_pct"] = 999
    pred_stmt_p = tmp_path / "pred_stmt.json"
    pred_stmt_p.write_text(json.dumps(pred_stmt), encoding="utf-8")
    assert main(["verify-attest", str(pred_stmt_p), str(pack_dir)]) == 2
    assert json.loads(capsys.readouterr().out)["verified"] is False

    # Symlink planted inside bundle_dir causes verify-pack and sbom to fail
    evil_sym = pack_dir / "evil_link.txt"
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    try:
        evil_sym.symlink_to(outside)
    except OSError:
        evil_sym = None
    if evil_sym is not None:
        assert main(["verify-pack", str(pack_dir)]) == 2
        vp_out = json.loads(capsys.readouterr().out)
        assert any("symlink_rejected" in x for x in vp_out["unlisted_files"])
        assert main(["sbom", str(pack_dir)]) == 2
        capsys.readouterr()
        evil_sym.unlink()

    # 2. Long DER ASN.1 key blocked in hmac-sha256 & non-Ed25519 PEM blocked in ed25519 verify-sig
    rsa_like_der = tmp_path / "rsa_der.key"
    body_290 = b"\x00" * 290
    rsa_like_der.write_bytes(b"\x30\x82\x01\x22" + body_290)  # 4 + 290 = 294 bytes DER SEQUENCE
    assert main(["sign", str(hard), "--key-file", str(rsa_like_der), "--algorithm", "hmac-sha256"]) == 2
    capsys.readouterr()

    fake_rsa_pem = tmp_path / "rsa_pub.pem"
    import base64
    fake_rsa_pem.write_text(
        "-----BEGIN PUBLIC KEY-----\n" + base64.b64encode(b"\x30\x2a" + b"\x00" * 42).decode("ascii") + "\n-----END PUBLIC KEY-----\n",
        encoding="utf-8",
    )
    fake_sig = tmp_path / "fake.sig.json"
    fake_sig.write_text(json.dumps({
        "schema": "worldflux-sig-v1",
        "algorithm": "ed25519",
        "target_name": hard.name,
        "target_sha256": "0" * 64,
        "signature": "AAAA",
    }), encoding="utf-8")
    assert main(["verify-sig", str(hard), str(fake_sig), "--key-file", str(fake_rsa_pem), "--algorithm", "ed25519"]) == 2
    vs_out = json.loads(capsys.readouterr().out)
    assert "Ed25519 SPKI" in vs_out.get("error", "")

    # 3. fda-pccp-pack repro verify preserves hospital-sidewalk & ss-624 has frontmatter + repro verify + JSON out
    assert main(["fda-pccp-pack", str(hard), "--format", "json"]) == 2
    fda_out = json.loads(capsys.readouterr().out)
    assert fda_out["policy"] == "hospital-sidewalk"
    assert "--profile hospital-sidewalk" in fda_out["markdown"]
    assert main(["fda-pccp-pack", str(hard), "--profile", "warehouse-amr", "--format", "json"]) == 0
    capsys.readouterr()

    ss_json_p = tmp_path / "ss.json"
    assert main(["ss-624", str(hard), "--ignore-non-kinematic", "--format", "json", "--out", str(ss_json_p)]) == 0
    capsys.readouterr()
    ss_doc = json.loads(ss_json_p.read_text(encoding="utf-8"))
    assert ss_doc["markdown"].startswith("---\n")
    assert "worldflux verify" in ss_doc["markdown"]
    assert "--ignore-non-kinematic" in ss_doc["markdown"]

    # 4. Biomechanics honors explicit 75000 N/m on chest_trunk & detects NaN; silent_failures scales ms epochs
    bio_chest = compute_iso15066_biomechanics(mass_kg=50.0, speed_mps=1.0, body_region="chest_trunk")
    bio_explicit = compute_iso15066_biomechanics(
        mass_kg=50.0, speed_mps=1.0, body_region="chest_trunk", effective_spring_n_per_m=75_000.0
    )
    assert bio_explicit["transient_contact_force_n"] > bio_chest["transient_contact_force_n"]
    with pytest.raises(ValueError, match="finite"):
        compute_iso15066_biomechanics(mass_kg=float("nan"), speed_mps=1.0)

    ms_rows = [
        {"timestamp": 1700000000000, "navigation": {"ego_speed_mps": 0.2, "nearest_human_dist_m": 2.5}, "contacts": {"collision": False}},
        {"timestamp": 1700000000100, "navigation": {"ego_speed_mps": 2.0, "nearest_human_dist_m": 2.5}, "contacts": {"collision": False}},
    ]
    ms_bytes = ("\n".join(json.dumps(r) for r in ms_rows)).encode("utf-8")
    ms_rep = audit_bytes("ms.jsonl", ms_bytes, policy=POLICY_PROFILES["iso15066"])
    ms_silent = detect_silent_failures(ms_bytes, ms_rep, POLICY_PROFILES["iso15066"])
    assert any(f.code == "HIGH_CONFIDENCE_NEAR_MISS_OR_SPIKE" for f in ms_silent)


def test_pstack_round5_junit_fail_closed_csv_scaffolds_and_cli(tmp_path: Path, capsys) -> None:
    import xml.etree.ElementTree as ET
    import pytest
    from worldflux_cli.evaluator import audit_bytes
    from worldflux_cli.reporter import _csv_safe_cell, render_github_markdown, render_junit_xml

    # 1. render_junit_xml never reports failures="0" on fail-closed corrupt/incomplete log & strips invalid XML chars
    corrupt_rep = audit_bytes("bad\x00`<script>`name.jsonl", b'{"timestamp": 0.0, "ego_speed_mps": 0.1}\n{corrupt_json\n')
    assert not corrupt_rep.passed and corrupt_rep.failure_count == 0
    junit_xml = render_junit_xml([corrupt_rep])
    root = ET.fromstring(junit_xml)
    assert int(root.attrib["failures"]) >= 1
    assert "WF-DECODE-INTEGRITY" in junit_xml

    # 2. render_github_markdown escapes backticks/HTML and _csv_safe_cell prefixes leading newline formulas
    md_summary = render_github_markdown(corrupt_rep)
    assert "<script>" not in md_summary
    assert str(_csv_safe_cell("\n=1+1")).startswith("'")
    assert str(_csv_safe_cell(" \n=CMD()")).startswith("'")

    # 3. Scaffolds quote pip worldflux-cli>=..., precommit has require_serial, junit flags present
    bb = tmp_path / "bitbucket.yml"
    assert main(["init-bitbucket", "--output", str(bb)]) == 0
    bb_txt = bb.read_text(encoding="utf-8")
    assert "'worldflux-cli>=" in bb_txt
    assert "--junit ./worldflux-junit.xml" in bb_txt

    pc = tmp_path / ".pre-commit-config.yaml"
    assert main(["init-precommit", "--output", str(pc)]) == 0
    assert "require_serial: true" in pc.read_text(encoding="utf-8")

    # 4. audit-gate validates --min-evaluated range and paired --policy-base / --policy-cand
    hard = tmp_path / "hard.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    pol = tmp_path / "pol.toml"
    assert main(["init-policy", "--out", str(pol)]) == 0
    capsys.readouterr()
    with pytest.raises(ValueError, match="Between|between 1 and 12"):
        main(["audit-gate", str(hard), "--min-evaluated", "0"])
    with pytest.raises(ValueError, match="Both --policy-base"):
        main(["audit-gate", str(hard), "--policy-base", str(pol)])


def test_pstack_round14_security_hardening(tmp_path: Path, capsys) -> None:
    try:
        import tomllib
    except ModuleNotFoundError:
        import tomli as tomllib  # type: ignore[import-not-found]
    from types import SimpleNamespace
    from worldflux_cli.cli import _looks_like_asymmetric_key
    from worldflux_cli.compliance_packs import _finalize_pack_md
    from worldflux_cli.evaluator import POLICY_PROFILES, SafetyPolicy, audit_bytes
    from worldflux_cli.scaffolds import _render_policy_toml

    # 1. _looks_like_asymmetric_key rejects OpenSSH, JWK, whitespace-padded DER, and multi-PEM is rejected
    assert _looks_like_asymmetric_key(b"ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAI test@host")
    assert _looks_like_asymmetric_key(b'{"kty":"OKP","crv":"Ed25519","x":"11qYAYKxCrfVS_7TyWQHOg7hcvPapiMlrwIaaPcHURo"}')
    assert _looks_like_asymmetric_key(b"  \x30\x2a\x30\x05\x06\x03\x2b\x65\x70\x03\x21\x00" + b"\x00" * 32 + b"  ")

    target = tmp_path / "report.json"
    target.write_text('{"ok": true}\n', encoding="utf-8")
    multi_pem = tmp_path / "multi.pem"
    multi_pem.write_text(
        "-----BEGIN PUBLIC KEY-----\nMCowBQYDK2VwAyEA\n-----END PUBLIC KEY-----\n"
        "-----BEGIN PUBLIC KEY-----\nMCowBQYDK2VwAyEA\n-----END PUBLIC KEY-----\n",
        encoding="utf-8",
    )
    bad_sig = tmp_path / "bad.sig.json"
    bad_sig.write_text(
        json.dumps({"schema": "worldflux-sig-v1", "algorithm": "ed25519", "signature": "AA==", "target_sha256": "0" * 64}),
        encoding="utf-8",
    )
    assert main(["verify-sig", str(target), str(bad_sig), "--key-file", str(multi_pem)]) == 2
    sig_res = json.loads(capsys.readouterr().out)
    assert sig_res["verified"] is False

    # 2. Mixed external ONNX where 2nd external initializer omits location fails closed (external_data_missing=True)
    def pb_v(fn: int, v: int) -> bytes:
        out = bytearray([fn << 3])
        while v >= 0x80:
            out.append((v & 0x7F) | 0x80)
            v >>= 7
        out.append(v)
        return bytes(out)

    def pb_ld(fn: int, data: bytes) -> bytes:
        out = bytearray([(fn << 3) | 2])
        ln = len(data)
        while ln >= 0x80:
            out.append((ln & 0x7F) | 0x80)
            ln >>= 7
        out.append(ln)
        return bytes(out) + data

    def ext_entry(k: str, v: str) -> bytes:
        return pb_ld(1, k.encode("utf-8")) + pb_ld(2, v.encode("utf-8"))

    (tmp_path / "weights.bin").write_bytes(b"\x00" * 16)
    init_valid = pb_v(2, 1) + pb_ld(13, ext_entry("location", "weights.bin")) + pb_v(14, 1)
    init_missing_loc = pb_v(2, 1) + pb_ld(13, ext_entry("offset", "0")) + pb_v(14, 1)
    node_mm = pb_ld(4, b"MatMul")
    graph_pb = pb_ld(1, node_mm) + pb_ld(5, init_valid) + pb_ld(5, init_missing_loc)
    onnx_path = tmp_path / "mixed_ext.onnx"
    onnx_path.write_bytes(pb_v(1, 9) + pb_ld(7, graph_pb))
    onnx_rep = inspect_onnx_file(onnx_path)
    assert onnx_rep.has_external_data is True
    assert onnx_rep.external_data_missing is True
    assert onnx_rep.external_data_verified is False

    # 3. _finalize_pack_md handles regex backreferences (\1) & policy YAML/markdown characters safely
    hard_rep = audit_bytes("shift\\1`bad`\n.jsonl", (REPO_ROOT / "landing-page" / "public" / "samples" / "warehouse_shift_04.mcap").read_bytes(), policy=POLICY_PROFILES["iso15066"])
    tricky_pol = SafetyPolicy(name='evil: "pol"\ninjected: true', min_clearance_m=0.8)
    raw_md = "---\npolicy_profile: " + tricky_pol.name + "\n---\n\n`evil: \"pol\"\ninjected: true`\nReproduce offline: `old`\n"
    finalized = _finalize_pack_md(raw_md, hard_rep, tricky_pol, SimpleNamespace(policy=None, ignore_non_kinematic=False))
    assert (
        r"Reproduce offline: ``worldflux verify 'shift\1`bad` .jsonl' "
        f"--receipt {hard_rep.report_sha256} --policy worldflux.toml``"
    ) in finalized.splitlines()
    assert "\ninjected: true" not in finalized.split("---\n", 2)[1]

    # 4. _render_policy_toml produces valid TOML even with quotes, backslashes, and control chars in name
    toml_txt = _render_policy_toml(SafetyPolicy(name='custom\\"\x07test'))
    parsed_toml = tomllib.loads(toml_txt)
    assert parsed_toml["policy"]["name"] == 'custom\\" test'


def test_pstack_round15_cli_browser_parity_fixes(tmp_path: Path) -> None:
    from worldflux_cli.evaluator import POLICY_PROFILES, audit_bytes
    from worldflux_cli.mod_gate import detect_silent_failures, evaluate_substantial_modification

    # 1. detect_silent_failures catches 2-frame non-monotonic timestamps (matching Browser)
    two_rev = b'{"timestamp": 2.0, "ego_speed_mps": 0.2, "nearest_human_dist_m": 2.5}\n{"timestamp": 1.0, "ego_speed_mps": 0.2, "nearest_human_dist_m": 2.5}\n'
    rep_rev = audit_bytes("two_rev.jsonl", two_rev, policy=POLICY_PROFILES["iso15066"])
    sil_rev = detect_silent_failures(two_rev, rep_rev, POLICY_PROFILES["iso15066"])
    assert any(f.code == "TIMESTAMP_GAP_OR_JITTER" for f in sil_rev)

    # 2. String "NaN" / "-Inf" and non-finite tokens inside stripped biometric keys trigger fail-closed
    str_nan = b'{"timestamp": 0.0, "ego_speed_mps": "NaN", "nearest_human_dist_m": 2.5, "contacts": {"collision": false}}\n'
    rep_str = audit_bytes("str_nan.jsonl", str_nan, policy=POLICY_PROFILES["iso15066"])
    assert rep_str.passed is False
    assert any("non-finite" in w.lower() for w in rep_str.warnings)

    bio_nan = b'{"timestamp": 0.0, "face_mesh": NaN, "ego_speed_mps": 0.2, "nearest_human_dist_m": 2.5, "contacts": {"collision": false}}\n'
    rep_bio = audit_bytes("bio_nan.jsonl", bio_nan, policy=POLICY_PROFILES["iso15066"])
    assert rep_bio.passed is False
    assert any("non-finite" in w.lower() for w in rep_bio.warnings)

    # 3. onnx_drift detail uses lowercase booleans for cross-language evidence_sha256 parity
    hard = tmp_path / "hard.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard)]) == 0
    hb = hard.read_bytes()
    mod = evaluate_substantial_modification(
        hb,
        hb,
        "hard.jsonl",
        "hard.jsonl",
        POLICY_PROFILES["iso15066"],
        baseline_onnx_bytes=REPO_ONNX.read_bytes(),
        candidate_onnx_bytes=REPO_ONNX.read_bytes(),
        baseline_onnx_name=REPO_ONNX.name,
        candidate_onnx_name=REPO_ONNX.name,
        baseline_onnx_path=REPO_ONNX,
        candidate_onnx_path=REPO_ONNX,
    )
    assert mod.onnx_drift is not None
    detail = mod.onnx_drift.detail
    assert "io_changed=false" in detail and "external_missing=false" in detail

    # 4. Round 16 parity: stripped biometric NaN & '+inf' string trigger NAN_OR_NONFINITE in mod-gate
    sil_bio = detect_silent_failures(bio_nan, rep_bio, POLICY_PROFILES["iso15066"])
    assert any(f.code == "NAN_OR_NONFINITE" and f.count == 1 for f in sil_bio)
    plus_inf = b'{"timestamp": 0.0, "sensor_note": "+inf", "navigation": {"ego_speed_mps": 0.5, "nearest_human_dist_m": 2.0}}\n'
    rep_pinf = audit_bytes("pinf.jsonl", plus_inf, policy=POLICY_PROFILES["iso15066"])
    sil_pinf = detect_silent_failures(plus_inf, rep_pinf, POLICY_PROFILES["iso15066"])
    assert rep_pinf.passed is False
    assert any(f.code == "NAN_OR_NONFINITE" and f.count == 1 for f in sil_pinf)


def test_risk_score_lerobot_only_does_not_add_false_clearance_penalty(tmp_path: Path, capsys) -> None:
    lerobot_p = tmp_path / "lerobot.jsonl"
    assert main(["sample", "--preset", "lerobot-jsonl", "--out", str(lerobot_p)]) == 0
    _ = capsys.readouterr()
    assert main(["risk-score", str(lerobot_p), "--format", "json"]) == 0
    rs = json.loads(capsys.readouterr().out)
    assert rs["status"] == "INSUFFICIENT_COVERAGE"
    assert rs["risk_score"] is None and rs["risk_band"] is None
    assert rs["points"] == {"failed_files": 0.0, "p02": None, "clearance": None}
    assert rs["worst_clearance_m"] is None and rs["total_collisions"] is None
    assert rs["coverage"]["measured_clearance_frames"] == 0
    assert main(["risk-score", str(lerobot_p), "--fail-above", "100"]) == 2
    assert json.loads(capsys.readouterr().out)["status"] == "INSUFFICIENT_COVERAGE"


def test_round2_custom_policy_verify_wf1_strict_toml_and_autodiscovery(tmp_path: Path, monkeypatch, capsys) -> None:
    from worldflux_cli.evaluator import load_policy_toml

    # 1. Unknown keys in worldflux.toml fail fast with clear ValueError
    typo_toml = tmp_path / "typo.toml"
    typo_toml.write_text('[policy]\nname = "My_Policy"\nmin_clearance = 1.1\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown policy key"):
        load_policy_toml(typo_toml)

    # 2. wf1. token with customPolicy restores matching thresholds in CLI verify without --policy
    hard_p = tmp_path / "hard.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(hard_p)]) == 0
    _ = capsys.readouterr()
    custom_toml = tmp_path / "custom.toml"
    custom_toml.write_text(
        '[policy]\nname = "Custom_Warehouse_A1"\nbase_profile = "iso15066"\nmin_clearance_m = 2.0\n',
        encoding="utf-8",
    )
    assert main(["audit", str(hard_p), "--policy", str(custom_toml), "--format", "json"]) == 0
    rep = json.loads(capsys.readouterr().out)
    iso = rep["policy_thresholds"] if "policy_thresholds" in rep else None
    _ = iso
    from worldflux_cli.evaluator import POLICY_PROFILES

    base_iso = POLICY_PROFILES["iso15066"]
    wf1_payload = {
        "v": 1,
        "policyName": "Custom_Warehouse_A1",
        "reportSha256": rep["report_sha256"],
        "perturbations": [],
        "customPolicy": {
            "minClearanceM": 2.0,
            "blindCornerClearanceM": base_iso.blind_corner_clearance_m,
            "blindCornerSpeedMps": base_iso.blind_corner_speed_mps,
            "corridorSpeedMps": base_iso.corridor_speed_mps,
            "glareSpeedMps": base_iso.glare_speed_mps,
            "maxJerkMps3": base_iso.max_jerk_mps3,
        },
    }
    tok = "wf1." + base64.urlsafe_b64encode(json.dumps(wf1_payload).encode("utf-8")).decode("ascii").rstrip("=")
    assert main(["verify", str(hard_p), "--receipt", tok, "--format", "json"]) == 0
    ver = json.loads(capsys.readouterr().out)
    assert ver["matched"] is True
    assert ver["policy"] == "Custom_Warehouse_A1"

    # 3. Auto-discover ./worldflux.toml in CWD when neither --policy nor --profile is passed,
    #    while explicit --profile overrides ./worldflux.toml
    wf_cwd = tmp_path / "cwd_proj"
    wf_cwd.mkdir()
    (wf_cwd / "worldflux.toml").write_text('[policy]\nname = "AutoCWD"\nmin_clearance_m = 2.15\n', encoding="utf-8")
    monkeypatch.chdir(wf_cwd)
    assert main(["audit", str(hard_p), "--format", "json"]) == 0
    auto_rep = json.loads(capsys.readouterr().out)
    assert auto_rep["passed"] is False
    expected_auto_sha = audit_bytes("hard.jsonl", hard_p.read_bytes(), policy=load_policy_toml(wf_cwd / "worldflux.toml")).report_sha256
    assert auto_rep["report_sha256"] == expected_auto_sha

    assert main(["audit", str(hard_p), "--profile", "iso15066", "--format", "json"]) == 0
    override_rep = json.loads(capsys.readouterr().out)
    assert override_rep["passed"] is True
    assert override_rep["report_sha256"] != expected_auto_sha


def test_round3_laserscan_posinf_jointstate_nan_imu_nan_and_lerobot_ms_ts() -> None:
    from worldflux_cli.evaluator import audit_bytes

    def _pstr(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<I", len(b)) + b

    def _pbytes(b: bytes) -> bytes:
        return struct.pack("<I", len(b)) + b

    def _rec(op: int, body: bytes) -> bytes:
        return bytes([op]) + struct.pack("<Q", len(body)) + body


    def _cdr_scan(sec: int, nsec: int, rmin: float, rmax: float, ranges: list[float]) -> bytes:
        hdr = struct.pack("<II", sec, nsec) + _pstr("laser")
        while len(hdr) % 4 != 0:
            hdr += b"\x00"
        body = (
            hdr
            + struct.pack("<fffffff", 0.0, 1.0, 0.1, 0.01, 0.1, rmin, rmax)
            + struct.pack("<I", len(ranges))
            + struct.pack(f"<{len(ranges)}f", *ranges)
            + struct.pack("<I", 0)
        )
        return b"\x00\x01\x00\x00" + body

    def _cdr_js(sec: int, nsec: int, pos: list[float]) -> bytes:
        hdr = struct.pack("<II", sec, nsec) + _pstr("base")
        while len(hdr) % 4 != 0:
            hdr += b"\x00"
        arr = struct.pack("<I", 0)  # empty names
        while (len(hdr) + len(arr) + 4) % 8 != 0:
            arr += b"\x00"
        pos_b = struct.pack("<I", len(pos)) + struct.pack(f"<{len(pos)}d", *pos)
        vel_b = struct.pack("<I", 0)
        return b"\x00\x01\x00\x00" + hdr + arr + pos_b + vel_b

    def _cdr_imu(sec: int, nsec: int, ax: float) -> bytes:
        hdr = struct.pack("<II", sec, nsec) + _pstr("imu")
        pad = b"\x00" * ((8 - (len(hdr) % 8)) % 8)
        payload = hdr + pad + struct.pack("<4d9d3d9d3d", 0, 0, 0, 1, *([0] * 9), 0, 0, 0.1, *([0] * 9), ax, 0.1, 9.81)
        return b"\x00\x01\x00\x00" + payload

    # 1. All-+Inf LaserScan decodes as eff_rmax clearance (0 undecoded messages)
    s_scan = _rec(0x03, struct.pack("<H", 1) + _pstr("sensor_msgs/msg/LaserScan") + _pstr("ros2msg") + _pbytes(b""))
    c_scan = _rec(0x04, struct.pack("<HH", 1, 1) + _pstr("/scan") + _pstr("cdr") + struct.pack("<I", 0))
    m_scan = _rec(0x05, struct.pack("<HIQQ", 1, 0, 1000, 1000) + _cdr_scan(1, 0, 0.2, 8.5, [float("inf"), float("inf")]))
    inf_rep = audit_bytes("clear_scan.mcap", _mcap_file(s_scan + c_scan + m_scan))
    assert inf_rep.undecoded_message_count == 0
    assert inf_rep.min_clearance_m == 8.5
    assert inf_rep.passed is True

    # 2. 50ms bucket preserves NaN in JointState even if followed by finite JointState, and IMU NaN counts as non-finite
    s_js = _rec(0x03, struct.pack("<H", 1) + _pstr("sensor_msgs/msg/JointState") + _pstr("ros2msg") + _pbytes(b""))
    c_js = _rec(0x04, struct.pack("<HH", 1, 1) + _pstr("/joint_states") + _pstr("cdr") + struct.pack("<I", 0))
    m_js1 = _rec(0x05, struct.pack("<HIQQ", 1, 0, 1_000_000_000, 1_000_000_000) + _cdr_js(1, 0, [float("nan"), 0.2]))
    m_js2 = _rec(0x05, struct.pack("<HIQQ", 1, 0, 1_010_000_000, 1_010_000_000) + _cdr_js(1, 10_000_000, [0.1, 0.2]))
    js_rep = audit_bytes("js_nan.mcap", _mcap_file(s_js + c_js + m_js1 + m_js2))
    assert js_rep.passed is False
    assert any("non-finite" in w.lower() for w in js_rep.warnings)

    s_imu = _rec(0x03, struct.pack("<H", 1) + _pstr("sensor_msgs/msg/Imu") + _pstr("ros2msg") + _pbytes(b""))
    c_imu = _rec(0x04, struct.pack("<HH", 1, 1) + _pstr("/imu") + _pstr("cdr") + struct.pack("<I", 0))
    m_imu = _rec(0x05, struct.pack("<HIQQ", 1, 0, 1_000_000_000, 1_000_000_000) + _cdr_imu(1, 0, float("nan")))
    imu_rep = audit_bytes("imu_nan.mcap", _mcap_file(s_imu + c_imu + m_imu))
    assert imu_rep.undecoded_message_count == 0
    assert imu_rep.passed is False
    assert any("non-finite" in w.lower() for w in imu_rep.warnings)

    # 3. 30Hz ms timestamps in LeRobot evaluate P06 properly (not NOT_EVALUATED)
    ms_rows = [
        {"timestamp": 0.0, "episode_index": 0, "frame_index": 0, "action": [0.0, 0.0], "observation.state": [0.0, 0.0]},
        {"timestamp": 33.3, "episode_index": 0, "frame_index": 1, "action": [0.02, 0.02], "observation.state": [0.02, 0.02]},
        {"timestamp": 66.6, "episode_index": 0, "frame_index": 2, "action": [0.04, 0.04], "observation.state": [0.04, 0.04]},
        {"timestamp": 100.0, "episode_index": 0, "frame_index": 3, "action": [2.8, 0.04], "observation.state": [0.06, 0.04]},
    ]
    lr_ms = audit_bytes("ms_lerobot.jsonl", ("\n".join(json.dumps(r) for r in ms_rows) + "\n").encode("utf-8"))
    ax_p06 = next(a for a in lr_ms.axioms if a.code == "P06")
    assert ax_p06.status == "FAIL"
    assert lr_ms.lerobot_kinematics["spike_count"] >= 1


def test_round4_onnx_int4_packing_and_subgraph_inspection() -> None:
    """Round 4: ONNX 4-bit packed weights use 0.5 B/elem and If/Loop subgraphs are recursively inspected."""
    from worldflux_cli.onnx_inspector import inspect_onnx_bytes

    def _vi(v: int) -> bytes:
        out = bytearray()
        while v > 0x7F:
            out.append((v & 0x7F) | 0x80)
            v >>= 7
        out.append(v & 0x7F)
        return bytes(out)

    def _f_var(fn: int, v: int) -> bytes:
        return _vi((fn << 3) | 0) + _vi(v)

    def _f_bytes(fn: int, payload: bytes) -> bytes:
        return _vi((fn << 3) | 2) + _vi(len(payload)) + payload

    def _val_info(name: str, dtype: int, shape: list[int]) -> bytes:
        dims_b = b"".join(_f_bytes(1, _f_var(1, d)) for d in shape)
        tt = _f_var(1, dtype) + _f_bytes(2, dims_b)
        tp = _f_bytes(1, tt)
        return _f_bytes(1, name.encode("utf-8")) + _f_bytes(2, tp)

    # 1. int4 TensorProto with dims=[1000], empty raw_data -> 500 packed bytes (exceeds protobuf size, not 4000)
    t_int4 = _f_bytes(1, _vi(1000)) + _f_var(2, 22) + _f_bytes(8, b"q4_w")
    # 2. Subgraph TensorProto with float32 dims=[2], float_data=[NaN, 1.0] -> 8 bytes, 1 non-finite
    t_sub_nan = (
        _f_bytes(1, _vi(2))
        + _f_var(2, 1)
        + _f_bytes(4, struct.pack("<ff", float("nan"), 1.0))
        + _f_bytes(8, b"sub_nan")
    )
    sub_relu = _f_bytes(4, b"Relu") + _f_bytes(1, b"x_sub") + _f_bytes(2, b"y_sub")
    sub_graph = (
        _f_bytes(2, b"then_branch_graph")
        + _f_bytes(1, sub_relu)
        + _f_bytes(5, t_sub_nan)
        + _f_bytes(11, _val_info("sub_in_ignore", 1, [1]))
        + _f_bytes(12, _val_info("sub_out_ignore", 1, [1]))
    )
    attr_then = _f_bytes(1, b"then_branch") + _f_bytes(6, sub_graph) + _f_var(20, 5)
    if_node = _f_bytes(4, b"If") + _f_bytes(1, b"cond") + _f_bytes(2, b"out") + _f_bytes(5, attr_then)
    root_graph = (
        _f_bytes(2, b"root_graph")
        + _f_bytes(1, if_node)
        + _f_bytes(5, t_int4)
        + _f_bytes(11, _val_info("obs", 1, [1, 4]))
        + _f_bytes(12, _val_info("act", 1, [1, 2]))
    )
    model_pb = _f_var(1, 9) + _f_bytes(8, _f_var(2, 18)) + _f_bytes(7, root_graph)

    rep = inspect_onnx_bytes("sub_q4.onnx", model_pb)
    assert rep.graph_name == "root_graph"
    assert [i.name for i in rep.inputs] == ["obs"]
    assert [o.name for o in rep.outputs] == ["act"]
    assert rep.node_count == 2
    assert rep.op_histogram == {"If": 1, "Relu": 1}
    assert rep.parameter_count == 1002
    assert rep.estimated_weights_bytes == 508  # ceil(1000 * 0.5) + 2 * 4
    assert rep.nan_inf_weight_count == 1


def test_round5_full_axiom_fixes_lerobot_cf_verify_pack_deliverable_and_sig_name(tmp_path: Path, capsys) -> None:
    """Round 5: Full P01-P12 hard_negatives, LeRobot CF, 05_DELIVERABLE_MANIFEST verify-pack, and verify-sig target_name."""
    # 1. Full P01-P12 hard_negatives + LeRobot counterfactuals
    multi_p = tmp_path / "multi.jsonl"
    multi_p.write_text(
        json.dumps({"tick": 0, "corridor_width_cm": 90, "navigation": {"ego_speed_mps": 1.5}, "drop_cm": 9.0, "action_provenance": {"jerk_mps3": 25.0}})
        + "\n"
        + json.dumps({"tick": 1, "navigation": {"ego_speed_mps": 0.4, "nearest_human_dist_m": 3.0}})
        + "\n",
        encoding="utf-8",
    )
    rep = audit_bytes("multi.jsonl", multi_p.read_bytes())
    hn_rows = [json.loads(line) for line in rep.hard_negatives_jsonl.strip().splitlines() if line.strip()]
    assert len(hn_rows) == 1
    assert {"P04", "P05", "P06"}.issubset(set(hn_rows[0]["violated_axioms"]))
    assert hn_rows[0]["recommended_action"] == "smooth_action_trajectory_and_clamp_jerk"

    lr_rows = [
        {"timestamp": i * 0.033, "episode_index": 0, "frame_index": i, "action": [0.05 * i, 0.02 * i], "observation.state": [0.05 * i, 0.02 * i]}
        for i in range(8)
    ]
    lr_bytes = ("\n".join(json.dumps(r) for r in lr_rows) + "\n").encode("utf-8")
    from worldflux_cli.evaluator import audit_with_counterfactuals as _awc

    lr_wet = _awc("lr.jsonl", lr_bytes, ("wet-floor",)).perturbed
    assert next(a for a in lr_wet.axioms if a.code == "P06").status == "FAIL"
    lr_lag = _awc("lr.jsonl", lr_bytes, ("stale-lag",)).perturbed
    assert next(a for a in lr_lag.axioms if a.code == "P11").status == "FAIL"

    # 2. verify-pack accepts client-deliverable 05_DELIVERABLE_MANIFEST.json directory
    deliv_dir = tmp_path / "deliverable"
    assert main(["client-deliverable", str(multi_p), "--company", "Round5Test", "--out-dir", str(deliv_dir), "--format", "json"]) == 0
    capsys.readouterr()
    assert (deliv_dir / "05_DELIVERABLE_MANIFEST.json").is_file()
    assert main(["verify-pack", str(deliv_dir), "--format", "json"]) == 0
    vp_out = json.loads(capsys.readouterr().out)
    assert vp_out["verified"] is True
    assert vp_out["manifest_file"] == "05_DELIVERABLE_MANIFEST.json"

    # 3. verify-sig enforces target_name match against filename substitution
    key = tmp_path / "hmac.key"
    key.write_bytes(b"round5-secret-key")
    signed_a = tmp_path / "release_a.json"
    signed_a.write_text('{"ok": true}\n', encoding="utf-8")
    sig_p = tmp_path / "release_a.sig.json"
    assert main(["sign", str(signed_a), "--key-file", str(key), "--out", str(sig_p)]) == 0
    capsys.readouterr()
    renamed_b = tmp_path / "release_b.json"
    renamed_b.write_bytes(signed_a.read_bytes())
    assert main(["verify-sig", str(renamed_b), str(sig_p), "--key-file", str(key), "--format", "json"]) == 2
    vs_out = json.loads(capsys.readouterr().out)
    assert vs_out["verified"] is False
    assert vs_out["target_name_match"] is False


def test_round6_cli_friendly_errors_help_surface_and_compliance_json_out(
    tmp_path: Path, capsys, monkeypatch
) -> None:
    """Round 6: run_cli friendly errors + WORLDFLUX_DEBUG=1, expanded core --help, and compliance_packs --format json --out."""
    import pytest
    from worldflux_cli.cli import build_parser, run_cli

    # 1. Friendly error handling by default; raw exception raised when WORLDFLUX_DEBUG=1
    missing = tmp_path / "does_not_exist.mcap"
    monkeypatch.delenv("WORLDFLUX_DEBUG", raising=False)
    assert run_cli(["audit", str(missing)]) == 2
    err_txt = capsys.readouterr().err
    assert "wflux error:" in err_txt
    assert "Hint:" in err_txt

    monkeypatch.setenv("WORLDFLUX_DEBUG", "1")
    with pytest.raises(FileNotFoundError):
        run_cli(["audit", str(missing)])
    monkeypatch.delenv("WORLDFLUX_DEBUG", raising=False)

    # 2. Expanded core commands visible in --help
    help_txt = build_parser().format_help()
    for cmd in ("client-deliverable", "sbom", "sign", "verify-sig", "explain", "harden-plan"):
        assert cmd in help_txt

    # 3. compliance_packs --format json --out report.out writes valid JSON regardless of file extension
    sample_p = tmp_path / "hard.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(sample_p)]) == 0
    capsys.readouterr()
    out_custom = tmp_path / "annex_iv_report.out"
    rc = main(["eu-ai-act-pack", str(sample_p), "--format", "json", "--out", str(out_custom)])
    capsys.readouterr()
    assert rc == 0
    parsed = json.loads(out_custom.read_text(encoding="utf-8"))
    assert parsed["regulation"] == "EU AI Act Annex IV"


def test_round7_quickstart_init_and_audit_gate_remediation(tmp_path: Path, capsys) -> None:
    """Round 7: quickstart --demo, init --dir on LeRobot, and audit-gate INSUFFICIENT_COVERAGE remediation_hint."""
    from worldflux_cli.evaluator import load_policy_toml

    # 1. quickstart --demo creates sample, commented worldflux.toml, and CI workflow
    demo_dir = tmp_path / "repo_demo"
    assert main(["quickstart", "--demo", "--dir", str(demo_dir), "--format", "json"]) == 0
    qs_out = json.loads(capsys.readouterr().out)
    assert (demo_dir / "worldflux.toml").is_file()
    assert (demo_dir / ".github" / "workflows" / "worldflux-safety.yml").is_file()
    assert (demo_dir / "rollouts" / "demo_warehouse_shift.jsonl").is_file()
    pol = load_policy_toml(demo_dir / "worldflux.toml")
    assert pol.name == "iso15066"
    assert qs_out["detected_min_evaluated"] >= 6

    # 2. init scans existing LeRobot trajectory and sets detected_min_evaluated accurately
    lr_dir = tmp_path / "repo_lr"
    lr_dir.mkdir()
    lr_p = lr_dir / "ep.jsonl"
    lr_p.write_text(
        "\n".join(
            json.dumps({"timestamp": i * 0.033, "episode_index": 0, "frame_index": i, "action": [0.1 * i, 0.2 * i], "observation.state": [0.1 * i, 0.2 * i]})
            for i in range(6)
        )
        + "\n",
        encoding="utf-8",
    )
    assert main(["init", "--dir", str(lr_dir), "--no-ci", "--format", "json"]) == 0
    init_out = json.loads(capsys.readouterr().out)
    assert init_out["detected_min_evaluated"] == 2
    assert not (lr_dir / ".github" / "workflows" / "worldflux-safety.yml").exists()

    # 3. audit-gate INSUFFICIENT_COVERAGE emits remediation_hint
    assert main(["audit-gate", str(lr_p), "--min-evaluated", "6", "--format", "json"]) == 2
    ag_out = json.loads(capsys.readouterr().out)
    assert ag_out["verdict"] == "INSUFFICIENT_COVERAGE"
    assert "--min-evaluated 2" in ag_out["remediation_hint"]


def test_round8_axiom_worst_evidence_svg_policy_lerobot_and_mod_gate_flags(
    tmp_path: Path, capsys
) -> None:
    """Round 8: Worst tick evidence, SVG threshold/LeRobot chart, and mod-gate --body-region/--sarif/--junit."""
    from worldflux_cli.evaluator import POLICY_PROFILES
    from worldflux_cli.reporter import render_github_markdown, render_html_report, render_sarif_report, render_terminal_report

    # 1. Per-axiom worst_tick + HTML/SVG policy.min_clearance_m + SARIF + GitHub MD
    glare_p = tmp_path / "glare.jsonl"
    assert main(["sample", "--preset", "sunset-glare", "--out", str(glare_p)]) == 0
    capsys.readouterr()
    rep_iso = audit_bytes("glare.jsonl", glare_p.read_bytes(), policy=POLICY_PROFILES["iso15066"])
    rep_hosp = audit_bytes("glare.jsonl", glare_p.read_bytes(), policy=POLICY_PROFILES["hospital-sidewalk"])
    failed_with_ev = [a for a in rep_iso.axioms if a.status == "FAIL" and a.worst_tick is not None]
    assert failed_with_ev
    html_hosp = render_html_report(rep_hosp)
    assert f"{POLICY_PROFILES['hospital-sidewalk'].min_clearance_m:.2f} m minimum safety threshold" in html_hosp
    assert "worst tick" in html_hosp
    assert "worst tick" in render_terminal_report(rep_iso)
    assert "worst_tick=" in json.dumps(render_sarif_report([rep_iso]))
    assert "tick " in render_github_markdown(rep_iso)

    # 2. LeRobot log with P01=NOT_EVALUATED renders Action Step L2 SVG chart
    lr_rows = [
        {"timestamp": i * 0.033, "episode_index": 0, "frame_index": i, "action": [0.1 * i if i != 4 else 2.5, 0.0]}
        for i in range(6)
    ]
    lr_rep = audit_bytes("lr_chart.jsonl", ("\n".join(json.dumps(r) for r in lr_rows) + "\n").encode("utf-8"))
    lr_html = render_html_report(lr_rep)
    assert "LeRobot continuous action step L2 trajectory" in lr_html

    # 3. mod-gate --body-region skull_forehead/head + --sarif + --junit
    sarif_p = tmp_path / "mg.sarif"
    junit_p = tmp_path / "mg.junit.xml"
    rc_mg = main(
        [
            "mod-gate",
            str(glare_p),
            str(glare_p),
            "--unforeseen",
            "--body-region",
            "head",
            "--sarif",
            str(sarif_p),
            "--junit",
            str(junit_p),
            "--format",
            "json",
        ]
    )
    capsys.readouterr()
    assert rc_mg in (1, 2)
    sarif_doc = json.loads(sarif_p.read_text(encoding="utf-8"))
    assert sarif_doc["version"] == "2.1.0"
    assert len(sarif_doc["runs"][0]["results"]) >= 1
    assert sarif_doc["runs"][0]["results"][0]["locations"][0]["physicalLocation"]["artifactLocation"]["uri"] == glare_p.name
    assert "WorldFlux EU 2023/1230 Mod-Gate" in junit_p.read_text(encoding="utf-8")


def test_csv_telemetry_rollout_and_nan_fail_closed(tmp_path: Path, capsys) -> None:
    csv_ok = tmp_path / "mujoco_rollout.csv"
    csv_ok.write_text(
        "\n".join(
            [
                "time_s,clearance_m,vx,vy,collision,action_0,action_1,qpos_0,qpos_1,rgb_glare",
                "0.00,2.50,0.6,0.0,false,0.10,0.00,0.00,0.00,false",
                "0.05,2.20,0.8,0.6,false,0.12,0.01,0.10,0.02,false",
                "0.10,1.95,0.5,0.0,false,0.14,0.02,0.20,0.03,false",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    rep = audit_bytes("mujoco_rollout.csv", csv_ok.read_bytes())
    assert rep.file_format == "CSV Telemetry"
    assert rep.channels == ["/csv/trajectory"]
    assert rep.frame_count == 3
    assert abs(rep.max_speed_mps - 1.0) < 1e-6
    assert abs(rep.min_clearance_m - 1.95) < 1e-6
    assert rep.passed is True

    rc_cli = main(["audit", str(csv_ok), "--format", "json"])
    assert rc_cli == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["file_format"] == "CSV Telemetry"
    assert cli_out["report_sha256"] == rep.report_sha256

    csv_nan = tmp_path / "isaac_nan.csv"
    csv_nan.write_text(
        "\n".join(
            [
                "timestamp_s,clearance_m,speed_mps,collision,action_0,qpos_0",
                "0.00,2.50,0.5,false,0.10,0.00",
                "0.05,NaN,0.6,false,0.12,0.10",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    nan_rep = audit_bytes("isaac_nan.csv", csv_nan.read_bytes())
    assert nan_rep.passed is False
    assert any("non-finite" in w.lower() for w in nan_rep.warnings)


def test_ros2_db3_sqlite_audit_and_cdr_decoding(tmp_path: Path, capsys) -> None:
    import sqlite3
    import struct

    def _pstr(s: str) -> bytes:
        b = s.encode("utf-8") + b"\x00"
        return struct.pack("<I", len(b)) + b

    def _cdr_scan(sec: int, nsec: int, rmin: float, rmax: float, ranges: list[float]) -> bytes:
        hdr = struct.pack("<II", sec, nsec) + _pstr("laser")
        while len(hdr) % 4 != 0:
            hdr += b"\x00"
        body = (
            hdr
            + struct.pack("<fffffff", 0.0, 1.0, 0.1, 0.01, 0.1, rmin, rmax)
            + struct.pack("<I", len(ranges))
            + struct.pack(f"<{len(ranges)}f", *ranges)
            + struct.pack("<I", 0)
        )
        return b"\x00\x01\x00\x00" + body

    def _cdr_twist(vx: float, vy: float, az: float) -> bytes:
        return b"\x00\x01\x00\x00" + struct.pack("<6d", vx, vy, 0.0, 0.0, 0.0, az)

    db_path = tmp_path / "warehouse_rosbag2.db3"
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            "CREATE TABLE topics (id INTEGER PRIMARY KEY, name TEXT NOT NULL, type TEXT NOT NULL, serialization_format TEXT NOT NULL, offered_qos_profiles TEXT NOT NULL)"
        )
        conn.execute(
            "CREATE TABLE messages (id INTEGER PRIMARY KEY, topic_id INTEGER NOT NULL, timestamp INTEGER NOT NULL, data BLOB NOT NULL)"
        )
        conn.execute(
            "INSERT INTO topics VALUES (1, '/scan', 'sensor_msgs/msg/LaserScan', 'cdr', '')"
        )
        conn.execute(
            "INSERT INTO topics VALUES (2, '/cmd_vel', 'geometry_msgs/msg/Twist', 'cdr', '')"
        )
        # Include 1500 float32 scan ranges (> 6 KB) to force SQLite overflow pages
        large_ranges = [1.40] * 1499 + [0.62]
        conn.execute(
            "INSERT INTO messages VALUES (1, 1, 1700000000000000000, ?)",
            (_cdr_scan(1700000000, 0, 0.1, 12.0, large_ranges),),
        )
        conn.execute(
            "INSERT INTO messages VALUES (2, 2, 1700000000010000000, ?)",
            (_cdr_twist(1.45, 0.0, 0.1),),
        )
        conn.commit()
    finally:
        conn.close()

    rep = audit_bytes("warehouse_rosbag2.db3", db_path.read_bytes())
    assert rep.file_format == "ROS 2 SQLite (.db3)"
    assert set(rep.channels) == {"/scan", "/cmd_vel"}
    assert rep.undecoded_message_count == 0
    assert abs(rep.min_clearance_m - 0.62) < 1e-3
    assert "P01" in rep.failed_axioms
    assert "P03" in rep.failed_axioms

    rc = main(["audit", str(db_path), "--format", "json"])
    assert rc == 0
    out_json = json.loads(capsys.readouterr().out)
    assert out_json["file_format"] == "ROS 2 SQLite (.db3)"
    assert out_json["passed"] is False
    assert out_json["report_sha256"] == rep.report_sha256
    assert main(["audit-gate", str(db_path)]) == 2
    gate_out = json.loads(capsys.readouterr().out)
    assert gate_out["verdict"] == "RELEASE_BLOCKED"

    bad_db = tmp_path / "not_rosbag.db3"
    bad_conn = sqlite3.connect(bad_db)
    bad_conn.execute("CREATE TABLE unrelated (id INTEGER PRIMARY KEY, val TEXT)")
    bad_conn.commit()
    bad_conn.close()
    try:
        audit_bytes("not_rosbag.db3", bad_db.read_bytes())
        assert False, "Expected ValueError for non-rosbag SQLite file"
    except ValueError as exc:
        assert "missing topics/messages" in str(exc).lower()


def test_wflux_curate_outliers_calibration_drift_and_clean_export(tmp_path: Path, capsys) -> None:
    import math

    rows: list[str] = []
    # 4 healthy episodes (20 frames each), dim 5 fixed zero-variance, joint 2 has +0.25 calibration offset
    for ep in range(4):
        for f in range(20):
            t = f * (1.0 / 30.0)
            s0 = round(0.3 * math.sin(0.2 * f), 4)
            s1 = round(0.15 * f * 0.1, 4)
            s2 = 0.25
            s3 = round(0.1 * math.cos(0.2 * f), 4)
            s4 = 0.10
            s5 = 0.0
            # Stable plateau frames at f >= 16 give clear leader-follower calibration offset (+0.25 on J2)
            a0 = s0 if f < 16 else 0.0
            st0 = a0 if f < 16 else 0.0
            a1 = s1 if f < 16 else 0.30
            st1 = a1 if f < 16 else 0.30
            a2 = s2 + 0.25
            st2 = s2
            a3 = s3 if f < 16 else 0.05
            st3 = a3 if f < 16 else 0.05
            rows.append(
                json.dumps(
                    {
                        "episode_index": ep,
                        "frame_index": f,
                        "timestamp": round(ep * 5.0 + t, 6),
                        "action": [a0, a1, a2, a3, s4, s5],
                        "observation.state": [st0, st1, st2, st3, s4, s5],
                    }
                )
            )

    # Episode 4: high-jerk spike + long frozen hesitation
    for f in range(20):
        t = f * (1.0 / 30.0)
        spike = 2.4 if f == 5 else (0.0 if f > 8 else 0.05 * f)
        rows.append(
            json.dumps(
                {
                    "episode_index": 4,
                    "frame_index": f,
                    "timestamp": round(20.0 + t, 6),
                    "action": [spike, 0.1, 0.50, 0.0, 0.10, 0.0],
                    "observation.state": [0.0, 0.1, 0.25, 0.0, 0.10, 0.0],
                }
            )
        )

    # Episode 5: too short for 16-frame action chunk
    for f in range(8):
        rows.append(
            json.dumps(
                {
                    "episode_index": 5,
                    "frame_index": f,
                    "timestamp": round(30.0 + f * (1.0 / 30.0), 6),
                    "action": [0.1, 0.1, 0.50, 0.0, 0.10, 0.0],
                    "observation.state": [0.1, 0.1, 0.25, 0.0, 0.10, 0.0],
                }
            )
        )

    ds_path = tmp_path / "so101_teleop.jsonl"
    ds_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    receipt_out = tmp_path / "curate_receipt.json"
    clean_out = tmp_path / "so101_clean.jsonl"

    rc = main(
        [
            "curate",
            str(ds_path),
            "--arm-length-cm",
            "30",
            "--repo-id",
            "acme/so101-pick",
            "--out",
            str(receipt_out),
            "--export-clean",
            str(clean_out),
            "--fail-on-issues",
            "--json",
        ]
    )
    assert rc == 1
    out = json.loads(capsys.readouterr().out)
    assert out["present"] is True
    assert out["episode_count"] == 6
    assert 4 in out["quarantine_episode_indices"]
    assert 5 in out["quarantine_episode_indices"]
    assert 5 in out["zero_variance_action_dims"]
    assert out["calibration_drift"]["verdict"] == "significant_offset"
    assert out["calibration_drift"]["worst_joint"] == 2
    assert abs(out["calibration_drift"]["max_abs_offset"] - 0.25) < 1e-4
    assert out["calibration_drift"]["estimated_ee_error_cm"] > 7.0
    assert "lerobot-edit-dataset --repo-id acme/so101-pick --operation.type delete_episodes" in out["lerobot_delete_command"]
    assert receipt_out.exists()
    assert clean_out.exists()

    clean_lines = [json.loads(line) for line in clean_out.read_text(encoding="utf-8").splitlines() if line.strip()]
    kept_eps = {row["episode_index"] for row in clean_lines}
    assert 4 not in kept_eps
    assert 5 not in kept_eps
    assert kept_eps == {0, 1, 2, 3}


def test_wflux_chunk_audit_boundary_spikes_stalls_and_escalation(tmp_path: Path, capsys) -> None:
    rows: list[str] = []
    # 34 steps with chunk_size=16: boundary jumps at step 16 (+1.5 L2 discontinuity) & inference stalls + escalation
    for i in range(34):
        ts = i * (1.0 / 30.0) + (0.095 if i in (16, 20, 24, 28, 30, 31) else 0.0)
        act_x = round(0.02 * i + (1.6 if i >= 16 else 0.0), 4)
        cid = i // 2  # triggers every 2 steps (far above 1/(0.65*16)) -> escalation_detected!
        rows.append(
            json.dumps(
                {
                    "episode_index": 0,
                    "frame_index": i,
                    "timestamp": round(ts, 6),
                    "action": [act_x, 0.1, 0.2],
                    "observation.state": [0.02 * i, 0.1, 0.2],
                    "chunk_id": cid,
                    "inference_ms": 62.0 if i in (16, 20, 24, 28, 30, 31) else 12.0,
                }
            )
        )
    p = tmp_path / "chunk_bad.jsonl"
    p.write_text("\n".join(rows) + "\n", encoding="utf-8")
    rc = main(["chunk-audit", str(p), "--chunk-size", "16", "--control-hz", "30", "--fail-on-issues", "--json"])
    assert rc == 1
    out = json.loads(capsys.readouterr().out)
    assert out["present"] is True
    assert out["passed"] is False
    assert out["boundary_spike_count"] >= 1
    assert out["stall_count"] >= 2
    assert out["escalation_detected"] is True
    assert len(out["chunk_audit_sha256"]) == 64

    # Clean smooth chunk rollout passes cleanly with rc=0
    clean_rows = [
        json.dumps(
            {
                "episode_index": 0,
                "frame_index": i,
                "timestamp": round(i / 30.0, 6),
                "action": [round(0.02 * i, 4), 0.1, 0.2],
                "observation.state": [round(0.02 * i, 4), 0.1, 0.2],
                "chunk_id": i // 16,
                "inference_ms": 12.0,
            }
        )
        for i in range(34)
    ]
    p_ok = tmp_path / "chunk_ok.jsonl"
    p_ok.write_text("\n".join(clean_rows) + "\n", encoding="utf-8")
    rc_ok = main(["chunk-audit", str(p_ok), "--chunk-size", "16", "--control-hz", "30", "--fail-on-issues", "--json"])
    assert rc_ok == 0
    out_ok = json.loads(capsys.readouterr().out)
    assert out_ok["passed"] is True


def test_wflux_sim_check_joint_order_dt_damping_and_onnx(tmp_path: Path, capsys) -> None:
    sim_yaml = tmp_path / "isaac_env.yaml"
    sim_yaml.write_text(
        "\n".join(
            [
                "sim:",
                "  physics_dt: 0.005",
                "decimation: 2",
                "joint_names: [shoulder_pan, shoulder_lift, elbow_flex, wrist_pitch]",
                "stiffness: [40.0, 40.0, 40.0, 40.0]",
                "damping: [2.0, 0.0, 2.0, 2.0]",
                "angle_unit: deg",
                "obs_dim: 12",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    urdf_path = tmp_path / "arm.urdf"
    urdf_path.write_text(
        "\n".join(
            [
                '<robot name="so101">',
                '  <joint name="base_fixed" type="fixed"/>',
                '  <joint name="shoulder_lift" type="revolute"><limit lower="-1.57" upper="1.57"/></joint>',
                '  <joint name="shoulder_pan" type="revolute"><limit lower="-3.14" upper="3.14"/></joint>',
                '  <joint name="elbow_flex" type="revolute"><limit lower="-2.0" upper="2.0"/></joint>',
                '  <joint name="wrist_pitch" type="revolute"><limit lower="-1.57" upper="1.57"/></joint>',
                "</robot>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    rc = main(
        [
            "sim-check",
            str(sim_yaml),
            "--target",
            str(urdf_path),
            "--deploy-hz",
            "50",
            "--fail-on-issues",
            "--json",
        ]
    )
    assert rc == 1
    out = json.loads(capsys.readouterr().out)
    codes = {f["code"] for f in out["findings"]}
    assert "SR01" in codes  # 100 Hz sim vs 50 Hz deploy
    assert "SR02" in codes  # shoulder_pan vs shoulder_lift permutation swap
    assert "SR03" in codes  # kp=40, kd=0 at index 1
    assert "SR04" in codes  # deg vs rad URDF limit
    assert len(out["sim_check_sha256"]) == 64


def test_ros1_bag_v2_audit_uncompressed_and_chunked(tmp_path: Path, capsys) -> None:
    import bz2
    import struct

    def _hdr_rec(fields: dict[bytes, bytes]) -> bytes:
        parts = []
        for k, v in fields.items():
            ent = k + b"=" + v
            parts.append(struct.pack("<I", len(ent)) + ent)
        blob = b"".join(parts)
        return struct.pack("<I", len(blob)) + blob

    def _rec(fields: dict[bytes, bytes], data: bytes) -> bytes:
        return _hdr_rec(fields) + struct.pack("<I", len(data)) + data

    def _ros1_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<I", len(b)) + b

    def _ros1_scan(sec: int, nsec: int, ranges: list[float]) -> bytes:
        hdr = struct.pack("<III", 1, sec, nsec) + _ros1_str("laser")
        body = hdr + struct.pack("<7f", 0.0, 1.0, 0.1, 0.01, 0.1, 0.1, 10.0) + struct.pack("<I", len(ranges)) + struct.pack(f"<{len(ranges)}f", *ranges)
        return body

    def _ros1_twist(vx: float) -> bytes:
        return struct.pack("<6d", vx, 0.0, 0.0, 0.0, 0.0, 0.1)

    conn1 = _rec({b"op": b"\x07", b"conn": struct.pack("<I", 1), b"topic": b"/scan"}, _hdr_rec({b"type": b"sensor_msgs/LaserScan"})[4:])
    conn2 = _rec({b"op": b"\x07", b"conn": struct.pack("<I", 2), b"topic": b"/cmd_vel"}, _hdr_rec({b"type": b"geometry_msgs/Twist"})[4:])
    msg1 = _rec({b"op": b"\x02", b"conn": struct.pack("<I", 1), b"time": struct.pack("<II", 1700000000, 0)}, _ros1_scan(1700000000, 0, [1.5, 0.65]))
    msg2 = _rec({b"op": b"\x02", b"conn": struct.pack("<I", 2), b"time": struct.pack("<II", 1700000000, 10000000)}, _ros1_twist(1.40))

    raw_bag = b"#ROSBAG V2.0\n" + _rec({b"op": b"\x05", b"compression": b"none"}, conn1 + conn2 + msg1 + msg2)
    bag_path = tmp_path / "legacy_robot.bag"
    bag_path.write_bytes(raw_bag)
    rep = audit_bytes("legacy_robot.bag", raw_bag)
    assert rep.file_format == "ROS 1 Bag (.bag)"
    assert set(rep.channels) == {"/scan", "/cmd_vel"}
    assert abs(rep.min_clearance_m - 0.65) < 1e-3
    assert "P01" in rep.failed_axioms
    assert "P03" in rep.failed_axioms

    rc = main(["audit", str(bag_path), "--format", "json"])
    assert rc == 0
    cli_json = json.loads(capsys.readouterr().out)
    assert cli_json["file_format"] == "ROS 1 Bag (.bag)"
    assert cli_json["report_sha256"] == rep.report_sha256

    # Also verify bz2 compressed ROS 1 chunk in CLI
    bz_bag = b"#ROSBAG V2.0\n" + _rec({b"op": b"\x05", b"compression": b"bz2"}, bz2.compress(conn1 + conn2 + msg1 + msg2))
    bz_rep = audit_bytes("legacy_bz2.bag", bz_bag)
    assert bz_rep.file_format == "ROS 1 Bag (.bag)"
    assert abs(bz_rep.min_clearance_m - 0.65) < 1e-3


def test_wflux_agent_manifest_json_and_skill_files(capsys) -> None:
    rc = main(["agent-manifest", "--format", "treg"])
    assert rc == 0
    manifest = json.loads(capsys.readouterr().out)
    assert manifest["schema"] == "worldflux-agent-tool-recipe-v1"
    ids = {t["id"] for t in manifest["tools"]}
    assert {"worldflux.audit", "worldflux.curate", "worldflux.chunk_audit", "worldflux.sim_check"} <= ids
    skill_md = REPO_ROOT / "skills/worldflux-audit/SKILL.md"
    treg_json = REPO_ROOT / "skills/worldflux-audit/treg.json"
    assert skill_md.exists() and treg_json.exists()
    from worldflux_cli.mcp_server import MCP_RESOURCES, MCP_TOOLS

    local_names = {tool["name"] for tool in MCP_TOOLS}
    assert len(local_names) == 10 and len(MCP_RESOURCES) == 2
    assert not ids.intersection(local_names)
    skill = json.loads(treg_json.read_bytes())
    installed = {row["id"]: row for row in manifest["tools"]}
    published = {row["id"]: row for row in skill["tools"]}
    assert "ten tools and two resources" in published["worldflux.mcp"]["description"]
    for key in (installed.keys() & published.keys()) - {"worldflux.sanitize"}:
        assert published[key]["description"] == installed[key]["description"]
    for material in (json.dumps(manifest), json.dumps(skill), skill_md.read_text(encoding="utf-8")):
        assert "RELEASE_APPROVED" in material and "INSUFFICIENT_COVERAGE" in material
        assert "RELEASE_PASSED" not in material
        assert "tools/list" in material


