"""Tests for 3-state log comparability, sidecar metadata, fault-window localization, and detector mutation benchmark."""

from __future__ import annotations

import json
from pathlib import Path
import sys

CLI_SRC = Path(__file__).resolve().parents[1] / "src"
if str(CLI_SRC) not in sys.path:
    sys.path.insert(0, str(CLI_SRC))

from worldflux_cli import audit_bytes, diff_reports  # noqa: E402
from worldflux_cli.cli import main as cli_main  # noqa: E402
from worldflux_cli.mutation_bench import _base_frames, _to_jsonl_bytes, run_detector_mutation_benchmark  # noqa: E402


def test_comparability_three_states_and_cli_exit_codes(tmp_path: Path, capsys) -> None:
    base_frames = _base_frames(40, dt=0.1, scenario_id="aisle_01")
    cond_frames = _base_frames(40, dt=0.1, scenario_id="aisle_01")
    for fr in cond_frames:
        fr["navigation"]["nearest_human_dist_m"] = 3.1
        fr["sensor_state"]["min_clearance_m"] = 3.1

    inc_frames = _base_frames(40, dt=0.1, scenario_id="loading_dock_99")

    base_p = tmp_path / "base.jsonl"
    cond_p = tmp_path / "cond.jsonl"
    inc_p = tmp_path / "inc.jsonl"
    base_p.write_bytes(_to_jsonl_bytes(base_frames))
    cond_p.write_bytes(_to_jsonl_bytes(cond_frames))
    inc_p.write_bytes(_to_jsonl_bytes(inc_frames))

    d_same = diff_reports(audit_bytes("base.jsonl", base_p.read_bytes()), audit_bytes("base2.jsonl", base_p.read_bytes()))
    assert d_same.comparability is not None
    assert d_same.comparability.status == "COMPARABLE"
    assert d_same.comparability.ci_status == "COMPARABLE"
    assert d_same.verdict == "CLEAN"

    d_cond = diff_reports(audit_bytes("base.jsonl", base_p.read_bytes()), audit_bytes("cond.jsonl", cond_p.read_bytes()))
    assert d_cond.comparability is not None
    assert d_cond.comparability.status == "CONDITIONAL"
    assert d_cond.comparability.ci_status == "CONDITIONAL"
    assert d_cond.verdict == "CLEAN"

    d_inc = diff_reports(audit_bytes("base.jsonl", base_p.read_bytes()), audit_bytes("inc.jsonl", inc_p.read_bytes()))
    assert d_inc.comparability is not None
    assert d_inc.comparability.status == "INCOMPARABLE"
    assert d_inc.comparability.ci_status == "INCONCLUSIVE"
    assert d_inc.comparability.missing_or_mismatched
    assert d_inc.verdict == "INCOMPARABLE"
    assert d_inc.regression_detected is False
    assert d_inc.regressed_axioms == []
    assert d_inc.fixed_axioms == []
    assert d_inc.coverage_lost_axioms == []
    assert d_inc.clearance_delta_m is None
    assert d_inc.pass_rate_delta_pct is None
    assert d_inc.collision_delta is None
    assert d_inc.axiom_diffs == []
    assert d_inc.localization is None

    # --fail-on regression should exit 0 on INCOMPARABLE (CI INCONCLUSIVE),
    # while --fail-on regression-or-incomparable exits 3.
    rc_reg = cli_main(["diff", str(base_p), str(inc_p), "--fail-on", "regression", "--format", "text"])
    out_reg = capsys.readouterr().out
    assert rc_reg == 0
    assert "INCOMPARABLE (CI: INCONCLUSIVE)" in out_reg
    assert "Missing/Mismatched:" in out_reg

    inc_html_p = tmp_path / "inc.html"
    rc_strict = cli_main([
        "diff", str(base_p), str(inc_p),
        "--fail-on", "regression-or-incomparable",
        "--sarif", str(tmp_path / "inc.sarif"),
        "--export-repro", str(tmp_path / "inc_repro.json"),
        "--report", str(inc_html_p),
        "--format", "text",
    ])
    out_strict = capsys.readouterr().out
    assert rc_strict == 3
    assert "INCOMPARABLE (CI: INCONCLUSIVE)" in out_strict
    assert "Shared gates:" in out_strict
    assert "scenario_id_mismatch" in out_strict
    inc_html = inc_html_p.read_text(encoding="utf-8")
    assert "INCONCLUSIVE (INCOMPARABLE)" in inc_html
    assert 'class="fail"' not in inc_html
    inc_sarif = json.loads((tmp_path / "inc.sarif").read_text(encoding="utf-8"))
    assert len(inc_sarif["runs"][0]["results"]) == 1
    assert inc_sarif["runs"][0]["results"][0]["ruleId"] == "WF-COMPARABILITY-INCONCLUSIVE"
    assert inc_sarif["runs"][0]["results"][0]["level"] == "warning"
    assert inc_sarif["runs"][0]["results"][0]["properties"]["non_gating"] is True
    assert inc_sarif["runs"][0]["results"][0]["properties"]["ci_policy_gating"] is True
    assert inc_sarif["runs"][0]["results"][0]["properties"]["ci_exit_code"] == 3
    inc_repro = json.loads((tmp_path / "inc_repro.json").read_text(encoding="utf-8"))
    assert inc_repro["verdict"] == "INCOMPARABLE"
    assert inc_repro["regressed_axioms"] == []
    assert inc_repro["coverage_lost_axioms"] == []
    assert inc_repro["affected_topics"] == []
    assert inc_repro["slice_window_sec"] is None
    assert inc_repro["baseline_samples"] == []
    assert inc_repro["candidate_samples"] == []

    # JSON output must never leak regressed/coverage_lost/clearance deltas when INCOMPARABLE
    rc_inc_json = cli_main(["diff", str(base_p), str(inc_p), "--fail-on", "regression-or-incomparable", "--format", "json"])
    inc_json = json.loads(capsys.readouterr().out)
    assert rc_inc_json == 3
    assert inc_json["verdict"] == "INCOMPARABLE"
    assert inc_json["regressed_axioms"] == []
    assert inc_json["fixed_axioms"] == []
    assert inc_json["coverage_lost_axioms"] == []
    assert inc_json["clearance_delta_m"] is None
    assert inc_json["pass_rate_delta_pct"] is None
    assert inc_json["collision_delta"] is None
    assert inc_json["axiom_diffs"] == []

    # CONDITIONAL regression must label scoped overlap clearly
    cond_reg_frames = _base_frames(40, dt=0.1, scenario_id="aisle_01")
    for idx, fr in enumerate(cond_reg_frames):
        fr["ts"] = round(1.5 + idx * 0.1, 4)
        fr["tick"] = fr["ts"]
        if idx >= 10:
            fr["navigation"]["nearest_human_dist_m"] = 0.4
            fr["sensor_state"]["min_clearance_m"] = 0.4
    cond_reg_p = tmp_path / "cond_reg.jsonl"
    cond_reg_p.write_bytes(_to_jsonl_bytes(cond_reg_frames))
    rc_cond_reg = cli_main(["diff", str(base_p), str(cond_reg_p), "--fail-on", "regression-or-incomparable", "--format", "text"])
    out_cond_reg = capsys.readouterr().out
    assert rc_cond_reg == 2
    assert "REGRESSION DETECTED" in out_cond_reg
    assert "Scoped Comparison:" in out_cond_reg


def test_sidecar_metadata_partial_window_and_assume_comparable(tmp_path: Path, capsys) -> None:
    base_frames = _base_frames(40, dt=0.1, scenario_id="")
    cand_frames = _base_frames(40, dt=0.1, scenario_id="")
    base_p = tmp_path / "base_sidecar.jsonl"
    cand_p = tmp_path / "cand_sidecar.jsonl"
    base_p.write_bytes(_to_jsonl_bytes(base_frames))
    cand_p.write_bytes(_to_jsonl_bytes(cand_frames))

    # Sidecar mismatch triggers INCOMPARABLE
    Path(f"{base_p}.meta.json").write_text(json.dumps({"map_id": "hall_east", "calibration_id": "cam_v1"}), encoding="utf-8")
    Path(f"{cand_p}.meta.json").write_text(json.dumps({"map_id": "hall_west", "calibration_id": "cam_v1"}), encoding="utf-8")
    rc_sidecar = cli_main(["diff", str(base_p), str(cand_p), "--fail-on", "regression-or-incomparable", "--format", "json"])
    out_sidecar = json.loads(capsys.readouterr().out)
    assert rc_sidecar == 3
    assert out_sidecar["verdict"] == "INCOMPARABLE"
    assert out_sidecar["comparability"]["ci_status"] == "INCONCLUSIVE"
    assert any("map_id" in m for m in out_sidecar["comparability"]["missing_or_mismatched"])

    # Partial window overlap marks CONDITIONAL with explicit compared_window_sec & excluded_ranges_sec
    partial_frames = _base_frames(40, dt=0.1, scenario_id="")
    for idx, fr in enumerate(partial_frames):
        fr["ts"] = round(1.5 + idx * 0.1, 4)
        fr["tick"] = fr["ts"]
    part_p = tmp_path / "partial.jsonl"
    part_p.write_bytes(_to_jsonl_bytes(partial_frames))
    Path(f"{cand_p}.meta.json").write_text(json.dumps({"map_id": "hall_east", "calibration_id": "cam_v1"}), encoding="utf-8")
    Path(f"{part_p}.meta.json").write_text(json.dumps({"map_id": "hall_east", "calibration_id": "cam_v1"}), encoding="utf-8")

    rc_part = cli_main(["diff", str(base_p), str(part_p), "--format", "text"])
    out_part = capsys.readouterr().out
    assert rc_part == 0
    assert "Comparability: CONDITIONAL" in out_part
    assert "Scoped Comparison:" in out_part

    # Long legacy run can be explicitly overridden by human via --assume-comparable
    long_frames = _base_frames(130, dt=0.1, scenario_id="")
    long_p = tmp_path / "long_legacy.jsonl"
    long_p.write_bytes(_to_jsonl_bytes(long_frames))
    rc_assume = cli_main(["diff", str(base_p), str(long_p), "--assume-comparable", "--format", "json"])
    out_assume = json.loads(capsys.readouterr().out)
    assert rc_assume == 0
    assert out_assume["comparability"]["status"] == "CONDITIONAL"
    assert out_assume["comparability"]["assumed_comparable_by_user"] is True


def test_localization_and_export_repro_slice(tmp_path: Path, capsys) -> None:
    base_frames = _base_frames(40, dt=0.1, scenario_id="aisle_04")
    reg_frames = _base_frames(40, dt=0.1, scenario_id="aisle_04")
    for i in range(18, 25):
        reg_frames[i]["sensor_state"]["rgb_glare_active"] = True
        reg_frames[i]["navigation"]["ego_speed_mps"] = 1.48
        reg_frames[i]["navigation"]["nearest_human_dist_m"] = 0.58
        reg_frames[i]["sensor_state"]["min_clearance_m"] = 0.58

    base_p = tmp_path / "base.jsonl"
    reg_p = tmp_path / "reg.jsonl"
    repro_p = tmp_path / "repro_slice.json"
    html_p = tmp_path / "diff.html"
    base_p.write_bytes(_to_jsonl_bytes(base_frames))
    reg_p.write_bytes(_to_jsonl_bytes(reg_frames))

    rc = cli_main(
        [
            "diff",
            str(base_p),
            str(reg_p),
            "--fail-on",
            "regression-or-incomparable",
            "--export-repro",
            str(repro_p),
            "--report",
            str(html_p),
            "--format",
            "json",
        ]
    )
    out = json.loads(capsys.readouterr().out)
    assert rc == 2
    assert out["verdict"] == "REGRESSION_DETECTED"
    assert out["comparability"]["status"] == "COMPARABLE"
    loc = out["localization"]
    assert loc is not None
    assert loc["window_start_sec"] <= 2.4 and loc["window_end_sec"] >= 1.8
    assert "correlated preceding candidates (not causal proof)" in loc["explanation"]
    assert any("glare" in ev.lower() or "clearance" in ev.lower() for ev in loc["preceding_events"])

    repro = json.loads(repro_p.read_text(encoding="utf-8"))
    assert repro["schema"] == "worldflux.minimal_repro.v1"
    assert 0 < len(repro["candidate_samples"]) < len(reg_frames)
    assert all(0.7 <= s["sec"] <= 3.6 for s in repro["candidate_samples"])
    html_txt = html_p.read_text(encoding="utf-8")
    assert "Comparability Gate: COMPARABLE" in html_txt
    assert "Fault-Window Localization (Correlated Candidates, Not Causal Proof):" in html_txt


def test_detector_mutation_benchmark_thresholds() -> None:
    receipt = run_detector_mutation_benchmark()
    summary = receipt["summary"]
    assert summary["total_cases"] == 28
    assert summary["valid_pair_coverage_rate"] == 1.0
    assert summary["benign_false_block_rate"] == 0.0
    assert summary["recall"] >= 0.90
    assert summary["precision"] >= 0.90
    assert summary["false_positive_rate"] == 0.0
    assert summary["incomparable_rejection_rate"] == 1.0
    assert summary["localization_hit_rate"] >= 0.90
    assert summary["worldflux_lift_over_naive_cases"] > 0
    assert summary["all_passed"] is True
