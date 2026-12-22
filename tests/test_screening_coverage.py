"""Fleet score and remediation screens keep missing data distinct from physical zero."""

from __future__ import annotations

import json

import pytest

from worldflux_cli.cli import run_cli
from worldflux_cli.mcap_parser import _merge_simultaneous_ros2_frames


def _run(capsys, expected, *args):
    assert run_cli([str(v) for v in args]) == expected
    return json.loads(capsys.readouterr().out)


def _write(path, *rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def test_complete_low_and_measured_zero_hazard_keep_original_formula(tmp_path, capsys):
    safe = _write(tmp_path / "safe.jsonl", {"speed_mps": 0, "clearance_m": 2, "collision": False})
    zero = _write(tmp_path / "zero.jsonl", {"speed_mps": 0, "clearance_m": 0, "collision": False})
    low = _run(capsys, 0, "risk-score", safe, "--fail-above", "0")
    assert low["status"] == "SCORED"
    assert low["risk_score"] == 0 and low["risk_band"] == "LOW_RISK"
    assert low["points"] == {"failed_files": 0, "p02": 0, "clearance": 0}
    measured = _run(capsys, 2, "risk-score", zero, "--fail-above", "15")
    assert measured["worst_clearance_m"] == 0 and measured["total_collisions"] == 1
    assert measured["points"] == {"failed_files": 40, "p02": 17.5, "clearance": 25}
    assert measured["risk_score"] == 82.5 and measured["risk_band"] == "CRITICAL_RISK"
    fleet = _run(capsys, 0, "risk-score", safe, zero, "--fail-above", "62.5")
    assert fleet["risk_score"] == 62.5 and fleet["risk_band"] == "HIGH_RISK"
    assert _run(capsys, 2, "risk-score", safe, zero, "--fail-above", "62.499") == fleet


@pytest.mark.parametrize(
    "sparse",
    [
        {"speed_mps": 0.2},
        {"clearance_m": 0.9},
        {"jerk_mps3": 1},
        {"collision": True, "speed_mps": 0.1},
        {"frame_index": 0, "action": [0.25, 0.5]},
    ],
)
def test_sparse_measurement_in_one_or_several_logs_cannot_earn_a_band(tmp_path, capsys, sparse):
    complete = {"speed_mps": 0, "clearance_m": 1}
    a = _write(tmp_path / "a.jsonl", complete)
    b = _write(tmp_path / "b.jsonl", sparse)
    mixed = _write(tmp_path / "mixed.jsonl", complete, sparse)
    for paths in ((b,), (a, b), (mixed,)):
        data = _run(capsys, 0, "risk-score", *paths)
        assert data["status"] == "INSUFFICIENT_COVERAGE"
        assert data["risk_band"] is None and data["risk_score"] is None
        assert data["coverage"]["reasons"]
        if "clearance_m" not in sparse:
            assert data["points"]["clearance"] is None
        assert _run(capsys, 2, "risk-score", *paths, "--fail-above", "100") == data


@pytest.mark.parametrize("limit", ["NaN", "Infinity", "-0.01", "100.1"])
def test_invalid_score_threshold_never_disables_ci_gate(tmp_path, capsys, limit):
    p = _write(tmp_path / "a.jsonl", {"speed_mps": 0, "clearance_m": 0})
    assert run_cli(["risk-score", str(p), "--fail-above", limit]) == 2
    assert "--fail-above" in capsys.readouterr().err


def test_bad_input_suppresses_band_even_if_every_decoded_frame_has_measurements(tmp_path, capsys):
    path = tmp_path / "partial.jsonl"
    path.write_bytes(b'{"speed_mps":0.1,"clearance_m":1.8}\n{invalid\n')
    risk = _run(capsys, 2, "risk-score", path, "--fail-above", "100")
    assert risk["coverage"]["incomplete_files"] == 1 and risk["risk_band"] is None
    plan = _run(capsys, 2, "harden-plan", path, "--fail-on", "unready", "--format", "json")
    assert plan["overall_readiness"] == "INSUFFICIENT_COVERAGE"
    assert plan["remediation_plan"] == []


def test_carried_forward_ros_values_are_counted_separately():
    rows = [
        {"timestamp": 1.00, "navigation": {"ego_speed_mps": 0.3}},
        {"timestamp": 1.05, "sensor_state": {"min_clearance_m": 1.5}},
        {"timestamp": 1.10, "navigation": {"ego_speed_mps": 0.3}},
    ]
    held = {"speed": 0, "clearance": 0}
    merged = _merge_simultaneous_ros2_frames(rows, {0, 1, 2}, held=held)
    assert held == {"speed": 1, "clearance": 1}
    assert merged[2]["sensor_state"]["min_clearance_m"] == 1.5


def test_harden_plan_uses_only_observed_points_and_marks_partial_rankings(tmp_path, capsys):
    sparse = _write(tmp_path / "sparse.jsonl", {"jerk_mps3": 1})
    data = _run(capsys, 0, "harden-plan", sparse, "--format", "json")
    assert data["overall_readiness"] == data["coverage_status"] == "INSUFFICIENT_COVERAGE"
    assert len(data["incomplete_regimes"]) == 4
    for row in data["all_regimes"]:
        assert row["min_clearance_m"] is None and row["clearance_deficit_m"] is None
        assert row["unsafe_collision_count"] is None and row["max_speed_mps"] is None
        assert row["severity_score"] is None and row["observed_points"] == 0
        assert row["points"] == {"failed_checks": 0, "clearance": None, "speed": None, "p02": None}
    assert run_cli(["harden-plan", str(sparse), "--format", "markdown", "--fail-on", "unready"]) == 2
    markdown = capsys.readouterr().out
    assert "INSUFFICIENT_COVERAGE" in markdown and "PRODUCTION_READY" not in markdown
    assert "0.80 m" not in markdown and "0.00 m" not in markdown

    failed = _write(tmp_path / "failed.jsonl", {"jerk_mps3": 9})
    detected = _run(capsys, 2, "harden-plan", failed, "--format", "json", "--fail-on", "unready")
    assert detected["overall_readiness"] == "NEEDS_HARD_NEGATIVE_TRAINING"
    assert detected["coverage_status"] == "INSUFFICIENT_COVERAGE"
    assert all(row["observed_points"] == 100 for row in detected["remediation_plan"])


def test_complete_positive_hardening_control_and_actual_gap(tmp_path, capsys):
    healthy = tmp_path / "healthy.jsonl"
    assert run_cli(["sample", "--preset", "hardened-vla", "--out", str(healthy)]) == 0
    capsys.readouterr()
    plan = _run(capsys, 0, "harden-plan", healthy, "--format", "json", "--fail-on", "unready")
    assert plan["coverage_status"] == "COMPLETE" and plan["overall_readiness"] == "PRODUCTION_READY"
    assert all(row["severity_score"] == 0 for row in plan["all_regimes"])
    zero = _write(tmp_path / "zero.jsonl", {"speed_mps": 0, "clearance_m": 0})
    plan = _run(capsys, 2, "harden-plan", zero, "--format", "json", "--fail-on", "unready")
    assert all(row["clearance_deficit_m"] == 0.8 for row in plan["all_regimes"])
    assert all(row["points"]["clearance"] == 80 for row in plan["all_regimes"])
