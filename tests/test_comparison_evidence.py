"""Cross-runtime comparison evidence, minimum coverage and CI output controls."""

from __future__ import annotations

import json
from pathlib import Path
import runpy

import pytest

from worldflux_cli import audit_bytes, diff_reports
from worldflux_cli.cli import run_cli
from worldflux_cli.comparison import gate_overlap
from worldflux_cli.evaluator import build_minimal_repro_slice


def _rows(**fields):
    return [
        {
            "timestamp": index / 10,
            "speed_mps": 0.2,
            "clearance_m": 2,
            "collision": False,
            "jerk_mps3": 0.2,
            **fields,
        }
        for index in range(21)
    ]


def _raw(rows, **header):
    if header:
        return json.dumps({**header, "frames": rows}).encode()
    return "".join(json.dumps(row) + "\n" for row in rows).encode()


def _pair(tmp_path, baseline, candidate):
    a, b = tmp_path / "base.jsonl", tmp_path / "candidate.jsonl"
    a.write_bytes(_raw(baseline))
    b.write_bytes(_raw(candidate))
    return a, b


def _gate(capsys, baseline, candidate, minimum, expected, *extra):
    assert (
        run_cli(
            [
                "gate",
                str(candidate),
                "--baseline",
                str(baseline),
                "--perturb",
                "wet-floor",
                "--min-evaluated",
                str(minimum),
                *extra,
            ]
        )
        == expected
    )
    return json.loads(capsys.readouterr().out)


def test_comparisons_beyond_the_published_mutation_set():
    script = Path(__file__).parents[1] / "examples" / "verify_comparison.py"
    controls = runpy.run_path(str(script))["verify"]()
    assert len(controls) == 51
    assert sum("gate_exit" in row for row in controls) == 50


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        ([], [], False),
        (["P01"], ["P01"], True),
        (["P01", "P02"], ["P01", "P03"], True),
        (["P01", "P02", "P03"], ["P01", "P04", "P05"], False),
        (["P01", "P02", "P03", "P04"], ["P01", "P02", "P05", "P06"], True),
    ],
)
def test_shared_gate_floor_is_symmetric(first, second, expected):
    assert gate_overlap(first, second)[1] is expected
    assert gate_overlap(second, first)[1] is expected


def test_unrelated_candidate_changes_are_not_attributed_and_legacy_evidence_is_unchanged():
    from worldflux_cli.evaluator import POLICY_PROFILES
    from worldflux_cli.mod_gate import evaluate_substantial_modification

    a = b'{"scenario_id":"A","clearance_m":2,"speed_mps":0.3}\n'
    b = b'{"scenario_id":"B","clearance_m":0.1,"speed_mps":0.3}\n'
    for first, second in ((a, b), (b, a)):
        report = diff_reports(audit_bytes("a.jsonl", first), audit_bytes("b.jsonl", second))
        assert report.verdict == "INCOMPARABLE"
        assert report.regressed_axioms == report.fixed_axioms == report.coverage_lost_axioms == []
        assert report.axiom_diffs == [] and report.clearance_delta_m is None
    legacy = evaluate_substantial_modification(a, b, "a.jsonl", "b.jsonl", POLICY_PROFILES["iso15066"])
    assert legacy.evidence_sha256 == "f033938760f8e290cae1eae3a911ced083e595ba4aac92f2b3682dc70dd5120e"


def test_output_aliases_protect_logs_and_comparison_metadata(tmp_path, capsys):
    a, b = _pair(tmp_path, _rows(), _rows())
    side = Path(f"{a}.meta.json")
    side.write_bytes(b'{"map_id":"A"}')
    link = tmp_path / "alias.json"
    link.hardlink_to(a)
    files = {path: path.read_bytes() for path in (a, b, side)}
    for command in (
        ["gate", str(b), "--baseline", str(a), "--json", str(side)],
        ["diff", str(a), str(b), "--report", str(b)],
        ["pr-comment", str(a), str(b), "--out", str(link)],
    ):
        assert run_cli(command) == 2
        assert "different files" in capsys.readouterr().err
        assert all(path.read_bytes() == before for path, before in files.items())


def test_gate_requires_shared_evidence_independent_of_candidate_pass(tmp_path, capsys):
    a, b = _pair(tmp_path, [{"jerk_mps3": 0.2} for _ in range(21)], _rows())
    html = tmp_path / "gate.html"
    blocked = _gate(capsys, a, b, 2, 2, "--report", str(html))
    assert blocked["verdict"] == "INSUFFICIENT_COVERAGE"
    assert blocked["pr_diff"]["common_gates"] == ["P06"]
    assert not blocked["pr_diff"]["regression_detected"]
    assert blocked["pr_diff"]["comparability"]["status"] == "CONDITIONAL"
    assert "INSUFFICIENT_COVERAGE" in html.read_text(encoding="utf8")
    assert "Only 1/2" in blocked["remediation_hint"]
    assert _gate(capsys, a, b, 1, 0)["verdict"] == "RELEASE_APPROVED"


def test_comparison_conflict_blocks_release_and_suppresses_attribution_everywhere(
    tmp_path, capsys, monkeypatch
):
    a, b = _pair(tmp_path, _rows(scenario_id="PRIVATE_A"), _rows(scenario_id="PRIVATE_B"))
    html = tmp_path / "gate.html"
    blocked = _gate(capsys, a, b, 1, 2, "--report", str(html))
    assert blocked["verdict"] == "RELEASE_BLOCKED"
    assert blocked["pr_diff"]["verdict"] == "INCOMPARABLE"
    assert not blocked["pr_diff"]["regression_detected"]
    assert all("regression:" not in reason for reason in blocked["blocking_reasons"])
    assert "RELEASE_BLOCKED" in html.read_text(encoding="utf8")
    assert "Use one scenario" in blocked["remediation_hint"]

    changed = _rows(scenario_id="PRIVATE_B")
    changed[7]["clearance_m"] = 0.1
    b.write_bytes(_raw(changed))
    repro = tmp_path / "slice.json"
    summary = tmp_path / "summary.md"
    env = tmp_path / "job.txt"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    monkeypatch.setenv("GITHUB_OUTPUT", str(env))
    args = [str(a), str(b), "--fail-on", "regression-or-incomparable"]
    assert (
        run_cli(
            [
                "diff",
                *args,
                "--assume-comparable",
                "--report",
                str(html),
                "--export-repro",
                str(repro),
                "--github-summary",
            ]
        )
        == 3
    )
    report = json.loads(capsys.readouterr().out)
    assert report["verdict"] == "INCOMPARABLE" and report["localization"] is None
    assert report["clearance_delta_m"] is None and report["collision_delta"] is None
    assert report["regressed_axioms"] == report["axiom_diffs"] == []
    assert not json.loads(repro.read_text())["candidate_samples"]
    assert "passed=false" in env.read_text() and "ci_status=INCONCLUSIVE" in env.read_text()
    assert all("PRIVATE_" not in p.read_text(encoding="utf8") for p in (html, repro, summary))
    assert "REGRESSED" not in html.read_text(encoding="utf8")
    assert "PRIVATE_" not in json.dumps(report) and "timeline" not in report["baseline"]
    assert run_cli(["pr-comment", *args, "--format", "json"]) == 3
    comment = json.loads(capsys.readouterr().out)
    assert comment["verdict"] == "INCOMPARABLE" and comment["regressed_axioms"] == []
    assert "CLEAN / IMPROVED" not in comment["markdown"]


def test_one_sided_and_explicit_sidecar_conflicts(tmp_path, capsys):
    a, b = _pair(tmp_path, _rows(), _rows())
    meta = tmp_path / "selected.json"
    meta.write_text('{"robot_id":"A"}')
    args = ["--candidate-meta", str(meta)]
    assert _gate(capsys, a, b, 1, 0, *args)["pr_diff"]["comparability"]["status"] == "CONDITIONAL"
    a.write_bytes(_raw(_rows(robot_id="B")))
    assert _gate(capsys, a, b, 1, 2, *args)["pr_diff"]["verdict"] == "INCOMPARABLE"
    for malformed in ("not JSON", "[]", '{"robot_id":"a","robot_id":"b"}'):
        meta.write_text(malformed)
        assert run_cli(["diff", str(a), str(b), *args]) == 2
        assert "sidecar" in capsys.readouterr().err


def test_blank_and_malformed_identities_are_distinct():
    baseline = audit_bytes("a", _raw(_rows()))
    for value in (None, "  ", "unknown", "N/A"):
        assert (
            diff_reports(baseline, audit_bytes("b", _raw(_rows(robot_id=value)))).comparability.status
            == "COMPARABLE"
        )
    for value in (False, [], {"id": "A"}, 2.5):
        assert (
            diff_reports(baseline, audit_bytes("b", _raw(_rows(robot_id=value)))).verdict == "INCOMPARABLE"
        )
    wrapped = audit_bytes("b", _raw(_rows(map_id="X"), metadata={"map_id": "Y"}))
    assert diff_reports(baseline, wrapped).verdict == "INCOMPARABLE"


def test_localization_ignores_unobserved_clearance_and_uses_actual_clock():
    base = _rows()
    candidate = _rows()
    candidate[0].pop("clearance_m")
    candidate[14]["clearance_m"] = 0.35
    for row in (base[14], candidate[14]):
        row["timestamp"] = 1.425
    diff = diff_reports(audit_bytes("a", _raw(base)), audit_bytes("b", _raw(candidate)))
    assert diff.verdict == "REGRESSION_DETECTED"
    assert diff.comparability.initial_clearance_delta_m is None
    assert diff.localization.peak_tick_sec == 1.425
    assert diff.localization.primary_metric == "clearance_m"
    assert build_minimal_repro_slice(diff, pad_sec=2)["candidate_samples"][0]["clearance_m"] is None


def test_plain_jerk_regression_does_not_synthesize_zero_clearance_or_speed(tmp_path, capsys):
    a, b = _pair(tmp_path, [{"jerk_mps3": 1}], [{"jerk_mps3": 10}])
    html = tmp_path / "comparison.html"
    assert run_cli(["diff", str(a), str(b), "--report", str(html), "--fail-on", "regression"]) == 2
    report = json.loads(capsys.readouterr().out)
    assert report["clearance_delta_m"] is None and report["collision_delta"] is None
    assert report["localization"]["primary_metric"] == "failed_checks"
    assert "Clearance Delta: unavailable" in html.read_text(encoding="utf8")
    assert run_cli(["diff", str(b), str(a), "--format", "text", "--fail-on", "regression"]) == 0
    result = capsys.readouterr().out
    assert "FIXED" in result and "Clearance=unavailable" in result


@pytest.mark.parametrize(
    ("ratio", "expected"),
    [(1.35, "COMPARABLE"), (1.35001, "CONDITIONAL"), (2.5, "CONDITIONAL"), (2.50001, "INCOMPARABLE")],
)
def test_drift_thresholds_use_unrounded_measurements(ratio, expected):
    a, b = _rows(), _rows()
    for first, second in zip(a, b):
        first["timestamp"] /= 4
        second["timestamp"] = first["timestamp"] * ratio
    result = diff_reports(audit_bytes("a", _raw(a)), audit_bytes("b", _raw(b)))
    assert result.comparability.status == expected


def test_overflowing_frequency_does_not_approve_or_emit_nonfinite_json():
    report = audit_bytes("tiny.jsonl", _raw([dict(timestamp=t, speed_mps=1) for t in (0, 1e-320)]))
    assert report.sample_rate_hz == 0
    assert "invalid_timestamp" in report.context.problems
    assert diff_reports(report, report).verdict == "INCOMPARABLE"
    json.dumps(report.to_dict(), allow_nan=False)


def test_overflowing_clock_ratios_preserve_mismatch_and_emit_json_null():
    def recording(end):
        return audit_bytes("x", _raw([dict(timestamp=t, speed_mps=1) for t in (0, end)]))

    diff = diff_reports(recording(1e-307), recording(1000))
    assert diff.verdict == "INCOMPARABLE"
    assert {"duration_mismatch", "sample_rate_mismatch"} <= set(diff.comparability.blockers)
    assert diff.comparability.duration_ratio is diff.comparability.sample_rate_ratio is None
    json.dumps(diff.to_dict(), allow_nan=False)
