"""Distinguish corroborated defects from statistical tails and valid control modes."""

import contextlib
import io
import json
import math
from pathlib import Path
import shutil
import subprocess

import pytest

from worldflux_cli.cli import run_cli
from worldflux_cli.curation import _population_stddev, curate_frames
from worldflux_cli.lerobot_audit import audit_lerobot_dataset_checks


def _triage():
    rows = []
    for ep in range(10):
        for i in range(8 if ep == 9 else 32):
            value = round((1.6 if ep == 8 else 1.0) * i / 100, 4)
            a = [value, 0.0]
            rows.append(
                {
                    "episode_index": ep,
                    "frame_index": i,
                    "timestamp": round(i / 30, 7),
                    "action": a,
                    "observation.state": a.copy(),
                }
            )
    return rows


def _run(path, *options):
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        code = run_cli(["curate", str(path), "--json", *options])
    return code, json.loads(output.getvalue())


def _fixture(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf8")
    return path


def test_unusual_outlier_is_reviewed_and_kept(tmp_path):
    path = _fixture(tmp_path / "triage.jsonl", _triage())
    clean = tmp_path / "clean.jsonl"
    code, result = _run(path, "--fail-on-issues", "--export-clean", str(clean))
    assert code == 1 and result["verdict"] == "FAIL"
    assert result["quarantine_episode_indices"] == [9]
    assert result["review_episode_indices"] == [8]
    assert result["matched_constant_dims"] == [1]
    assert result["zero_variance_action_dims"] == result["zero_variance_state_dims"] == [1]
    assert 8 in result["keep_episode_indices"]
    assert {json.loads(row)["episode_index"] for row in clean.read_text().splitlines()} == set(
        range(9)
    )
    assert "8" not in result["lerobot_delete_command"]

    _fixture(path, [row for row in _triage() if row["episode_index"] != 9])
    code, report = _run(path, "--fail-on-issues")
    assert code == 0 and report["verdict"] == "REVIEW"
    assert not report["lerobot_delete_command"]
    assert _run(path, "--fail-on-review")[0] == 1


def test_matching_hold_and_mild_variation_are_information_only(tmp_path):
    rows = []
    for ep in range(5):
        for i in range(32):
            action = [ep * 0.5 + (1.2 if ep == 4 else 1) * i / 100, 0.0]
            rows.append(
                {
                    "episode_index": ep,
                    "frame_index": i,
                    "timestamp": i / 30,
                    "action": action,
                    "observation.state": action,
                }
            )
    path = _fixture(tmp_path / "mild.jsonl", rows)
    code, report = _run(path, "--fail-on-review")
    assert code == 0 and report["verdict"] == "PASS"
    assert report["matched_constant_dims"] == [1]
    assert report["review_episode_indices"] == []
    assert report["quarantine_episode_indices"] == []
    moving = next(r for r in report["episodes"] if r["episode_index"] == 4)
    assert "peak_velocity_outlier" in moving["notices"]


def test_duplicate_scan_cap_marks_the_report_incomplete(tmp_path, monkeypatch):
    from worldflux_cli import lerobot_audit

    monkeypatch.setattr(lerobot_audit, "_MAX_PAIR_CHECKS", 1)
    output = tmp_path / "clean.jsonl"
    path = _fixture(tmp_path / "many.jsonl", _triage())
    code, report = _run(path, "--export-clean", str(output))
    assert code == 1 and report["verdict"] == "INCOMPLETE"
    assert not report["lerobot_delete_command"] and not output.exists()
    assert any(
        f["metrics"].get("subtype") == "duplicate_search_limit"
        for f in report["dataset_checks"]["findings"]
    )


@pytest.mark.parametrize("feedback_lag,expected", [(0, []), (1, []), (8, [0])])
def test_untracked_command_step_uses_feedback_not_parked_axis(feedback_lag, expected):
    rows = []
    for i in range(34):
        rows.append(
            {
                "episode_index": 0,
                "frame_index": i,
                "timestamp": i / 30,
                "action": [i * 0.02 + (1.6 if i >= 16 else 0), 0.1],
                "observation.state": [i * 0.02 + (1.6 if i >= 16 + feedback_lag else 0), 0.1],
            }
        )
    report = curate_frames(rows, file_name="step.jsonl")
    assert report["matched_constant_dims"] == [1]
    assert report["quarantine_episode_indices"] == expected
    if expected:
        assert report["episodes"][0]["reasons"] == ["untracked_command_step"]
        assert report["episodes"][0]["peak_velocity_frame"] == 16


def test_mild_jerk_from_intentional_hold_is_not_a_velocity_jump():
    rows = []
    for ep in range(8):
        for i in range(64):
            t = i
            if ep == 3 and i >= 16:
                t = max(16, i - 15)
            a = [math.sin(t * 0.12), math.cos(t * 0.12)]
            rows.append(
                {
                    "action": a,
                    "observation.state": a,
                    "timestamp": i / 20,
                    "frame_index": i,
                    "episode_index": ep,
                }
            )
    result = curate_frames(rows, file_name="hold.jsonl")
    assert 3 not in result["quarantine_episode_indices"]
    assert next(e for e in result["episodes"] if e["episode_index"] == 3)["motionless_frac"] > 0.20


def test_impact_and_invalid_values_are_localized_separately(tmp_path):
    rows = _triage()
    rows[2 * 32 + 11]["action"][0] = 5
    rows[4 * 32 + 7]["action"][0] = float("nan")
    report = curate_frames(rows, file_name="events.jsonl")
    by_ep = {e["episode_index"]: e for e in report["episodes"]}
    assert "peak_velocity_outlier" in by_ep[2]["reasons"]
    assert by_ep[2]["peak_velocity_frame"] in (11, 12)
    assert by_ep[2]["peak_velocity_dim"] == 0
    assert by_ep[4]["reasons"] == ["nan_inf_values"]
    assert report["invalid_samples"] == [
        {
            "episode_index": 4,
            "frame_index": 7,
            "field": "action",
            "dimensions": [0],
            "row_index": 135,
        }
    ]


def _named_dataset(root, *, mode="position", fps=20, defect=None):
    metadata = root / "meta"
    metadata.mkdir(parents=True)
    labels = ["shoulder", "elbow", "gripper"]
    action_labels = labels + ["base.velocity"] if mode == "velocity" else labels
    info = {
        "fps": fps,
        "features": {
            "action": {"names": action_labels, "shape": [len(action_labels)]},
            "observation.state": {"names": labels, "shape": [3]},
        },
    }
    rows = []
    for ep in range(6):
        for i in range(60):
            phase = i * 0.27 + ep * 0.41
            current = [math.sin(phase), math.cos(phase), math.sin(i * 1.8 + ep)]
            action = current.copy()
            if mode == "delta":
                nxt = [math.sin(phase + 0.27), math.cos(phase + 0.27), math.sin((i + 1) * 1.8 + ep)]
                action = [n - c for n, c in zip(nxt, current)]
            if mode == "velocity":
                # Only the base keeps moving throughout this interval.
                if ep == 3 and i >= 20:
                    current = rows[-1]["observation.state"]
                    action = current.copy()
                action.append(0.8 if ep == 3 and i >= 20 else 0.0)
            if defect == "offset":
                action[0] += 0.5
            if defect == "frozen_sensor" and ep == 2:
                current[1] = 0.0
            if defect == "frozen_command" and ep == 2:
                action[1] = 0.0
            if defect == "clipping":
                action[0] = min(action[0], 0.72)
            if mode != "delta":
                action[2] = current[2] = float(i >= 12)
            time = i / 20
            if defect == "duplicate" and ep == 2 and i == 15:
                time = 14 / 20
            if defect == "jitter" and ep == 2 and i % 2:
                time += 0.0125
            rows.append(
                {
                    "episode_index": ep,
                    "frame_index": i,
                    "timestamp": time,
                    "action": action,
                    "observation.state": current,
                }
            )
    (metadata / "info.json").write_text(json.dumps(info), encoding="utf8")
    _fixture(root / "frame.jsonl", rows)
    return rows


@pytest.mark.parametrize("mode", ["delta", "velocity"])
def test_command_convention_is_considered_before_quarantine(tmp_path, mode):
    rows = _named_dataset(tmp_path, mode=mode)
    report = curate_frames(rows, file_name="motion.jsonl", dataset_dir=tmp_path)
    assert not report["quarantine_episode_indices"]
    checks = report["dataset_checks"]
    if mode == "delta":
        assert checks["action_space"] == "delta"
        assert not any(f["code"] == "LR04" for f in checks["findings"])
        assert report["calibration_drift"]["verdict"] == "not_evaluated"
    else:
        assert checks["velocity_command_dims"] == [3]
        assert 3 not in checks["detected_gripper_dims"]
        assert not next(e for e in report["episodes"] if e["episode_index"] == 3)["motionless_frac"]


@pytest.mark.parametrize(
    "defect,subtype",
    [
        ("offset", "systematic_position_offset"),
        ("frozen_command", "constant_paired_signal"),
        ("frozen_sensor", "constant_paired_signal"),
        ("jitter", "timestamp_grid"),
    ],
)
def test_motion_evidence_points_to_channel_and_episode(tmp_path, defect, subtype):
    _named_dataset(tmp_path, defect=defect)
    _, result = _run(tmp_path, "--no-video")
    finding = next(
        f for f in result["dataset_checks"]["findings"] if f["metrics"].get("subtype") == subtype
    )
    example = finding["examples"][0]
    assert finding["severity"] == "WARN"
    if defect == "offset":
        assert example["joint"] == "shoulder"
        assert example["median_command_minus_state"] == pytest.approx(0.5)
    else:
        assert example["episode_index"] == 2
        assert example["file"] == "frame.jsonl" and example["row_in_file"] >= 120
        if defect.startswith("frozen"):
            assert example["joint"] == "elbow"
            assert example["field"] == (
                "action" if defect == "frozen_command" else "observation.state"
            )


def test_clock_and_clipping_boundaries(tmp_path):
    rows = _named_dataset(tmp_path, defect="clipping")
    report = curate_frames(rows, file_name="motion.jsonl", dataset_dir=tmp_path)
    assert report["saturated_action_dims"] == [0]
    for row in rows:
        row["timestamp"] = row["frame_index"] / 22
    checks = audit_lerobot_dataset_checks(rows, dataset_dir=tmp_path, fps_tolerance_pct=10)
    assert not any(f["code"] == "LR01" for f in checks["findings"])
    rows[5]["timestamp"] = rows[4]["timestamp"]
    checks = audit_lerobot_dataset_checks(rows, dataset_dir=tmp_path)
    finding = next(f for f in checks["findings"] if f["code"] == "LR05")
    assert finding["examples"][0]["frame_index"] == 5
    assert "frame_drop_gap" in checks["extra_quarantine_reasons"][0]


def test_moment_drift_without_range_drift(tmp_path):
    import statistics

    rows = _named_dataset(tmp_path)
    values = list(zip(*(r["action"] for r in rows)))
    stats = {
        "action": {
            "min": list(map(min, values)),
            "max": list(map(max, values)),
            "mean": list(map(statistics.mean, values)),
            "std": list(map(statistics.pstdev, values)),
        }
    }
    stats["action"]["std"][0] *= 1.2
    (tmp_path / "meta/stats.json").write_text(json.dumps(stats), encoding="utf8")
    checks = audit_lerobot_dataset_checks(rows, dataset_dir=tmp_path)
    finding = next(f for f in checks["findings"] if f["code"] == "LR02")
    assert finding["metrics"]["subtype"] == "normalization_moment_drift"
    assert finding["examples"][0]["dim"] == 0 and finding["examples"][0]["stat"] == "std"


def test_triage_digest_matches_browser_with_static_joints_and_clock_reset():
    if not shutil.which("node"):
        pytest.skip("Browser parity requires Node")
    rows = _triage()
    rows[5]["timestamp"] = rows[4]["timestamp"]
    expected = curate_frames(rows, file_name="data.jsonl")
    script = """
import { readFileSync } from 'node:fs';
import { curateDatasetFrames } from './landing-page/app/audit/mcap-browser-parser.ts';
const rows = JSON.parse(readFileSync(0,'utf8'));
console.log(JSON.stringify(await curateDatasetFrames(rows, {fileName:'data.jsonl'})));
"""
    result = subprocess.run(
        ["node", "--experimental-strip-types", "--input-type=module", "-e", script],
        cwd=Path(__file__).resolve().parents[3],
        input=json.dumps(rows),
        text=True,
        capture_output=True,
        check=True,
    )
    actual = json.loads(result.stdout)
    assert actual["curationSha256"] == expected["curation_sha256"]
    assert actual["matchedConstantDims"] == [1]
    assert actual["reviewEpisodeIndices"] == [8]
    assert actual["quarantineEpisodeIndices"] == [0, 9]


@pytest.mark.parametrize("scale", [1e-4, 1.0, 1000.0])
@pytest.mark.parametrize(
    "signal,expected",
    [
        ("noise", None),
        ("small_repeat", "WARN"),
        ("switches", "ERROR"),
        ("gradual_switches", "ERROR"),
        ("slow", None),
    ],
)
def test_gripper_requires_completed_or_repeatable_motion(signal, expected, scale):
    import random

    rng = random.Random(749)
    frames = []
    for ep in range(4):
        for i in range(48):
            level = float(i >= 24)
            dt = 0.05
            if ep == 3:
                if signal == "noise":
                    level = 0.5 + 0.30 * math.sin(0.22 * i) + rng.uniform(-0.13, 0.13)
                elif signal == "small_repeat":
                    level = 0.49 if i % 2 else 0.51
                elif signal == "gradual_switches":
                    level = [0.0, 0.4, 0.8, 1.0, 0.6, 0.2][i % 6]
                else:
                    level = float(i % 2)
                    dt = 0.21 if signal == "slow" else 0.2
            a = [i / 100, level * scale]
            frames.append(
                {
                    "episode_index": ep,
                    "frame_index": i,
                    "timestamp": dt * i,
                    "action": a,
                    "observation.state": a,
                }
            )
    report = audit_lerobot_dataset_checks(frames, gripper_dims=[1], action_space="absolute")
    findings = [f for f in report["findings"] if f["code"] == "LR04"]
    assert [f["severity"] for f in findings] == ([expected] if expected else [])
    reasons = report["extra_quarantine_reasons"].get(3, [])
    assert ("gripper_chatter" in reasons) is (expected == "ERROR")
    if expected:
        assert findings[0]["examples"][0]["episode_index"] == 3
    if expected == "WARN":
        assert findings[0]["metrics"]["subtype"] == "partial_gripper_cycles"
        assert not reasons


def test_single_held_endpoint_is_distinct_from_repeated_clipping():
    values = [i / 100 for i in range(64)] + [1.0] * 20
    rows = [{"frame_index": i, "action": [value]} for i, value in enumerate(values)]
    assert not curate_frames(rows, file_name="held.jsonl")["saturated_action_dims"]
    for i in range(0, 64, 4):
        rows[i]["action"][0] = 1.0
    assert curate_frames(rows, file_name="clipped.jsonl")["saturated_action_dims"] == [0]


def test_population_stddev_handles_extreme_values_and_small_spreads():
    largest = math.nextafter(math.inf, 0.0)
    adjacent = math.nextafter(largest, 0.0)
    assert _population_stddev([largest, largest]) == 0
    assert _population_stddev([largest, -largest]) == largest
    assert _population_stddev([largest, adjacent]) == (largest - adjacent) / 2
    assert _population_stddev([largest, -largest, largest]) == pytest.approx(largest * (math.sqrt(8) / 3))
    assert _population_stddev([1e-300, -1e-300]) == 1e-300


def test_large_finite_derivatives_and_final_pose_use_stable_norms():
    frames = [
        {"episode_index": ep, "timestamp": i / 10, "action": [sign * value]}
        for ep, sign in [(0, 1), (1, -1)]
        for i, value in enumerate([0, 1e180, 0, 1e180])
    ]
    result = curate_frames(frames, file_name="large")
    for ep in result["episodes"]:
        assert ep["peak_action_vel"] == pytest.approx(1e181)
        assert ep["p95_jerk"] == pytest.approx(4e183)
        assert ep["final_pose_dist"] == pytest.approx(1e180)
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("value", [1e308, 1e306])
def test_unrepresentable_derivatives_do_not_become_zero(value):
    frames = [{"timestamp": i / 10, "action": [x]} for i, x in enumerate([0, value, 0, value])]
    with pytest.raises(ValueError, match="numeric range"):
        curate_frames(frames, file_name="large")
