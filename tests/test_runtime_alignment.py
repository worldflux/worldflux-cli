"""Runtime comparisons use independent episodes, unique samples and explicit coverage."""
from __future__ import annotations

import hashlib
import itertools
import json

import pytest

from worldflux_cli import audit_runtime_telemetry
from worldflux_cli.cli import run_cli
from worldflux_cli.runtime_alignment import ordered_pairs


def _audit(whole, side=None):
    return audit_runtime_telemetry(whole, file_name="whole.jsonl", subsystem_frames=side)


def _row(value=0, **kwargs):
    return {"action": [value], **kwargs}


def _types(report):
    return {item["subtype"] for item in report["findings"]}


def _exhaustive(a, b, tolerance):
    """Enumerate every monotone matching independently of the production sweep."""
    for size in range(min(len(a), len(b)), -1, -1):
        choices = []
        for left in itertools.combinations(range(len(a)), size):
            for right in itertools.combinations(range(len(b)), size):
                pairs = [(i, j, abs(a[i] - b[j])) for i, j in zip(left, right)]
                if all(delta <= tolerance for _, _, delta in pairs):
                    choices.append(pairs)
        if choices:
            return min(choices, key=lambda plan: [(delta, i, j) for i, j, delta in reversed(plan)])


def test_ordered_pairs_against_all_small_multisets():
    clocks = [clock for n in range(5) for clock in itertools.combinations_with_replacement(range(3), n)]
    for a, b, tolerance in itertools.product(clocks, clocks, (0, 1, 2)):
        left = [(t, row) for row, t in enumerate(a)]
        right = [(t, row) for row, t in enumerate(b)]
        expected = _exhaustive(a, b, tolerance)
        assert ordered_pairs(left[::-1], right[::-1], tolerance) == expected, (a, b, tolerance)


@pytest.mark.parametrize("delta", [49_999_999, 50_000_000, 50_000_001])
@pytest.mark.parametrize("key", ["timestamp_ns", "log_time_ns", "timestamp", "log_time"])
def test_inclusive_clock_boundary_does_not_round_integer_nanoseconds(delta, key):
    origin = 1_798_123_456_000_000_000
    a, b = (_row(**{key: t}) for t in (origin, origin + delta))
    report = _audit([a], [b])
    info = report["subsystem"]
    if delta > 50_000_000:
        assert not report["passed"] and info["max_delta"] is None
        assert info["status"] == "INCOMPLETE" and info["aligned_ticks"] == 0
    else:
        assert report["passed"] and info["max_delta"] == 0
        assert info["max_skew_ns"] == delta and info["aligned_ticks"] == 1


def test_sparse_clock_uses_each_sample_at_most_once_and_chooses_stable_ties():
    a = [_row(i, timestamp=t) for i, t in enumerate([0, .01, .03, .04])]
    b = [_row(1, timestamp=.02), _row(3, timestamp=.04)]
    report = _audit(a, b)
    info = report["subsystem"]
    assert report["passed"] and info["status"] == "PARTIAL"
    assert report["verdict"] == "WARN" and _types(report) == {"SUBSYSTEM_PARTIAL_COMPARISON"}
    assert info["aligned_ticks"] == info["distinct_aligned_samples"] == 2
    assert info["uncompared_whole_ticks"] == 2 and info["uncompared_subsystem_ticks"] == 0
    assert [(p["tick"], p["subsystem_tick"]) for p in info["examples"]] == [(1, 0), (3, 1)]
    duplicate = _audit([_row(1, timestamp=1), _row(2, timestamp=1)], [_row(1, timestamp=1)])
    assert duplicate["subsystem"]["examples"][0]["tick"] == 0


def test_dense_duplicates_and_highly_uneven_sensor_rates():
    ticks = [(0, i) for i in range(10_000)]
    assert ordered_pairs(ticks, ticks, 50_000_000) == [(i, i, 0) for _, i in ticks]
    high_rate = [(i * 1_000, i) for i in range(10_000)]
    assert ordered_pairs(high_rate, [(7_777_000, 0)], 50_000_000) == [(7777, 0, 0)]


def test_cardinality_precedes_local_nearest_match():
    a = [_row(i, timestamp=t) for i, t in enumerate([0, .04])]
    b = [_row(i, timestamp=t) for i, t in enumerate([.035, .08])]
    info = _audit(a, b)["subsystem"]
    assert info["status"] == "COMPLETE" and info["max_delta"] == 0
    assert info["max_skew_ns"] == 40_000_000


def test_episode_resets_shared_signals_and_peak_window():
    def group(ep, states):
        return [_row(ep, episode_index=ep, timestamp=i / 10, **{"observation.state": [x]})
                for i, x in enumerate(states)]
    a = group(8, [0, 0, 0]) + group(9, [1, 1, 1])
    b = group(9, [1, 1, 1]) + group(8, [0, 0, 0])
    assert _audit(a, b)["verdict"] == "PASS"
    b = group(9, [2, 1, 1]) + group(8, [.2, 0, 0])
    report = _audit(a, b)
    info = report["subsystem"]
    assert info["compared_signals"] == {"action": 6, "observation.state": 6}
    assert info["signal_max_delta"] == {"action": 0, "observation.state": 1}
    metrics = next(item["metrics"] for item in report["findings"] if item["code"] == "RT05")
    assert metrics["peak_signal"] == "observation.state"
    assert (metrics["episode_index"], metrics["peak_tick"], metrics["peak_subsystem_tick"]) == (9, 3, 0)
    assert (metrics["window_start_tick"], metrics["window_end_tick"]) == (3, 3)
    assert metrics["divergent_ticks"] == 2


@pytest.mark.parametrize(("left", "right"), [
    (_row(frame_index=1), _row(frame_index=2)),
    (_row(seq=2), _row(frame_index=2)),
    (_row(timestamp=0.1), _row()),
    (_row(episode_index=3), _row(episode_index=4)),
    (_row(episode_index=.9), _row(episode_index=0)),
    (_row(frame_index=.9), _row(frame_index=0)),
    (_row(timestamp=0.1), _row(timestamp=.150000001)),
    (_row(timestamp="bad"), _row(timestamp="bad")),
    (_row(), {"joint_positions": [0]}),
    ({"cmd_vel": -1}, {"commanded_speed_mps": 1}),
    (_row(1e308), _row(-1e308)),
])
def test_never_substitute_ordinal_or_zero_for_unusable_matches(left, right):
    report = _audit([left], [right])
    assert not report["passed"] and report["summary"]["subsystem_max_delta"] is None
    assert report["subsystem"]["status"] == "INCOMPLETE"
    assert "SUBSYSTEM_INCOMPLETE_COMPARISON" in _types(report)
    json.dumps(report, allow_nan=False)


def test_mismatch_preserves_other_valid_signal_and_scalar_only_commands():
    a = dict(action=[1], commanded_speed_mps=.2, joint_positions=[0])
    b = dict(action=[1], commanded_speed_mps=1, joint_positions=[0, 1])
    report = _audit([a], [b])
    assert _types(report) == {"SUBSYSTEM_DIM_MISMATCH", "SUBSYSTEM_WHOLE_SYSTEM_DIVERGENCE"}
    assert report["subsystem"]["signal_max_delta"] == {"action": 0, "commanded_speed_mps": .8}
    assert report["findings"][0]["examples"][0]["signal"] == "joint_positions"


def test_timing_gaps_are_scoped_to_the_episode_and_evidence():
    groups = [[_row(episode_index=ep, frame_index=5*i, timestamp=i*dt) for i in range(10)]
              for ep, dt in enumerate((.02, .2, .02))]
    assert _audit(sum(groups, []))["verdict"] == "PASS"
    rows = [_row(timestamp=i/10, seq=i) for i in range(10)]
    rows[-1]["timestamp"] = 1.4
    assert _types(_audit(rows)) == {"RECORDED_TIME_GAP"}
    rows[-1]["seq"] = 14
    assert _types(_audit(rows)) == {"DDS_OR_TRANSPORT_DROP"}
    rows[-1]["timestamp"] = .9
    report = _audit(rows)
    assert _types(report) == {"COUNTER_GAP"} and report["passed"]
    assert _types(_audit([_row(timestamp=2), _row(timestamp=1)])) == {"NON_MONOTONIC_TIMESTAMP"}


def test_no_cross_episode_alert_confirmation_in_untimed_data():
    report = _audit([_row(episode_index=0, collision=True), _row(episode_index=1, safety_alert=True)])
    assert report["summary"]["confirmed_faults"] == 0


@pytest.mark.parametrize("rows", [[], [{}], [{"timestamp": 1}], [{"unknown": 42}]])
def test_no_usable_telemetry_cannot_pass(rows):
    report = _audit(rows)
    assert report["coverage_status"] == "INCOMPLETE" and not report["passed"]
    assert "NO_RUNTIME_EVIDENCE" in _types(report)


def test_subsystem_provenance_locations_and_model_bytes(tmp_path, capsys):
    whole, side, model = tmp_path / "a.jsonl", tmp_path / "b.jsonl", tmp_path / "arm.urdf"
    for path in whole, side:
        path.write_bytes(b'{"action":[0]}\n{"action":[1]}\n')
    model.write_bytes(b'<robot name="arm"><joint name="axis" type="revolute"/></robot>')
    argv = ["runtime-audit", str(whole), "--subsystem", str(side), "--urdf", str(model),
            "--json", "--fail-on-issues"]

    def run(expected):
        assert run_cli(argv) == expected
        return json.loads(capsys.readouterr().out)

    original = run(0)
    side.write_bytes(side.read_bytes() + b"\n")
    changed = run(0)
    model.write_bytes(model.read_bytes() + b"\n")
    assert len({report["runtime_audit_sha256"] for report in (original, changed, run(0))}) == 3
    assert changed["subsystem"]["input_raw_sha256"] == hashlib.sha256(side.read_bytes()).hexdigest()
    side.write_bytes(b'\n{"action":[0]}\n{broken\n{"action":[1]}\n')
    report = run(1)
    assert report["coverage_status"] == report["subsystem"]["status"] == "INCOMPLETE"
    error = next(f for f in report["findings"] if f["code"] == "RT00")
    assert error["metrics"]["source"] == "Subsystem"
    assert error["examples"][0]["file"] == side.name
    assert error["examples"][0]["corrupt_lines"] == [3]
    assert report["subsystem"]["aligned_ticks"] == 2
    for path in whole, side, model:
        before = path.read_bytes()
        assert run_cli([*argv, "--out", str(path)]) == 2
        assert path.read_bytes() == before


def test_scan_limits_are_reported_on_both_inputs(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr("worldflux_cli.mcap_parser.MAX_FRAMES", 2)
    path = tmp_path / "input.jsonl"
    path.write_bytes(b'{"action":[1]}\n' * 3)
    assert run_cli(["runtime-audit", str(path), "--subsystem", str(path), "--json", "--fail-on-issues"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["coverage_status"] == "INCOMPLETE"
    assert {f["metrics"]["source"] for f in report["findings"]} == {"Input", "Subsystem"}
    assert report["input_coverage"]["reasons"] == ["container_row_limit"]
    assert report["subsystem"]["coverage"]["loaded_rows"] == 2
