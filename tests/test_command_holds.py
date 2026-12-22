"""Evaluate stationarity by elapsed time and continuous displacement."""

from __future__ import annotations

import pytest

from worldflux_cli.curation import curate_frames


def episode(fps: int, motion: str, seconds: int = 6) -> list[dict]:
    frames = []
    for i in range(fps * seconds + 1):
        t = i / fps
        if motion == "slow":
            action = 0.03 * t
        elif motion == "oscillate":
            action = (i % 2) * 0.001
        elif motion == "stop":
            action = 0.12 * min(t, 2.0)
        elif motion == "brief":
            action = 0.03 * (min(t, 2) + max(t - 2.2, 0))
        else:
            raise ValueError(motion)
        frames.append({
            "episode_index": 0,
            "frame_index": i,
            "timestamp": t,
            "action": [action],
            "observation.state": [action],
        })
    return frames


def one(frames: list[dict], **options) -> dict:
    return curate_frames(frames, file_name="synthetic.jsonl", **options)["episodes"][0]


@pytest.mark.parametrize("fps", [10, 20, 100])
def test_low_speed_is_not_a_hold_and_fixed_commands_are(fps):
    for mode in ("slow", "brief"):
        row = one(episode(fps, mode))
        assert row["motionless_frac"] == 1.0
        assert row["small_step_count"] == row["valid_transition_count"] == 6 * fps
        assert row["command_holds"]["held_s"] == 0
        assert row["command_holds"]["fraction"] == 0
        assert "excessive_hesitation" not in row["reasons"]
        assert not row["quarantined"]
        assert "small_steps_with_limited_hold_time" in row["notices"]
    row = one(episode(fps, "stop"))
    hold = row["command_holds"]
    assert hold["observed_s"] == 6
    assert hold["held_s"] == 4
    assert hold["fraction"] == pytest.approx(0.6667)
    assert hold["examples"] == [{"start_row": 2 * fps, "end_row": 6 * fps, "duration_s": 4}]
    assert "excessive_hesitation" in row["reasons"]
    assert row["quarantined"]


def test_duration_boundary_is_inclusive_and_stable_dither_counts_as_a_hold():
    for ticks, expected in ((49, 0), (50, 0.5), (51, 0.51)):
        frames = episode(100, "oscillate", 1)[:ticks + 1]
        row = one(frames)
        assert row["command_holds"]["held_s"] == expected
        assert row["command_holds"]["complete"] is (expected > 0)
        assert ("excessive_hesitation" in row["reasons"]) is (expected > 0)
        if not expected:
            assert "motion_timing_incomplete" in row["review_reasons"]


def test_timing_gaps_cannot_stitch_short_pauses_or_imply_a_complete_measurement():
    frames = episode(20, "oscillate", 1)[:18]
    for row in frames[9:]:
        row["timestamp"] += 1
    result = one(frames)
    assert result["command_holds"]["held_s"] == 0
    assert result["command_holds"]["observed_s"] == 0.8
    assert result["command_holds"]["timed_transitions"] == 16
    assert not result["command_holds"]["complete"]
    assert "excessive_hesitation" not in result["reasons"]
    assert "motion_timing_incomplete" in result["review_reasons"]
    for row in frames:
        del row["timestamp"]
    no_time = one(frames)["command_holds"]
    assert no_time["observed_s"] == 0 and no_time["fraction"] is None


def test_small_deltas_accumulate_rather_than_restarting_the_anchor_each_step():
    frames = episode(100, "slow", 1)
    for row in frames:
        row["action"] = [0.001]
    result = one(frames, action_space="delta")
    assert result["small_step_count"] == 100
    assert result["command_holds"]["held_s"] == 0
    assert "excessive_hesitation" not in result["reasons"]
