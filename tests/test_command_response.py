"""Shared offline position-step controls for the Python and browser curators."""

from __future__ import annotations

import math
import unittest
from unittest.mock import patch


def build_cases():
    out = []

    def save(name, rows):
        out.append(dict(name=name, rows=rows))

    def step(fps=30, variant="smooth", lag=0, negative=False, a=1.6, at=None):
        peak = at if at is not None else max(12, fps)
        n = peak + max(24, fps)
        rows = []
        direction = -1 if negative else 1
        for i in range(n):
            t = i / fps
            u = (i - peak) / fps
            base = 0.25 * t
            cmd = float(i >= peak)
            if variant == "spike":
                cmd = float(i == peak)
            if variant == "abandoned":
                cmd = float(peak <= i < peak + 2)
            if variant == "smooth":
                follow = max(0.0, 1 - math.exp(-max(0.0, u) * 6))
            elif variant == "delay":
                follow = float(i >= peak + lag)
            elif variant == "partial":
                follow = 0.4 * float(i >= peak + 1)
            elif variant == "opposite":
                follow = -0.5 * float(i >= peak + 1)
            else:
                follow = 0.0
            rows.append(
                {
                    "episode_index": 0,
                    "frame_index": i,
                    "timestamp": round(t, 8),
                    "action": [base + direction * a * cmd, 0.10],
                    "observation.state": [base + direction * a * follow, 0.10],
                }
            )
        return rows, peak

    for fps in (5, 10, 20, 30, 60, 100):
        for kind in ("smooth", "flat", "partial"):
            rows, _ = step(fps, kind)
            save(f"{kind}-{fps}", rows)
    for lag in (0, 1, 3, 6, 8):
        rows, _ = step(30, "delay", lag)
        save(f"lag-{lag}", rows)
    for variant in (
        "negative",
        "partial-clock",
        "no-clock",
        "ms",
        "missing-feedback",
        "missing-action",
        "missing-action-no-index",
        "missing-prior-action",
        "feedback-axis",
        "missing-index",
        "truncated",
        "timing-gap",
        "short-rate",
        "one-frame",
        "reversal",
        "opposite",
    ):
        rows, peak = step(
            30,
            {
                "one-frame": "spike",
                "reversal": "abandoned",
                "opposite": "opposite",
                "negative": "smooth",
                "ms": "smooth",
            }.get(variant, "flat"),
            negative=variant == "negative",
        )
        if variant == "partial-clock":
            del rows[peak + 2]["timestamp"]
        if variant == "no-clock":
            for r in rows:
                del r["timestamp"]
        if variant == "ms":
            for r in rows:
                r["timestamp"] *= 1000
        if variant == "missing-feedback":
            del rows[peak + 1]["observation.state"]
        if variant in ("missing-action", "missing-action-no-index"):
            del rows[peak + 2]["action"]
        if variant == "missing-action-no-index":
            for r in rows:
                del r["frame_index"]
        if variant == "missing-prior-action":
            del rows[peak - 2]["action"]
        if variant == "feedback-axis":
            rows[peak + 2]["observation.state"] = [0.1]
        if variant == "missing-index":
            del rows[peak + 2]["frame_index"]
        if variant == "truncated":
            rows = rows[: peak + 3]
        if variant == "timing-gap":
            for r in rows[peak + 2 :]:
                r["timestamp"] += 0.10
        if variant == "short-rate":
            for r in rows:
                r["timestamp"] /= 10
        save(variant, rows)
    for n in (0, 8, 16):
        rows = []
        for i in range(17):
            row = dict(
                episode_index=0, timestamp=i * 0.05, action=[0.2], **{"observation.state": [0.2]}
            )
            if i == n:
                row.pop("action")
            rows.append(row)
        save(f"hold-omission-{n}", rows)
    for kind in (
        "continuous",
        "impulse",
        "synchronous",
        "smooth-target",
        "close-clock",
        "missing-feedback",
        "late",
        "recoverable",
    ):
        rows = []
        for ep in range(10):
            for i in range(64):
                q = ep == 5
                base = i * (0.09 if q and kind == "continuous" else 0.01) + ep
                moving = q and kind in (
                    "synchronous",
                    "smooth-target",
                    "late",
                    "recoverable",
                    "missing-feedback",
                )
                command = base + 2.0 * int(
                    (moving and i >= 24) or (q and kind == "impulse" and i == 24)
                )
                feedback = base
                if moving:
                    if kind == "synchronous":
                        feedback = command
                    elif kind == "smooth-target":
                        feedback = base + 2.0 * (1 - math.exp(-0.5 * max(i - 24, 0)))
                    elif kind == "late":
                        feedback = base + 2.0 * int(i >= 32)
                    elif kind == "recoverable":
                        feedback = base + 2.0 * int(i >= 26)
                stamp = i / 30
                if q and kind == "close-clock" and i == 24:
                    stamp = (i - 1) / 30 + 0.001
                row = {
                    "episode_index": ep,
                    "frame_index": i,
                    "action": [command],
                    "observation.state": [feedback],
                    "timestamp": stamp,
                }
                if q and kind == "missing-feedback":
                    row.pop("observation.state")
                rows.append(row)
        save("iqr-" + kind, rows)
    for axis in (0, 1):
        for kind in ("smooth", "absent", "late", "withdrawn", "gap"):
            rows = []
            for i in range(105):
                command = [0.01 * i + 4 * (i >= 18), 0.013 * i]
                observation = [0.01 * i + 4 * (i >= 19), 0.013 * i]
                if i >= 58 and not (kind == "withdrawn" and i >= 61):
                    command[axis] += 1.2
                if kind == "smooth" and i >= 58:
                    observation[axis] += 1.2 * (1 - math.exp(-(i - 58) * 0.46))
                if kind == "late" and i >= 75:
                    observation[axis] += 1.2
                row = {
                    "episode_index": 0,
                    "frame_index": i,
                    "timestamp": i / 30,
                    "action": command,
                    "observation.state": observation,
                }
                if kind == "gap" and i == 60:
                    row.pop("observation.state")
                rows.append(row)
            save(f"second-{axis}-{kind}", rows)
    for kind in (
        "follow",
        "three",
        "replaced",
        "different-axis",
        "withdrawn",
        "missing",
        "still",
        "opposite",
        "delayed",
    ):
        rows = []
        for i in range(88):
            base = [0.01 * i, 0.015 * i]
            command = base.copy()
            state = base.copy()
            second = int(kind == "different-axis")
            sign = -1 if kind == "opposite" else 1
            if i >= 24:
                command[0] += sign * 1.0
            if i >= 25:
                command[second] += -1 if kind == "withdrawn" else sign * 0.80
            if i >= 26 and kind == "three":
                command[0] += sign * 0.60
            if kind not in ("still", "delayed", "withdrawn") and i >= 24:
                state[0] += sign * (1 - math.exp(-0.60 * (i - 24)))
                if i >= 25 and kind != "replaced":
                    state[second] += sign * 0.80 * (1 - math.exp(-0.60 * (i - 25)))
                if i >= 26 and kind == "three":
                    state[0] += sign * 0.60 * (1 - math.exp(-0.60 * (i - 26)))
            if kind == "delayed" and i >= 42:
                state[0] += 1.80
            row = {
                "episode_index": 0,
                "frame_index": i,
                "timestamp": i / 30,
                "action": command,
                "observation.state": state,
            }
            if kind == "missing" and i == 24:
                row.pop("observation.state")
            rows.append(row)
        save(f"continued-{kind}", rows)
    for kind in ("monotone-state", "opposite", "too-short"):
        rows, _ = step(100, "flat")
        for i, r in enumerate(rows):
            r["action"][0] = 0.03 * i + 1.6 * (i >= 100)
            r["observation.state"][0] = 0.03 * i - (
                0.08 * max(0, i - 100) if kind == "opposite" else 0
            )
        if kind == "too-short":
            rows = rows[:107]
        save("drift-" + kind, rows)
    return out


class TestCommandResponse(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from worldflux_cli.curation import curate_frames

        cls.cases = {item["name"]: item["rows"] for item in build_cases()}
        cls.events = {}
        for name, rows in cls.cases.items():
            result = curate_frames(rows, file_name=name + ".jsonl", check_video=False)
            target = 5 if name.startswith("iqr-") else 0
            cls.events[name] = next(e for e in result["episodes"] if e["episode_index"] == target)

    def test_rates_and_measured_delays(self):
        for hz in (5, 10, 20, 30, 60, 100):
            with self.subTest(hz=hz):
                good = self.events[f"smooth-{hz}"]
                self.assertEqual(good["command_response"]["status"], "tracked")
                self.assertFalse(good["reasons"] or good["review_reasons"])
                bad = self.events[f"flat-{hz}"]
                self.assertIn("untracked_command_step", bad["reasons"])
                self.assertIsNone(bad["command_response"]["response_s"])
                self.assertGreaterEqual(bad["command_response"]["observed_s"], 0.2)
                self.assertIn(
                    "command_response_uncertain", self.events[f"partial-{hz}"]["review_reasons"]
                )
        for name in ("lag-0", "lag-1", "lag-3", "lag-6", "negative", "ms"):
            self.assertEqual(self.events[name]["command_response"]["status"], "tracked")
        late = self.events["lag-8"]["command_response"]
        self.assertEqual(late["status"], "persistent_gap")
        self.assertAlmostEqual(late["response_s"], 8 / 30, places=6)
        self.assertEqual(late["reached_s"], late["response_s"])

    def test_interrupted_and_ambiguous_windows(self):
        for key in (
            "partial-clock",
            "no-clock",
            "missing-feedback",
            "missing-action",
            "missing-action-no-index",
            "missing-prior-action",
            "feedback-axis",
            "missing-index",
            "truncated",
            "timing-gap",
            "short-rate",
            "one-frame",
            "reversal",
            "drift-monotone-state",
            "drift-too-short",
        ):
            with self.subTest(key=key):
                item = self.events[key]
                self.assertIn("command_response_uncertain", item["review_reasons"])
                self.assertNotIn("untracked_command_step", item["reasons"])
        for key in ("opposite", "drift-opposite"):
            self.assertIn("untracked_command_step", self.events[key]["reasons"])

    def test_nonpeak_and_other_axis_failures_remain_visible(self):
        for axis in (0, 1):
            for kind in ("absent", "late"):
                item = self.events[f"second-{axis}-{kind}"]
                self.assertEqual(item["peak_velocity_frame"], 18)
                event = item["command_response"]
                self.assertEqual((event["step_frame"], event["dim"]), (58, axis))
                self.assertEqual(item["command_response_summary"]["persistent_gap"], 1)
                self.assertIn("untracked_command_step", item["reasons"])
            for kind in ("withdrawn", "gap"):
                item = self.events[f"second-{axis}-{kind}"]
                self.assertFalse(item["quarantined"])
                self.assertIn("command_response_uncertain", item["review_reasons"])
            good = self.events[f"second-{axis}-smooth"]
            self.assertEqual(good["command_response_summary"]["tracked"], 2)
            self.assertFalse(good["reasons"] or good["review_reasons"])

    def test_same_direction_updates_require_a_response_to_the_whole_move(self):
        for kind, count in (("follow", 1), ("three", 2), ("opposite", 1), ("different-axis", 0)):
            item = self.events[f"continued-{kind}"]
            self.assertEqual(item["command_response_summary"]["continued"], count)
            self.assertFalse(item["reasons"] or item["review_reasons"])
        for kind in ("withdrawn", "missing", "replaced"):
            item = self.events[f"continued-{kind}"]
            self.assertFalse(item["quarantined"])
            self.assertIn("command_response_uncertain", item["review_reasons"])
        for kind in ("still", "delayed"):
            self.assertIn("untracked_command_step", self.events[f"continued-{kind}"]["reasons"])

    def test_iqr_requires_independent_evidence(self):
        for kind in ("continuous", "close-clock", "missing-feedback", "synchronous", "recoverable"):
            item = self.events[f"iqr-{kind}"]
            self.assertFalse(item["quarantined"])
            self.assertIn("peak_velocity_outlier", item["review_reasons"])
        item = self.events["iqr-smooth-target"]
        self.assertIn("peak_velocity_outlier", item["notices"])
        self.assertFalse(item["quarantined"] or item["review_reasons"])
        impulse = self.events["iqr-impulse"]
        self.assertIn("peak_velocity_outlier", impulse["reasons"])
        self.assertEqual(impulse["command_response"]["corroboration"], "reversal")
        self.assertIn("untracked_command_step", self.events["iqr-late"]["reasons"])

    def test_missing_action_breaks_stationarity_without_frame_ids(self):
        for pos in (0, 8, 16):
            item = self.events[f"hold-omission-{pos}"]
            self.assertEqual(item["missing_action_count"], 1)
            self.assertFalse(item["command_holds"]["complete"])
            self.assertNotIn("excessive_hesitation", item["reasons"])
        hold = self.events["hold-omission-8"]["command_holds"]
        self.assertEqual(hold["held_s"], 0)
        self.assertEqual(hold["timed_transitions"], 14)
        self.assertAlmostEqual(hold["observed_s"], 0.7)

    def test_hold_example_limit_cannot_hide_later_coincident_jump(self):
        from worldflux_cli.curation import curate_frames

        rows = []
        for i in range(300):
            value = 0.02 * (i // 20) + 2 * (i >= 260)
            rows.append(
                {
                    "action": [value],
                    "observation.state": [value],
                    "timestamp": i / 30,
                    "episode_index": 0,
                    "frame_index": i,
                }
            )
        item = curate_frames(rows, file_name="twelve-holds.jsonl", check_video=False)["episodes"][0]
        self.assertEqual(len(item["command_holds"]["examples"]), 10)
        self.assertGreater(item["command_holds"]["run_count"], 10)
        self.assertEqual(item["command_response"]["corroboration"], "state_jump_after_hold")

    def test_budget_shortfall_requires_review_and_preserves_data(self):
        from worldflux_cli import curation

        rows = self.cases["flat-30"]
        budget = (len(rows) - 1) * 2
        for limit in (budget, budget - 1):
            with patch.object(curation, "_MAX_RESPONSE_PAIRS", limit):
                item = curation.curate_frames(rows, file_name="bounded.jsonl", check_video=False)[
                    "episodes"
                ][0]
            summary = item["command_response_summary"]
            self.assertEqual(summary["complete"], limit == budget)
            if limit < budget:
                self.assertFalse(item["quarantined"])
                self.assertIn("command_response_limit", item["review_reasons"])
                self.assertEqual(summary["examined_pairs"], 0)
            else:
                self.assertIn("untracked_command_step", item["reasons"])

    def test_many_steps_have_bounded_measurement_work(self):
        from worldflux_cli.command_response import scan_responses

        rows = []
        for i in range(10000):
            v = [0.001 * (i % 5) + 2 * ((i // 10) % 2)]
            rows.append(
                dict(
                    action=v,
                    state=v,
                    valid_a=[True],
                    has_nan=False,
                    ts=i / 10000,
                    frame_idx=i,
                    source_pos=i,
                )
            )
        counts, _, _ = scan_responses(
            rows, [0], 1, len(rows) - 1, peak_at=10, peak_dim=0, after_hold=False
        )
        self.assertEqual(counts["event_count"], 999)
        self.assertEqual(counts["tracked"], 999)
        self.assertLessEqual(counts["observed_samples"], len(rows))
