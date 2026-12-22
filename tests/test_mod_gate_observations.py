import json
import struct

import pytest

from worldflux_cli.evaluator import POLICY_PROFILES, audit_bytes
from worldflux_cli.mcap_parser import MCAP_MAGIC, parse_container_bytes
from worldflux_cli.mod_gate import detect_silent_failures


POLICY = POLICY_PROFILES["iso15066"]
FROZEN = "FROZEN_ACTUATOR_OR_SENSOR"
SPIKE = "HIGH_CONFIDENCE_NEAR_MISS_OR_SPIKE"
TIMING = "TIMESTAMP_GAP_OR_JITTER"


def findings(frames):
    raw = json.dumps({"frames": frames}).encode()
    report = audit_bytes("test.json", raw, policy=POLICY)
    return {item.code: item for item in detect_silent_failures(raw, report, POLICY)}


def test_frozen_clearance_requires_measured_speed_and_clearance_in_every_row():
    frames = [{"speed_mps": 0.5 + i * 0.1, "clearance_m": 2} for i in range(4)]
    assert findings(frames)[FROZEN].detail == "clearance flatlined at 2.00 m during motion."
    assert FROZEN not in findings(frames[:3])
    assert FROZEN not in findings([{"speed_mps": row["speed_mps"]} for row in frames])
    for field in ("speed_mps", "clearance_m"):
        incomplete = [dict(row) for row in frames]
        del incomplete[1][field]
        assert FROZEN not in findings(incomplete)


def test_frozen_velocity_uses_unrounded_measurements_and_does_not_require_clearance():
    frames = [{"speed_mps": 0.5} for _ in range(4)]
    assert findings(frames)[FROZEN].detail == "ego_speed_mps constant at 0.50 m/s."
    frames[-1]["speed_mps"] = 0.5002
    assert FROZEN not in findings(frames)
    frames[-1]["speed_mps"] = None
    assert FROZEN not in findings(frames)


@pytest.mark.parametrize("missing_action", [None, [], [True], ["0.1"], [None], [float("inf")]])
def test_action_repetition_requires_a_finite_vector_per_frame(missing_action):
    frames = [{"action": [0.1]} for _ in range(4)]
    assert (
        findings(frames)[FROZEN].detail == "action vector repeated identically across all frames."
    )
    assert FROZEN not in findings(frames[:3])
    frames.insert(2, {"action": missing_action})
    assert FROZEN not in findings(frames)


def test_near_miss_counts_only_evaluated_measurement_pairs():
    frames = [
        {"speed_mps": 1.2},
        {"clearance_m": 0.5},
        {"speed_mps": 1.2, "clearance_m": 0.5},
        {"speed_mps": None, "clearance_m": 0.5},
        {"speed_mps": 1.2, "clearance_m": 0.2},
        {"speed_mps": 1.2, "clearance_m": 0.5, "contacts": {"collision": True}},
    ]
    found = findings(frames)[SPIKE]
    assert (found.severity, found.count) == ("MEDIUM", 1)


@pytest.mark.parametrize("clock", ("timestamp", "stamp", "t"))
def test_derivatives_use_signed_acceleration_and_interval_midpoints(clock):
    def timed(stamps, speeds):
        return findings([{clock: t, "speed_mps": speed} for t, speed in zip(stamps, speeds)])

    # The first acceleration alone is below the threshold, and yields no jerk.
    assert SPIKE not in timed([0, 0.1], [0.5, 0.8])
    # Both a estimates are below 4.2 m/s². Switching from +1.2 to -1.2 over
    # the 0.2 s between midpoints exceeds the 9.75 m/s³ jerk threshold.
    assert timed([0, 0.1, 0.4], [0.5, 0.62, 0.26])[SPIKE].count == 1
    assert SPIKE not in timed([0, 0.3, 0.4], [0.5, 0.77, 0.68])
    # Large negative acceleration is a spike by magnitude.
    assert timed([0, 0.1], [1.0, 0.5])[SPIKE].count == 1


def test_speed_and_timestamp_gaps_do_not_create_phantom_spikes_or_stalls():
    assert SPIKE not in findings(
        [{"timestamp": 0, "speed_mps": 1.5}, {"timestamp": 0.1}, {"timestamp": 0.2, "speed_mps": 0}]
    )
    # A missing real timestamp disables timed derivatives even when ticks exist.
    frames = [
        {"timestamp": 1, "tick": 0, "speed_mps": 0.1},
        {"timestamp": 1.1, "tick": 1, "speed_mps": 0.9},
        {"tick": 2, "speed_mps": 0.1},
        {"timestamp": 2.9, "tick": 3, "speed_mps": 0.9},
        {"timestamp": 3, "tick": 4, "speed_mps": 0.1},
    ]
    assert SPIKE not in findings(frames)
    assert TIMING not in findings(frames)
    frames[-1]["speed_mps"] = 2.3
    assert findings(frames)[SPIKE].count == 1
    assert SPIKE not in findings([{"tick": 0, "speed_mps": 0}, {"tick": 1, "speed_mps": 0.8}])
    assert findings([{"tick": 0, "speed_mps": 0}, {"tick": 1, "speed_mps": 1.3}])[SPIKE].count == 1


def test_reversal_resets_velocity_and_jerk_history_but_reports_the_clock_issue():
    frames = [
        {"timestamp": 1.0, "speed_mps": 0.2},
        {"timestamp": 1.1, "speed_mps": 0.5},
        {"timestamp": 0.8, "speed_mps": 2},
        {"timestamp": 0.9, "speed_mps": 1.7},
    ]
    found = findings(frames)
    assert SPIKE not in found
    assert (found[TIMING].severity, found[TIMING].count) == ("HIGH", 1)


def test_mcap_silent_detection_excludes_zero_order_hold_but_audit_retains_it():
    def record(op, body):
        return struct.pack("<BQ", op, len(body)) + body

    def text(value):
        return struct.pack("<I", len(value)) + value

    def schema(idx, name):
        return record(3, struct.pack("<H", idx) + text(name) + text(b"ros2msg") + text(b""))

    def channel(idx, topic):
        return record(4, struct.pack("<HH", idx, idx) + text(topic) + text(b"cdr") + text(b""))

    def message(idx, step):
        ns = 1_000_000_000 + 50_000_000 * step
        if idx == 1:
            body = struct.pack("<6d", 1.1, 0, 0, 0, 0, 0)
        else:
            body = struct.pack(
                "<iII4s7fIfI",
                1,
                ns - 1_000_000_000,
                1,
                b"\0" * 4,
                0,
                0,
                0,
                0,
                0,
                0.1,
                10.0,
                1,
                0.60,
                0,
            )
        return record(5, struct.pack("<HIQQ", idx, step, ns, ns) + b"\0\1\0\0" + body)

    raw = b"".join(
        [
            MCAP_MAGIC,
            record(1, text(b"ros2") + text(b"test")),
            schema(1, b"geometry_msgs/msg/Twist"),
            schema(2, b"sensor_msgs/msg/LaserScan"),
            channel(1, b"/velocity"),
            channel(2, b"/scan"),
            *(message(idx, step) for idx, step in [(1, 0), (2, 0), (1, 1), (2, 2), (1, 3)]),
            record(15, struct.pack("<I", 0)),
            record(2, struct.pack("<QQI", 0, 0, 0)),
            MCAP_MAGIC,
        ]
    )
    report = audit_bytes("test.mcap", raw, policy=POLICY)
    assert len(report.timeline) == 4
    assert [point.speed_mps for point in report.timeline] == [1.1] * 4
    assert [point.clearance_m for point in report.timeline] == [0.6] * 4
    unheld = parse_container_bytes(raw, hold_kinematics=False).clean_frames
    assert unheld[2]["navigation"].get("ego_speed_mps") is None
    found = {item.code: item for item in detect_silent_failures(raw, report, POLICY)}
    assert FROZEN not in found
    assert (found[SPIKE].severity, found[SPIKE].count) == ("MEDIUM", 1)
