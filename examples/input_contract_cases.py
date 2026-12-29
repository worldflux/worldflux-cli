"""Generate the 13 synthetic ROS 2 MCAP cases used in the input-readiness study."""

import argparse
from pathlib import Path
import struct

# case -> (strict v2 diff exit code, matched samples)
CASES = {
    "base": (0, 100),
    "jitter": (0, 100),
    "edge_10": (0, 100),
    "edge_11": (3, 0),
    "phase_20": (3, 0),
    "short_drift": (3, 90),
    "entire_period": (3, 99),
    "late_500": (3, 90),
    "one_gap": (3, 99),
    "blackout": (3, 80),
    "missing": (3, None),
    "regression": (2, 100),
    "both": (3, 0),
}

magic = b"\x89MCAP0\r\n"


def rec(code: int, body: bytes) -> bytes:
    return struct.pack("<BQ", code, len(body)) + body


def field(b: bytes) -> bytes:
    return struct.pack("<I", len(b)) + b


topics = ["/cmd_vel", "/scan"]
schema = "geometry_msgs/msg/Twist"
msg = b"geometry_msgs/Vector3 linear\ngeometry_msgs/Vector3 angular\n================================================================================\nMSG: geometry_msgs/Vector3\nfloat64 x\nfloat64 y\nfloat64 z\n"
scan = "sensor_msgs/msg/LaserScan"
scan_msg = (
    b"std_msgs/Header header\n"
    + b"".join(
        b"float32 " + k + b"\n"
        for k in b"angle_min angle_max angle_increment time_increment scan_time range_min range_max".split()
    )
    + b"float32[] ranges\nfloat32[] intensities\n"
    + b"=" * 80
    + b"\nMSG: std_msgs/Header\nbuiltin_interfaces/Time stamp\nstring frame_id\n"
    + b"=" * 80
    + b"\nMSG: builtin_interfaces/Time\nint32 sec\nuint32 nanosec\n"
)


def build(case: str) -> bytes:
    buf = (
        magic
        + rec(1, field(b"ros2") + field(b"WF-study"))
        + rec(3, struct.pack("<H", 1) + field(schema.encode()) + field(b"ros2msg") + field(msg))
    )
    buf += rec(3, struct.pack("<H", 2) + field(scan.encode()) + field(b"ros2msg") + field(scan_msg))
    events = []
    for c, name in enumerate(topics, 1):
        if c == 2 and case == "missing":
            continue
        buf += rec(4, struct.pack("<HH", c, c) + field(name.encode()) + field(b"cdr") + field(b""))
        for i in range(100):
            # 20 Hz for both streams, with a nominal 5 ms recording offset.
            shift = 0
            if c == 2:
                shift = {
                    "phase_20": 20,
                    "both": 20,
                    "edge_10": 10,
                    "edge_11": 11,
                    "late_500": 500,
                    "entire_period": 50,
                }.get(case, 5)
                if case == "one_gap" and i == 45:
                    continue
                if case == "blackout" and 40 <= i < 60:
                    continue
                if case == "jitter":
                    shift += i % 3 - 1
                if case == "short_drift" and 40 <= i < 50:
                    shift = 11
            t = 10_000_000_000 + (50 * i + shift) * 1_000_000
            data = b"\0\1\0\0" + struct.pack("<6d", 0.25, 0, 0, 0, 0, 0)
            if c == 2:
                distance = 0.12 if case in ("regression", "both") and i == 45 else 2.8
                data = (
                    b"\0\1\0\0"
                    + struct.pack("<iI", *divmod(t, 10**9))
                    + field(b"ldr\0")
                    + struct.pack(
                        "<7fI3fI",
                        -0.1,
                        0.1,
                        0.1,
                        0.0,
                        0.05,
                        0.03,
                        15.0,
                        3,
                        distance,
                        distance,
                        distance,
                        0,
                    )
                )
            events.append((t, c, rec(5, struct.pack("<HIQQ", c, i + 1, t, t - 1_000_000) + data)))
    buf += b"".join(z for _, _, z in sorted(events)) + rec(15, bytes(4)) + rec(2, bytes(20)) + magic
    return buf


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory to write the cases into")
    root = parser.parse_args().output
    root.mkdir(parents=True, exist_ok=False)
    for case in CASES:
        (root / (case + ".mcap")).write_bytes(build(case))
