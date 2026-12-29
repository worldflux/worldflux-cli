"""Build offline conversion controls without ROS. Optional MP4 fixtures require PyAV."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import struct
import zlib

EPOCH = 1_700_000_000_000_000_001
RULES = {
    "schemaVersion": "wf-conversion-v1",
    "delivery_id": "arm-017",
    "clock": "absolute",
    "time_atol_ns": 0,
    "action_atol": 0,
    "state_atol": 0,
}
JOINTS = {
    "action_topic": "/target_joints",
    "state_topic": "/joint_states",
    "joints": ["elbow", "wrist"],
    "max_skew_ns": 2_000_000,
    "episode_index": 0,
}


def rows(episodes=2, size=6):
    return [
        {
            "episode_index": e,
            "frame_index": i,
            "timestamp_ns": EPOCH + i * 100_000_000,
            "action": [e + i / 8, 1 - i / 32],
            "observation.state": [e + i / 16, 1 - i / 64],
        }
        for e in range(episodes)
        for i in range(size)
    ]


def save(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in values), encoding="utf8", newline="\n"
    )


def mcap(*, skew=2_000_000, swap=False, drop=False, duplicate=False, chunk=False, empty=False):
    def field(x):
        return struct.pack("<I", len(x)) + x

    def record(op, body):
        return struct.pack("<BQ", op, len(body)) + body

    def message(t, values):
        data = struct.pack("<iI", *divmod(t, 10**9)) + field(b"arm\0") + struct.pack("<I", 2)
        for joint in reversed(JOINTS["joints"]) if swap else JOINTS["joints"]:
            data += bytes(-len(data) % 4) + field(joint.encode() + b"\0")
        data += bytes(-len(data) % 4) + struct.pack("<I", 2)
        return b"\0\1\0\0" + data + bytes(-len(data) % 8) + struct.pack("<2dII", *values, 0, 0)

    magic = b"\x89MCAP0\r\n"
    header = record(1, field(b"ros2") + field(b"WorldFlux"))
    schema = (
        b"std_msgs/Header header\nstring[] name\nfloat64[] position\nfloat64[] velocity\nfloat64[] effort\n"
        + b"=" * 80
        + b"\nMSG: std_msgs/Header\nbuiltin_interfaces/Time stamp\nstring frame_id\n"
        + b"=" * 80
        + b"\nMSG: builtin_interfaces/Time\nint32 sec\nuint32 nanosec\n"
    )
    data = record(
        3,
        struct.pack("<H", 1)
        + field(b"sensor_msgs/msg/JointState")
        + field(b"ros2msg")
        + field(schema),
    )
    for i, topic in enumerate(
        ["/joint_states", "/target_joints"] + (["/target_joints"] if duplicate else []), 1
    ):
        data += record(
            4, struct.pack("<HH", i, 1) + field(topic.encode()) + field(b"cdr") + bytes(4)
        )
    stamps = []
    for i, row in enumerate([] if empty else rows(1)):
        for channel in range(1, 4 if duplicate else 3):
            if drop and channel == 2 and i == 2:
                continue
            t = row["timestamp_ns"] + (skew if channel != 1 else 0)
            stamps.append(t)
            vector = row["action" if channel != 1 else "observation.state"]
            data += record(5, struct.pack("<HIQQ", channel, i + 1, t, t) + message(t, vector))
    if chunk:
        data = record(
            6,
            struct.pack("<QQQI", min(stamps), max(stamps), len(data), zlib.crc32(data))
            + field(b"")
            + struct.pack("<Q", len(data))
            + data,
        )
    return magic + header + data + record(15, bytes(4)) + record(2, bytes(20)) + magic


def clip(path, ids, rate=10):
    import av

    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w", format="mp4") as output:
        stream = output.add_stream("libx264", rate=rate)
        stream.codec_context.width = 64
        stream.codec_context.height = 48
        stream.codec_context.pix_fmt = "yuv420p"
        stream.codec_context.options = {"qp": "0", "preset": "ultrafast", "g": "1"}
        for i, label in enumerate(ids):
            frame = av.VideoFrame(64, 48, "yuv420p")
            frame.pts = i
            for channel, plane in enumerate(frame.planes):
                plane.update(
                    bytes([128 if channel else (20 + label * 15) % 220]) * plane.buffer_size
                )
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)


def build(root, video=False):
    root.mkdir(parents=True, exist_ok=False)

    def rules(name, **extra):
        (root / name).write_text(
            json.dumps({**RULES, **extra}, indent=2) + "\n", encoding="utf8", newline="\n"
        )

    rules("rules.json")
    rules("ros.json", mcap_source=JOINTS)
    (root / "robot.mcap").write_bytes(mcap(chunk=True))
    save(root / "robot.jsonl", rows(1))
    save(root / "source/data/all.jsonl", rows())
    for e in range(2):
        save(root / f"target/data/part-{e}.jsonl", rows()[e * 6 : e * 6 + 6])
    shifted = rows()
    shifted[8]["action"] = shifted[9]["action"]
    save(root / "shifted.jsonl", shifted)
    if video:
        rules(
            "camera.json",
            cameras={
                "front": {"source": ["videos/full.mp4"], "target": ["videos/a.mp4", "videos/b.mp4"]}
            },
        )
        clip(root / "source/videos/full.mp4", range(12))
        for name, second in [("target", range(6, 12)), ("wrong", range(5, 11))]:
            clip(root / name / "videos/a.mp4", range(6))
            clip(root / name / "videos/b.mp4", second)
        save(root / "wrong/data/all.jsonl", rows())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--video", action="store_true")
    options = parser.parse_args()
    build(options.output, options.video)
