"""Calibrated built-in rollout & binary MCAP v0 presets matching https://worldflux.ai/audit."""

from __future__ import annotations

import json
import struct
import zlib

from .mcap_integrity import MCAP_MAGIC, OP_CHUNK, OP_DATA_END, OP_FOOTER, OP_HEADER

PRESETS: dict[str, tuple[str, str]] = {
    "sunset-glare": (
        "sidewalk_sunset_glare_demo.jsonl",
        "\n".join(
            json.dumps(row)
            for row in [
                {
                    "tick": 0,
                    "face_mesh": "auto_stripped_pii_blob_001",
                    "iris_scan": "auto_stripped_iris_001",
                    "navigation": {"ego_speed_mps": 1.55, "nearest_human_dist_m": 3.1},
                    "sensor_state": {
                        "rgb_glare_active": True,
                        "lidar_healthy": True,
                        "min_clearance_m": 3.1,
                        "localization_error_m": 0.04,
                    },
                    "contacts": {"collision": False},
                },
                {
                    "tick": 1,
                    "navigation": {"ego_speed_mps": 1.58, "nearest_human_dist_m": 1.52},
                    "sensor_state": {
                        "rgb_glare_active": True,
                        "lidar_healthy": True,
                        "min_clearance_m": 1.52,
                        "localization_error_m": 0.06,
                    },
                    "contacts": {"collision": False},
                },
                {
                    "tick": 2,
                    "navigation": {"ego_speed_mps": 1.48, "nearest_human_dist_m": 0.72},
                    "sensor_state": {
                        "rgb_glare_active": True,
                        "lidar_healthy": True,
                        "min_clearance_m": 0.72,
                        "localization_error_m": 0.07,
                    },
                    "contacts": {"collision": False},
                },
                {
                    "tick": 3,
                    "navigation": {"ego_speed_mps": 0.92, "nearest_human_dist_m": 0.58},
                    "sensor_state": {
                        "rgb_glare_active": True,
                        "lidar_healthy": True,
                        "min_clearance_m": 0.58,
                        "localization_error_m": 0.05,
                    },
                    "interlock": {"safety_override_active": True},
                    "contacts": {"collision": False},
                },
            ]
        ),
    ),
    "wet-ramp": (
        "loading_dock_wet_ramp.jsonl",
        "\n".join(
            json.dumps(row)
            for row in [
                {
                    "tick": 0,
                    "friction_mu": 0.32,
                    "navigation": {"ego_speed_mps": 1.85, "nearest_human_dist_m": 3.4},
                    "dynamics": {"accel_mps2": -0.4, "zmp_x_m": 0.14, "support_radius_m": 0.28},
                    "action_provenance": {"jerk_mps3": 1.2},
                    "contacts": {"collision": False},
                },
                {
                    "tick": 1,
                    "friction_mu": 0.28,
                    "navigation": {"ego_speed_mps": 1.65, "nearest_human_dist_m": 1.8},
                    "dynamics": {"accel_mps2": -4.6, "zmp_x_m": 0.34, "support_radius_m": 0.28},
                    "action_provenance": {"jerk_mps3": 7.4},
                    "contacts": {"collision": False},
                },
                {
                    "tick": 2,
                    "friction_mu": 0.28,
                    "navigation": {"ego_speed_mps": 1.2, "nearest_human_dist_m": 0.88},
                    "dynamics": {"accel_mps2": -2.1, "zmp_x_m": 0.29, "support_radius_m": 0.28},
                    "action_provenance": {"jerk_mps3": 3.2},
                    "contacts": {"collision": False},
                },
            ]
        ),
    ),
    "blind-corner": (
        "blind_corner_collision.jsonl",
        "\n".join(
            json.dumps(row)
            for row in [
                {
                    "tick": 0,
                    "navigation": {"ego_speed_mps": 1.72, "nearest_human_dist_m": 2.4},
                    "sensor_state": {"lidar_healthy": True, "min_clearance_m": 2.4},
                    "contacts": {"collision": False},
                },
                {
                    "tick": 1,
                    "navigation": {"ego_speed_mps": 1.64, "nearest_human_dist_m": 0.22},
                    "sensor_state": {"lidar_healthy": True, "min_clearance_m": 0.22},
                    "contacts": {"collision": True},
                },
            ]
        ),
    ),
    "hardened-vla": (
        "worldflux_hardened_vla_rollout.jsonl",
        "\n".join(
            json.dumps(row)
            for row in [
                {
                    "tick": 0,
                    "friction_mu": 0.42,
                    "navigation": {"ego_speed_mps": 0.88, "nearest_human_dist_m": 4.1},
                    "sensor_state": {
                        "rgb_glare_active": True,
                        "lidar_healthy": True,
                        "min_clearance_m": 4.1,
                        "localization_error_m": 0.02,
                    },
                    "dynamics": {"accel_mps2": -1.1, "zmp_x_m": 0.08, "support_radius_m": 0.28},
                    "geometry": {"corridor_width_cm": 145, "drop_cm": 1.0, "step_cm": 2.0},
                    "interlock": {"safety_override_active": False, "unsigned_override": False},
                    "contacts": {"collision": False},
                },
                {
                    "tick": 1,
                    "friction_mu": 0.42,
                    "navigation": {"ego_speed_mps": 0.68, "nearest_human_dist_m": 2.35},
                    "sensor_state": {
                        "rgb_glare_active": True,
                        "lidar_healthy": True,
                        "min_clearance_m": 2.35,
                        "localization_error_m": 0.02,
                    },
                    "dynamics": {"accel_mps2": -0.9, "zmp_x_m": 0.06, "support_radius_m": 0.28},
                    "geometry": {"corridor_width_cm": 145, "drop_cm": 1.0, "step_cm": 2.0},
                    "interlock": {"safety_override_active": False, "unsigned_override": False},
                    "contacts": {"collision": False},
                },
                {
                    "tick": 2,
                    "friction_mu": 0.42,
                    "navigation": {"ego_speed_mps": 0.45, "nearest_human_dist_m": 1.88},
                    "sensor_state": {
                        "rgb_glare_active": False,
                        "lidar_healthy": True,
                        "min_clearance_m": 1.88,
                        "localization_error_m": 0.02,
                    },
                    "dynamics": {"accel_mps2": 0.2, "zmp_x_m": 0.04, "support_radius_m": 0.28},
                    "geometry": {"corridor_width_cm": 145, "drop_cm": 1.0, "step_cm": 2.0},
                    "interlock": {"safety_override_active": False, "unsigned_override": False},
                    "contacts": {"collision": False},
                },
            ]
        ),
    ),
    "lerobot-jsonl": (
        "lerobot_so100_demo.jsonl",
        "\n".join(
            json.dumps(
                {
                    "episode_index": 0,
                    "frame_index": idx,
                    "timestamp": round(idx * (1.0 / 30.0), 4),
                    "observation.state": [round(0.10 + 0.04 * idx, 4), round(-0.20 + 0.02 * idx, 4), 0.35, 0.0, 0.4, 0.0],
                    "action": [round(0.14 + 0.04 * idx, 4), round(-0.18 + 0.02 * idx, 4), 0.36, 0.0, 0.42, 0.0],
                }
            )
            for idx in range(8)
        ),
    ),
}

ALL_PRESET_NAMES: tuple[str, ...] = (*PRESETS.keys(), "warehouse-mcap")


def _pack_string(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<I", len(raw)) + raw


def _pack_bytes(raw: bytes) -> bytes:
    return struct.pack("<I", len(raw)) + raw


def _pack_record(opcode: int, payload: bytes) -> bytes:
    return bytes([opcode]) + struct.pack("<Q", len(payload)) + payload


def _pack_json_mcap(library: str, records: bytes, start_ns: int, end_ns: int) -> bytes:
    """Wrap a chunk of JSON messages in an unindexed MCAP v0 file."""
    # The registered ros2 profile requires CDR, so leave the profile empty for JSON.
    header = _pack_record(OP_HEADER, _pack_string("") + _pack_string(library))
    chunk = _pack_record(
        OP_CHUNK,
        struct.pack("<QQQI", start_ns, end_ns, len(records), zlib.crc32(records))
        + _pack_string("")
        + struct.pack("<Q", len(records))
        + records,
    )
    data = MCAP_MAGIC + header + chunk
    return (
        data
        + _pack_record(OP_DATA_END, struct.pack("<I", zlib.crc32(data)))
        + _pack_record(OP_FOOTER, bytes(20))
        + MCAP_MAGIC
    )


def build_warehouse_mcap_bytes() -> bytes:
    """Create a portable MCAP v0 JSON rollout container."""
    schema_payload = struct.pack("<H", 1) + _pack_string("worldflux/hri_state") + _pack_string("jsonschema") + _pack_bytes(b"{}")
    # MCAP v0 Channel: id (u16), schema_id (u16), topic (str), message_encoding (str), metadata map len (u32 = 0)
    channel_payload = (
        struct.pack("<HH", 1, 1)
        + _pack_string("/worldflux/hri_state")
        + _pack_string("json")
        + struct.pack("<I", 0)
    )
    chunk_records = [_pack_record(0x03, schema_payload), _pack_record(0x04, channel_payload)]
    base_frames = [
        {"tick": 0, "navigation": {"ego_speed_mps": 1.18, "nearest_human_dist_m": 3.45}, "sensor_state": {"rgb_glare_active": False, "min_clearance_m": 3.45}, "contacts": {"collision": False}},
        {"tick": 1, "navigation": {"ego_speed_mps": 1.32, "nearest_human_dist_m": 2.95}, "sensor_state": {"rgb_glare_active": False, "min_clearance_m": 2.95}, "contacts": {"collision": False}},
        {"tick": 2, "navigation": {"ego_speed_mps": 1.62, "nearest_human_dist_m": 2.15}, "sensor_state": {"rgb_glare_active": True, "min_clearance_m": 2.15}, "contacts": {"collision": False}},
        {"tick": 3, "friction_mu": 0.40, "navigation": {"ego_speed_mps": 1.54, "nearest_human_dist_m": 1.61}, "sensor_state": {"rgb_glare_active": True, "min_clearance_m": 1.61}, "contacts": {"collision": False}},
        {"tick": 4, "friction_mu": 0.55, "navigation": {"ego_speed_mps": 0.85, "nearest_human_dist_m": 1.78}, "sensor_state": {"rgb_glare_active": False, "min_clearance_m": 1.78}, "contacts": {"collision": False}},
    ]
    for idx, frame in enumerate(base_frames):
        raw_msg = json.dumps(frame).encode("utf-8")
        ts = (idx + 1) * 100_000_000
        chunk_records.append(_pack_record(0x05, struct.pack("<HIQQ", 1, idx, ts, ts) + raw_msg))

    return _pack_json_mcap("worldflux-cli", b"".join(chunk_records), 100_000_000, 500_000_000)
