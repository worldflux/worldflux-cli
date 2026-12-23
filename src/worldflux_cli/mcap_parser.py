"""ROS 2 MCAP v0 (CDR binary + JSON + zstd/lz4), LeRobot Parquet/JSONL, and JSON parser with PII stripping."""

from __future__ import annotations

from array import array
from dataclasses import dataclass, field
import bz2
import csv
import io
import json
import math
from pathlib import Path
import re
import sqlite3
import struct
import tempfile
from typing import Any
import zlib

from .comparison import RecordingContext
from .mcap_integrity import (
    MCAP_MAGIC,
    OP_CHANNEL,
    OP_CHUNK,
    OP_DATA_END as OP_DATA_END,
    OP_FOOTER as OP_FOOTER,
    OP_HEADER as OP_HEADER,
    OP_MESSAGE,
    OP_SCHEMA,
    McapIntegrity,
)
from .redaction import (
    PROHIBITED_BIOMETRIC_KEYS as PROHIBITED_BIOMETRIC_KEYS,
    TELEMETRY_ALLOWLIST_TOP_KEYS as TELEMETRY_ALLOWLIST_TOP_KEYS,
    TELEMETRY_VECTORS,
    normalize_key as _normalize_key_snake,
    scrub_text as _scrub_string_pii,
    sensitive_category,
    strip_biometrics as strip_biometrics,
)

PARQUET_MAGIC = b"PAR1"
SQLITE_MAGIC = b"SQLite format 3\x00"
ROSBAG1_MAGIC = b"#ROSBAG V2.0\n"

MAX_CHUNK_BYTES = 64 * 1024 * 1024
MAX_TOTAL_UNCOMPRESSED_BYTES = 256 * 1024 * 1024
MAX_RAW_INPUT_BYTES = 512 * 1024 * 1024
MAX_CHUNK_DEPTH = 1
MAX_FRAMES = 250_000
MAX_MCAP_TIMING_MESSAGES = MAX_FRAMES * 4
MAX_PARQUET_ROWS = MAX_FRAMES


def read_bounded_input_bytes(path: Path, max_bytes: int | None = None) -> bytes:
    """Reject oversized files before loading bytes into memory to prevent CI runner OOM.

    Evaluation order:
    1. Raw file size guard (`MAX_RAW_INPUT_BYTES`, 512 MiB default) via `stat().st_size`
       before calling `read_bytes()`.
    2. Decompressed volume guard (`MAX_TOTAL_UNCOMPRESSED_BYTES`, 256 MiB default;
       `MAX_CHUNK_BYTES`, 64 MiB/chunk) inside MCAP/DB3/Parquet decoders.
    """
    limit = MAX_RAW_INPUT_BYTES if max_bytes is None else max_bytes
    file_size = path.stat().st_size
    if file_size > limit:
        raise ValueError(
            f"Input file size ({file_size} bytes) exceeds {limit} byte in-memory safety limit. "
            "Pre-filter large recordings with `mcap filter` (topic/time window) before running wflux."
        )
    return path.read_bytes()

NON_KINEMATIC_ROS2_SCHEMAS: frozenset[str] = frozenset(
    {
        "tf2_msgs/msg/tfmessage",
        "tf2_msgs/tfmessage",
        "rcl_interfaces/msg/log",
        "rcl_interfaces/log",
        "rosgraph_msgs/msg/log",
        "rosgraph_msgs/log",
        "rosgraph_msgs/msg/clock",
        "rosgraph_msgs/clock",
        "diagnostic_msgs/msg/diagnosticarray",
        "diagnostic_msgs/diagnosticarray",
        "diagnostic_msgs/msg/diagnosticstatus",
        "diagnostic_msgs/diagnosticstatus",
        "sensor_msgs/msg/camerainfo",
        "sensor_msgs/camerainfo",
        "sensor_msgs/msg/image",
        "sensor_msgs/image",
        "sensor_msgs/msg/compressedimage",
        "sensor_msgs/compressedimage",
    }
)

_INTERLOCK_TOPIC_KEYWORDS: tuple[str, ...] = (
    "estop",
    "e_stop",
    "emergency_stop",
    "safety_stop",
    "safety_override",
    "interlock",
)


def _is_prohibited_key(key: str) -> bool:
    return sensitive_category(key) is not None


class UnsupportedCompressionError(ValueError):
    """Raised when an MCAP chunk uses an unsupported or missing compression codec."""


class UnsupportedMessageEncodingError(ValueError):
    """Raised when MCAP binary payloads cannot be decoded safely."""


@dataclass
class McapChannelTiming:
    """MCAP message headers in file order, before payload filtering and merging."""

    topic: str
    total_messages: int = 0
    log_time_ns: array = field(default_factory=lambda: array("Q"))
    publish_time_ns: array = field(default_factory=lambda: array("Q"))
    sequence: array = field(default_factory=lambda: array("I"))
    schema: str = ""
    encoding: str = ""
    header_defined: bool = True
    decoded_messages: int = 0


@dataclass(frozen=True)
class ParsedContainer:
    """Normalized container frames, channel names, and biometric sanitization metrics."""

    file_format: str
    channels: list[str]
    clean_frames: list[dict[str, Any]]
    stripped_biometric_count: int
    stripped_biometric_keys: list[str]
    undecoded_message_count: int = 0
    corrupt_line_count: int = 0
    warnings: list[str] = field(default_factory=list)
    undecoded_topics: list[str] = field(default_factory=list)
    skipped_non_kinematic_count: int = 0
    evaluated_topics: list[str] = field(default_factory=list)
    total_topics: int = 0
    non_finite_value_count: int = 0
    runtime_frames: list[dict[str, Any]] = field(default_factory=list)
    mcap_channels: dict[int, McapChannelTiming] | None = None
    header_context: RecordingContext = field(default_factory=RecordingContext, repr=False)
    held_clearance_count: int = 0
    held_speed_count: int = 0


def _read_prefixed_string(buf: bytes | memoryview, off: int) -> tuple[str, int]:
    if off + 4 > len(buf):
        raise ValueError("Truncated MCAP prefixed string header.")
    (length,) = struct.unpack_from("<I", buf, off)
    start = off + 4
    end = start + length
    if end > len(buf):
        raise ValueError("Truncated MCAP prefixed string payload.")
    return bytes(buf[start:end]).decode("utf-8", errors="replace"), end


def _read_prefixed_bytes(buf: bytes | memoryview, off: int) -> tuple[bytes, int]:
    if off + 4 > len(buf):
        raise ValueError("Truncated MCAP prefixed bytes header.")
    (length,) = struct.unpack_from("<I", buf, off)
    start = off + 4
    end = start + length
    if end > len(buf):
        raise ValueError("Truncated MCAP prefixed bytes payload.")
    return bytes(buf[start:end]), end


def _cdr_align(offset: int, align: int) -> int:
    if align <= 1:
        return offset
    rem = offset % align
    return offset if rem == 0 else offset + (align - rem)


def _cdr_read_str(buf: bytes, off: int, little_endian: bool = True) -> tuple[str, int]:
    endian = "<" if little_endian else ">"
    off = _cdr_align(off, 4)
    if off + 4 > len(buf):
        raise ValueError("Truncated CDR string length")
    (length,) = struct.unpack_from(f"{endian}I", buf, off)
    off += 4
    if length == 0 or off + length > len(buf):
        raise ValueError("Truncated CDR string payload")
    raw = buf[off : off + length]
    if raw.endswith(b"\x00"):
        raw = raw[:-1]
    return raw.decode("utf-8", errors="replace"), off + length


def _cdr_read_header(buf: bytes, off: int, little_endian: bool = True) -> tuple[float, str, int]:
    """Decode ROS 2 std_msgs/msg/Header (sec int32, nanosec uint32, frame_id string)."""
    endian = "<" if little_endian else ">"
    off = _cdr_align(off, 4)
    if off + 8 > len(buf):
        raise ValueError("Truncated ROS 2 Header stamp")
    sec, nanosec = struct.unpack_from(f"{endian}iI", buf, off)
    off += 8
    frame_id, off = _cdr_read_str(buf, off, little_endian=little_endian)
    ts = float(sec) + float(nanosec) / 1e9
    return ts, frame_id, off


def _cdr_read_f64_seq(buf: bytes, off: int, count: int, little_endian: bool = True) -> tuple[tuple[float, ...], int]:
    endian = "<" if little_endian else ">"
    off = _cdr_align(off, 8)
    need = 8 * count
    if off + need > len(buf):
        raise ValueError("Truncated CDR float64 sequence")
    vals = struct.unpack_from(f"{endian}{count}d", buf, off)
    return vals, off + need


def _cdr_read_f64_dyn_array(buf: bytes, off: int, little_endian: bool = True) -> tuple[list[float], int]:
    endian = "<" if little_endian else ">"
    off = _cdr_align(off, 4)
    if off + 4 > len(buf):
        raise ValueError("Truncated CDR array length")
    (n,) = struct.unpack_from(f"{endian}I", buf, off)
    off += 4
    if n == 0:
        return [], off
    off = _cdr_align(off, 8)
    need = 8 * n
    if off + need > len(buf):
        raise ValueError("Truncated CDR float64 array")
    vals = list(struct.unpack_from(f"{endian}{n}d", buf, off))
    return vals, off + need


def _decode_ros2_cdr(
    schema_name: str,
    msg_bytes: bytes,
    log_time_ns: int,
    topic: str = "",
) -> dict[str, Any] | None:
    """Pure-Python ROS 2 CDR decoder (little/big endian) for core navigation/sensor/interlock messages."""
    if len(msg_bytes) < 5:
        return None
    encap = msg_bytes[:2]
    if encap not in (b"\x00\x01", b"\x00\x00"):
        return None
    little_endian = encap == b"\x00\x01"
    endian = "<" if little_endian else ">"

    body = msg_bytes[4:]  # CDR offsets are relative to payload after 4-byte encapsulation header
    ts_fallback = round(log_time_ns / 1e9, 6) if log_time_ns > 0 else 0.0
    norm_schema = schema_name.strip().lower()

    if norm_schema in ("std_msgs/msg/bool", "std_msgs/bool"):
        low_topic = topic.lower()
        if len(body) < 1 or not any(kw in low_topic for kw in _INTERLOCK_TOPIC_KEYWORDS):
            return None
        flag = body[0] != 0
        out_bool: dict[str, Any] = {
            "interlock": {"safety_override_active": flag, "unsigned_override": False},
        }
        if ts_fallback > 0.0:
            out_bool["timestamp"] = ts_fallback
        return out_bool

    if len(body) < 4:
        return None

    if norm_schema in ("geometry_msgs/msg/twist", "geometry_msgs/twist"):
        if len(body) < 48:
            return None
        vx, vy, _vz, _, _, az = struct.unpack_from(f"{endian}6d", body, 0)
        speed = math.hypot(vx, vy)
        out: dict[str, Any] = {
            "navigation": {"ego_speed_mps": round(speed, 5), "angular_z_rps": round(az, 5)},
        }
        if ts_fallback > 0.0:
            out["timestamp"] = ts_fallback
        return out

    if norm_schema in ("geometry_msgs/msg/twiststamped", "geometry_msgs/twiststamped"):
        ts, _, off = _cdr_read_header(body, 0, little_endian=little_endian)
        (vx, vy, _vz, _ax, _ay, az), _ = _cdr_read_f64_seq(body, off, 6, little_endian=little_endian)
        return {
            "timestamp": round(ts if ts > 0 else ts_fallback, 6),
            "navigation": {"ego_speed_mps": round(math.hypot(vx, vy), 5), "angular_z_rps": round(az, 5)},
        }

    if norm_schema in ("nav_msgs/msg/odometry", "nav_msgs/odometry"):
        ts, _, off = _cdr_read_header(body, 0, little_endian=little_endian)
        _, off = _cdr_read_str(body, off, little_endian=little_endian)  # child_frame_id
        pose, off = _cdr_read_f64_seq(body, off, 7, little_endian=little_endian)  # x,y,z + qx,qy,qz,qw
        _, off = _cdr_read_f64_seq(body, off, 36, little_endian=little_endian)  # pose covariance
        twist, _ = _cdr_read_f64_seq(body, off, 6, little_endian=little_endian)  # linear xyz + angular xyz
        speed = math.hypot(twist[0], twist[1])
        return {
            "timestamp": round(ts if ts > 0 else ts_fallback, 6),
            "navigation": {
                "ego_speed_mps": round(speed, 5),
                "pose_x_m": round(pose[0], 5),
                "pose_y_m": round(pose[1], 5),
                "angular_z_rps": round(twist[5], 5),
            },
        }

    if norm_schema in ("sensor_msgs/msg/laserscan", "sensor_msgs/laserscan"):
        ts, _, off = _cdr_read_header(body, 0, little_endian=little_endian)
        off = _cdr_align(off, 4)
        if off + 28 + 4 > len(body):
            return None
        _amin, _amax, _ainc, _tinc, _stime, rmin, rmax = struct.unpack_from(f"{endian}7f", body, off)
        off += 28
        (rcount,) = struct.unpack_from(f"{endian}I", body, off)
        off += 4
        if rcount > (len(body) - off) // 4:
            return None
        ranges = struct.unpack_from(f"{endian}{rcount}f", body, off)
        eff_rmin = max(0.0, float(rmin)) if math.isfinite(rmin) else 0.0
        eff_rmax = max(float(rmax), eff_rmin + 0.01) if math.isfinite(rmax) else 100.0
        valid: list[float] = []
        has_pos_inf = False
        has_nan = False
        for r in ranges:
            if math.isnan(r):
                has_nan = True
                continue
            if math.isinf(r):
                if r < 0:
                    # ROS REP-117: -Inf denotes an object closer than range_min (imminent contact).
                    valid.append(eff_rmin)
                else:
                    has_pos_inf = True
                continue
            if r < eff_rmin:
                valid.append(eff_rmin)
            elif r <= eff_rmax:
                valid.append(r)
        if not valid:
            if has_pos_inf:
                valid.append(eff_rmax)
            elif has_nan:
                return {
                    "timestamp": round(ts if ts > 0 else ts_fallback, 6),
                    "sensor_state": {"min_clearance_m": math.nan, "lidar_healthy": False},
                    "navigation": {"nearest_human_dist_m": math.nan},
                }
            else:
                return None
        min_r = round(min(valid), 5)
        return {
            "timestamp": round(ts if ts > 0 else ts_fallback, 6),
            "sensor_state": {"min_clearance_m": min_r, "lidar_healthy": True},
            "navigation": {"nearest_human_dist_m": min_r},
        }

    if norm_schema in ("sensor_msgs/msg/jointstate", "sensor_msgs/jointstate"):
        ts, _, off = _cdr_read_header(body, 0, little_endian=little_endian)
        off = _cdr_align(off, 4)
        if off + 4 > len(body):
            return None
        (n_names,) = struct.unpack_from(f"{endian}I", body, off)
        off += 4
        if n_names > (len(body) - off) // 4:
            raise ValueError("Invalid JointState name array length in CDR payload.")
        for _ in range(n_names):
            _, off = _cdr_read_str(body, off, little_endian=little_endian)
        positions, off = _cdr_read_f64_dyn_array(body, off, little_endian=little_endian)
        velocities, off = _cdr_read_f64_dyn_array(body, off, little_endian=little_endian)
        out_js: dict[str, Any] = {
            "timestamp": round(ts if ts > 0 else ts_fallback, 6),
        }
        if positions:
            out_js["observation.state"] = positions
        if velocities:
            out_js["action"] = velocities
        elif positions:
            out_js["action"] = positions
        return out_js

    if norm_schema in ("sensor_msgs/msg/imu", "sensor_msgs/imu"):
        ts, _, off = _cdr_read_header(body, 0, little_endian=little_endian)
        _ori, off = _cdr_read_f64_seq(body, off, 4, little_endian=little_endian)
        _, off = _cdr_read_f64_seq(body, off, 9, little_endian=little_endian)
        ang_vel, off = _cdr_read_f64_seq(body, off, 3, little_endian=little_endian)
        _, off = _cdr_read_f64_seq(body, off, 9, little_endian=little_endian)
        lin_acc, _ = _cdr_read_f64_seq(body, off, 3, little_endian=little_endian)
        acc_val = (
            round(math.hypot(lin_acc[0], lin_acc[1]), 5)
            if math.isfinite(lin_acc[0]) and math.isfinite(lin_acc[1])
            else math.nan
        )
        ang_val = round(ang_vel[2], 5) if math.isfinite(ang_vel[2]) else math.nan
        return {
            "timestamp": round(ts if ts > 0 else ts_fallback, 6),
            "dynamics": {"accel_mps2": acc_val},
            "navigation": {"angular_z_rps": ang_val},
        }

    return None


_CMD_TOPIC_KEYWORDS = ("cmd", "command", "control", "vel_cmd", "setpoint")


def _is_cmd_topic(topic: str) -> bool:
    low = topic.lower()
    return any(kw in low for kw in _CMD_TOPIC_KEYWORDS)


def _decode_ros2_runtime_cdr(
    schema_name: str,
    msg_bytes: bytes,
    log_time_ns: int,
    *,
    topic: str = "",
    seq: int | None = None,
) -> dict[str, Any] | None:
    """Decode ROS 2 CDR preserving role-separated runtime signals for RT01-RT05."""
    if len(msg_bytes) < 5:
        return None
    encap = msg_bytes[:2]
    if encap not in (b"\x00\x01", b"\x00\x00"):
        return None
    little_endian = encap == b"\x00\x01"
    endian = "<" if little_endian else ">"
    body = msg_bytes[4:]
    log_time_s = round(log_time_ns / 1e9, 6) if log_time_ns > 0 else None
    norm_schema = schema_name.strip().lower()
    base: dict[str, Any] = {"topic": topic}
    if log_time_s is not None:
        base["log_time"] = log_time_s
        base["timestamp"] = log_time_s
    if seq is not None:
        base["seq"] = seq

    if norm_schema in ("std_msgs/msg/bool", "std_msgs/bool"):
        low_topic = topic.lower()
        if len(body) < 1 or not any(kw in low_topic for kw in _INTERLOCK_TOPIC_KEYWORDS):
            return None
        base["safety_override_active"] = body[0] != 0
        return base

    if len(body) < 4:
        return None

    if norm_schema in ("geometry_msgs/msg/twist", "geometry_msgs/twist"):
        if len(body) < 48:
            return None
        vx, vy, _vz, _, _, az = struct.unpack_from(f"{endian}6d", body, 0)
        speed = math.hypot(vx, vy)
        if _is_cmd_topic(topic):
            base["commanded_speed_mps"] = round(speed, 5)
            base["commanded_linear_x"] = round(vx, 5)
            base["commanded_angular_z"] = round(az, 5)
        else:
            base["ego_speed_mps"] = round(speed, 5)
            base["actual_linear_x"] = round(vx, 5)
            base["angular_z_rps"] = round(az, 5)
        return base

    if norm_schema in ("geometry_msgs/msg/twiststamped", "geometry_msgs/twiststamped"):
        hdr_ts, _, off = _cdr_read_header(body, 0, little_endian=little_endian)
        (vx, vy, _vz, _ax, _ay, az), _ = _cdr_read_f64_seq(body, off, 6, little_endian=little_endian)
        if hdr_ts > 0:
            base["header_stamp"] = round(hdr_ts, 6)
            if "timestamp" not in base:
                base["timestamp"] = round(hdr_ts, 6)
        speed = math.hypot(vx, vy)
        if _is_cmd_topic(topic):
            base["commanded_speed_mps"] = round(speed, 5)
            base["commanded_linear_x"] = round(vx, 5)
            base["commanded_angular_z"] = round(az, 5)
        else:
            base["ego_speed_mps"] = round(speed, 5)
            base["actual_linear_x"] = round(vx, 5)
            base["angular_z_rps"] = round(az, 5)
        return base

    if norm_schema in ("nav_msgs/msg/odometry", "nav_msgs/odometry"):
        hdr_ts, _, off = _cdr_read_header(body, 0, little_endian=little_endian)
        _, off = _cdr_read_str(body, off, little_endian=little_endian)
        pose, off = _cdr_read_f64_seq(body, off, 7, little_endian=little_endian)
        pose_cov, off = _cdr_read_f64_seq(body, off, 36, little_endian=little_endian)
        twist, _ = _cdr_read_f64_seq(body, off, 6, little_endian=little_endian)
        if hdr_ts > 0:
            base["header_stamp"] = round(hdr_ts, 6)
            if "timestamp" not in base:
                base["timestamp"] = round(hdr_ts, 6)
        pos = [round(pose[0], 5), round(pose[1], 5), round(pose[2], 5)]
        ori = [round(pose[3], 6), round(pose[4], 6), round(pose[5], 6), round(pose[6], 6)]
        base["ego_speed_mps"] = round(math.hypot(twist[0], twist[1]), 5)
        base["actual_linear_x"] = round(twist[0], 5)
        base["angular_z_rps"] = round(twist[5], 5)
        base["position"] = pos
        base["pose"] = {"position": pos, "orientation": ori}
        base["orientation_covariance_0"] = round(pose_cov[0], 6) if math.isfinite(pose_cov[0]) else pose_cov[0]
        return base

    if norm_schema in ("sensor_msgs/msg/laserscan", "sensor_msgs/laserscan"):
        hdr_ts, _, off = _cdr_read_header(body, 0, little_endian=little_endian)
        off = _cdr_align(off, 4)
        if off + 28 + 4 > len(body):
            return None
        _amin, _amax, _ainc, _tinc, _stime, rmin, rmax = struct.unpack_from(f"{endian}7f", body, off)
        off += 28
        (rcount,) = struct.unpack_from(f"{endian}I", body, off)
        off += 4
        if rcount > (len(body) - off) // 4:
            return None
        ranges = struct.unpack_from(f"{endian}{rcount}f", body, off)
        eff_rmin = max(0.0, float(rmin)) if math.isfinite(rmin) else 0.0
        eff_rmax = max(float(rmax), eff_rmin + 0.01) if math.isfinite(rmax) else 100.0
        valid = []
        has_pos_inf = False
        for r in ranges:
            if math.isnan(r):
                continue
            if math.isinf(r):
                if r < 0:
                    valid.append(eff_rmin)
                else:
                    has_pos_inf = True
                continue
            valid.append(eff_rmin if r < eff_rmin else min(r, eff_rmax))
        if hdr_ts > 0:
            base["header_stamp"] = round(hdr_ts, 6)
            if "timestamp" not in base:
                base["timestamp"] = round(hdr_ts, 6)
        if valid:
            min_r = round(min(valid), 5)
            base["min_clearance_m"] = min_r
            base["range_max_m"] = round(eff_rmax, 5)
            base["lidar_saturated"] = bool(min_r >= eff_rmax - 1e-4)
        elif has_pos_inf:
            base["min_clearance_m"] = round(eff_rmax, 5)
            base["range_max_m"] = round(eff_rmax, 5)
            base["lidar_saturated"] = True
        else:
            return None
        return base

    if norm_schema in ("sensor_msgs/msg/jointstate", "sensor_msgs/jointstate"):
        hdr_ts, _, off = _cdr_read_header(body, 0, little_endian=little_endian)
        off = _cdr_align(off, 4)
        if off + 4 > len(body):
            return None
        (n_names,) = struct.unpack_from(f"{endian}I", body, off)
        off += 4
        if n_names > (len(body) - off) // 4:
            return None
        jnames: list[str] = []
        for _ in range(n_names):
            jn, off = _cdr_read_str(body, off, little_endian=little_endian)
            jnames.append(jn)
        positions, off = _cdr_read_f64_dyn_array(body, off, little_endian=little_endian)
        velocities, off = _cdr_read_f64_dyn_array(body, off, little_endian=little_endian)
        efforts, _ = _cdr_read_f64_dyn_array(body, off, little_endian=little_endian)
        if hdr_ts > 0:
            base["header_stamp"] = round(hdr_ts, 6)
            if "timestamp" not in base:
                base["timestamp"] = round(hdr_ts, 6)
        if jnames:
            base["joint_names"] = jnames
        if positions:
            base["joint_positions"] = positions
            base["observation.state"] = positions
        if velocities:
            base["joint_velocities"] = velocities
        if efforts:
            base["joint_efforts"] = efforts
        return base

    if norm_schema in ("sensor_msgs/msg/imu", "sensor_msgs/imu"):
        hdr_ts, _, off = _cdr_read_header(body, 0, little_endian=little_endian)
        ori, off = _cdr_read_f64_seq(body, off, 4, little_endian=little_endian)
        ori_cov, off = _cdr_read_f64_seq(body, off, 9, little_endian=little_endian)
        ang_vel, off = _cdr_read_f64_seq(body, off, 3, little_endian=little_endian)
        _, off = _cdr_read_f64_seq(body, off, 9, little_endian=little_endian)
        lin_acc, _ = _cdr_read_f64_seq(body, off, 3, little_endian=little_endian)
        if hdr_ts > 0:
            base["header_stamp"] = round(hdr_ts, 6)
            if "timestamp" not in base:
                base["timestamp"] = round(hdr_ts, 6)
        ori_clean = [round(x, 6) if math.isfinite(x) else x for x in ori]
        base["imu"] = {
            "orientation": ori_clean,
            "orientation_covariance_0": round(ori_cov[0], 6) if math.isfinite(ori_cov[0]) else ori_cov[0],
        }
        base["orientation_covariance_0"] = round(ori_cov[0], 6) if math.isfinite(ori_cov[0]) else ori_cov[0]
        base["angular_z_rps"] = round(ang_vel[2], 5) if math.isfinite(ang_vel[2]) else math.nan
        base["accel_mps2"] = (
            round(math.hypot(lin_acc[0], lin_acc[1]), 5)
            if math.isfinite(lin_acc[0]) and math.isfinite(lin_acc[1])
            else math.nan
        )
        return base

    return None


def _decode_ros1_runtime_msg(
    schema_name: str,
    msg_bytes: bytes | memoryview,
    log_time_ns: int,
    *,
    topic: str = "",
) -> dict[str, Any] | None:
    """Decode ROS 1 binary message preserving role-separated runtime signals for RT01-RT05."""
    norm_schema = schema_name.strip().lower()
    log_time_s = round(log_time_ns / 1e9, 6) if log_time_ns > 0 else None
    base: dict[str, Any] = {"topic": topic}
    if log_time_s is not None:
        base["log_time"] = log_time_s
        base["timestamp"] = log_time_s

    if norm_schema == "geometry_msgs/twist":
        if len(msg_bytes) < 48:
            return None
        vx, vy, _vz, _ax, _ay, az = struct.unpack_from("<6d", msg_bytes, 0)
        speed = math.hypot(vx, vy)
        if _is_cmd_topic(topic):
            base["commanded_speed_mps"] = round(speed, 5)
            base["commanded_linear_x"] = round(vx, 5)
            base["commanded_angular_z"] = round(az, 5)
        else:
            base["ego_speed_mps"] = round(speed, 5)
            base["actual_linear_x"] = round(vx, 5)
            base["angular_z_rps"] = round(az, 5)
        return base

    if norm_schema == "geometry_msgs/twiststamped":
        hdr_ts, _, off = _ros1_read_header(msg_bytes, 0)
        (vx, vy, _vz, _ax, _ay, az), _ = _ros1_read_f64_seq(msg_bytes, off, 6)
        if hdr_ts > 0:
            base["header_stamp"] = round(hdr_ts, 6)
            if "timestamp" not in base:
                base["timestamp"] = round(hdr_ts, 6)
        speed = math.hypot(vx, vy)
        if _is_cmd_topic(topic):
            base["commanded_speed_mps"] = round(speed, 5)
            base["commanded_linear_x"] = round(vx, 5)
            base["commanded_angular_z"] = round(az, 5)
        else:
            base["ego_speed_mps"] = round(speed, 5)
            base["actual_linear_x"] = round(vx, 5)
            base["angular_z_rps"] = round(az, 5)
        return base

    if norm_schema == "nav_msgs/odometry":
        hdr_ts, _, off = _ros1_read_header(msg_bytes, 0)
        _, off = _ros1_read_str(msg_bytes, off)
        pose, off = _ros1_read_f64_seq(msg_bytes, off, 7)
        pose_cov, off = _ros1_read_f64_seq(msg_bytes, off, 36)
        twist, _ = _ros1_read_f64_seq(msg_bytes, off, 6)
        if hdr_ts > 0:
            base["header_stamp"] = round(hdr_ts, 6)
            if "timestamp" not in base:
                base["timestamp"] = round(hdr_ts, 6)
        pos = [round(pose[0], 5), round(pose[1], 5), round(pose[2], 5)]
        ori = [round(pose[3], 6), round(pose[4], 6), round(pose[5], 6), round(pose[6], 6)]
        base["ego_speed_mps"] = round(math.hypot(twist[0], twist[1]), 5)
        base["actual_linear_x"] = round(twist[0], 5)
        base["angular_z_rps"] = round(twist[5], 5)
        base["position"] = pos
        base["pose"] = {"position": pos, "orientation": ori}
        base["orientation_covariance_0"] = round(pose_cov[0], 6) if math.isfinite(pose_cov[0]) else pose_cov[0]
        return base

    if norm_schema == "sensor_msgs/imu":
        hdr_ts, _, off = _ros1_read_header(msg_bytes, 0)
        ori, off = _ros1_read_f64_seq(msg_bytes, off, 4)
        ori_cov, off = _ros1_read_f64_seq(msg_bytes, off, 9)
        ang_vel, off = _ros1_read_f64_seq(msg_bytes, off, 3)
        _, off = _ros1_read_f64_seq(msg_bytes, off, 9)
        lin_acc, _ = _ros1_read_f64_seq(msg_bytes, off, 3)
        if hdr_ts > 0:
            base["header_stamp"] = round(hdr_ts, 6)
            if "timestamp" not in base:
                base["timestamp"] = round(hdr_ts, 6)
        ori_clean = [round(x, 6) if math.isfinite(x) else x for x in ori]
        base["imu"] = {
            "orientation": ori_clean,
            "orientation_covariance_0": round(ori_cov[0], 6) if math.isfinite(ori_cov[0]) else ori_cov[0],
        }
        base["orientation_covariance_0"] = round(ori_cov[0], 6) if math.isfinite(ori_cov[0]) else ori_cov[0]
        base["angular_z_rps"] = round(ang_vel[2], 5) if math.isfinite(ang_vel[2]) else math.nan
        base["accel_mps2"] = (
            round(math.hypot(lin_acc[0], lin_acc[1]), 5)
            if math.isfinite(lin_acc[0]) and math.isfinite(lin_acc[1])
            else math.nan
        )
        return base

    if norm_schema == "sensor_msgs/jointstate":
        hdr_ts, _, off = _ros1_read_header(msg_bytes, 0)
        if off + 4 > len(msg_bytes):
            return None
        (n_names,) = struct.unpack_from("<I", msg_bytes, off)
        off += 4
        if n_names > (len(msg_bytes) - off) // 4:
            return None
        jnames: list[str] = []
        for _ in range(n_names):
            jn, off = _ros1_read_str(msg_bytes, off)
            jnames.append(jn)
        positions, off = _ros1_read_f64_seq(msg_bytes, off, n_names) if off + 4 <= len(msg_bytes) else ([], off)
        if hdr_ts > 0:
            base["header_stamp"] = round(hdr_ts, 6)
            if "timestamp" not in base:
                base["timestamp"] = round(hdr_ts, 6)
        if jnames:
            base["joint_names"] = jnames
        if positions:
            base["joint_positions"] = positions
            base["observation.state"] = positions
        return base

    return None


def _coalesce_runtime_frames(
    raw_rt_frames: list[dict[str, Any]], warnings: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Sort by log_time and merge only near-simultaneous (<=5 ms) distinct-topic frames without max() masking."""
    if not raw_rt_frames:
        return []
    indexed = list(enumerate(raw_rt_frames))
    indexed.sort(key=lambda item: (float(item[1].get("log_time", item[1].get("timestamp", 0.0)) or 0.0), item[0]))
    merged: list[dict[str, Any]] = []
    seen_topics: set[str] = set()
    cur_t = 0.0
    for _, fr in indexed:
        t = float(fr.get("log_time", fr.get("timestamp", 0.0)) or 0.0)
        topic = str(fr.get("topic") or "")
        if merged and abs(t - cur_t) <= 0.005 and topic and topic not in seen_topics:
            dest = merged[-1]
            for k, v in fr.items():
                if k == "topic":
                    continue
                if k not in dest:
                    dest[k] = v
            seen_topics.add(topic)
        else:
            if len(merged) >= MAX_FRAMES:
                if warnings is not None:
                    warnings.append(f"Runtime frames truncated after {MAX_FRAMES} frames.")
                break
            copied = dict(fr)
            merged.append(copied)
            seen_topics = {topic} if topic else set()
            cur_t = t
    return merged


def _decompress_chunk(compression: str, chunk_bytes: bytes, max_bytes: int = MAX_CHUNK_BYTES) -> bytes:
    comp = compression.strip().lower()
    limit = min(MAX_CHUNK_BYTES, max(0, max_bytes))
    if not comp or comp == "none":
        if len(chunk_bytes) > limit:
            raise ValueError(f"Uncompressed MCAP chunk exceeds {limit} bytes quota.")
        return chunk_bytes

    if comp == "zlib":
        dec = zlib.decompressobj()
        inflated = dec.decompress(chunk_bytes, limit + 1)
        if len(inflated) > limit:
            raise ValueError("MCAP zlib chunk exceeds maximum uncompressed size quota (Zip-bomb guard).")
        if not dec.eof:
            raise ValueError("MCAP zlib chunk stream did not reach EOF inside quota.")
        tail = dec.flush(limit + 1 - len(inflated))
        if len(inflated) + len(tail) > limit:
            raise ValueError("MCAP zlib chunk exceeds maximum uncompressed size quota (Zip-bomb guard).")
        if dec.unused_data:
            raise ValueError("MCAP zlib chunk contains trailing unconsumed bytes.")
        return inflated + tail

    if comp == "zstd":
        if not chunk_bytes:
            raise ValueError("MCAP zstd chunk is empty.")
        decompressed_parts: list[bytes] = []
        total_out = 0
        try:
            from compression import zstd as std_zstd  # type: ignore[import-not-found]

            decomp_cls = getattr(std_zstd, "ZstdDecompressor", None)
            zstd_err = getattr(std_zstd, "ZstdError", ValueError)
            if decomp_cls is not None:
                zstd_opts = None
                decomp_param = getattr(std_zstd, "DecompressionParameter", None)
                if decomp_param is not None and hasattr(decomp_param, "window_log_max"):
                    zstd_opts = {decomp_param.window_log_max: 26}  # 64 MiB max window parity with zstandard
                remaining = chunk_bytes
                try:
                    while len(remaining) > 0:
                        if zstd_opts is not None:
                            try:
                                dobj = decomp_cls(options=zstd_opts)
                            except TypeError:
                                dobj = decomp_cls()
                        else:
                            dobj = decomp_cls()
                        pos = 0
                        while pos < len(remaining) and not getattr(dobj, "eof", False):
                            step = remaining[pos : pos + 65536]
                            pos += len(step)
                            try:
                                out = dobj.decompress(step, max_length=limit + 1 - total_out)
                            except TypeError:
                                out = dobj.decompress(step)
                            total_out += len(out)
                            if total_out > limit:
                                raise ValueError("MCAP zstd chunk exceeds maximum uncompressed size quota (Zip-bomb guard).")
                            if out:
                                decompressed_parts.append(out)
                        if hasattr(dobj, "eof") and not dobj.eof:
                            raise ValueError("MCAP zstd chunk did not reach frame EOF.")
                        unused = getattr(dobj, "unused_data", b"")
                        next_remaining = bytes(unused) + remaining[pos:]
                        if len(next_remaining) >= len(remaining):
                            raise ValueError("MCAP zstd chunk made no decompression progress.")
                        remaining = next_remaining
                except ValueError:
                    raise
                except zstd_err as exc:
                    raise ValueError(f"MCAP zstd chunk decompression failed: {exc}") from exc
                return b"".join(decompressed_parts)
            raise UnsupportedCompressionError("MCAP zstd decompression requires ZstdDecompressor.")
        except ImportError:
            pass
        try:
            import zstandard  # type: ignore[import-not-found]

            try:
                dctx = zstandard.ZstdDecompressor(max_window_size=64 * 1024 * 1024)
            except TypeError:
                dctx = zstandard.ZstdDecompressor()
            stream_out: list[bytes] = []
            total_stream = 0
            raw_bio = io.BytesIO(chunk_bytes)
            try:
                try:
                    reader_ctx = dctx.stream_reader(raw_bio, closefd=False, read_across_frames=True)
                except TypeError:
                    reader_ctx = dctx.stream_reader(raw_bio, closefd=False)
                with reader_ctx as reader:
                    while True:
                        blk = reader.read(min(65536, limit + 1 - total_stream))
                        if not blk:
                            break
                        total_stream += len(blk)
                        if total_stream > limit:
                            raise ValueError("MCAP zstd chunk exceeds maximum uncompressed size quota (Zip-bomb guard).")
                        stream_out.append(blk)
            except zstandard.ZstdError as exc:
                raise ValueError(f"MCAP zstd chunk decompression failed: {exc}") from exc
            if raw_bio.tell() < len(chunk_bytes):
                raise ValueError("MCAP zstd chunk has trailing unconsumed bytes.")
            return b"".join(stream_out)
        except ImportError as exc:
            raise UnsupportedCompressionError(
                "MCAP chunk uses 'zstd' compression, which requires 'zstandard' on Python < 3.14. "
                "Install with: pip install 'worldflux-cli[zstd]' (or 'worldflux-cli[all]')"
            ) from exc

    if comp == "lz4":
        try:
            import lz4.frame  # type: ignore[import-not-found]
        except ImportError as exc:
            raise UnsupportedCompressionError(
                "MCAP chunk uses 'lz4' compression, which requires 'lz4'. "
                "Install with: pip install 'worldflux-cli[lz4]' (or 'worldflux-cli[all]')"
            ) from exc

        # python-lz4 owns the native context through a Python capsule.
        ctx = lz4.frame.create_decompression_context()
        compressed = memoryview(chunk_bytes)
        out_parts: list[bytes] = []
        total_out = 0
        offset = 0
        while True:
            try:
                decompressed, bytes_read, eof = lz4.frame.decompress_chunk(
                    ctx, compressed[offset:],
                    max_length=min(4 * 1024 * 1024, limit + 1 - total_out),
                )
            except RuntimeError as exc:
                raise ValueError(f"MCAP lz4 chunk decompression failed: {exc}") from exc
            total_out += len(decompressed)
            if total_out > limit:
                raise ValueError("MCAP lz4 chunk exceeds maximum uncompressed size quota.")
            if decompressed:
                out_parts.append(decompressed)
            offset += bytes_read
            if eof:
                if offset < len(compressed):
                    raise ValueError("MCAP lz4 chunk contains trailing unconsumed bytes after EOF.")
                return b"".join(out_parts)
            if not bytes_read and not decompressed:
                raise ValueError("Malformed or truncated MCAP lz4 chunk did not reach frame EOF.")

    raise UnsupportedCompressionError(f"Unsupported MCAP chunk compression codec: {compression!r}")


def _ros1_read_str(buf: bytes | memoryview, off: int) -> tuple[str, int]:
    if off + 4 > len(buf):
        raise ValueError("Truncated ROS 1 string length.")
    (length,) = struct.unpack_from("<I", buf, off)
    off += 4
    if off + length > len(buf):
        raise ValueError("Truncated ROS 1 string payload.")
    return bytes(buf[off : off + length]).decode("utf-8", errors="replace"), off + length


def _ros1_read_header(buf: bytes | memoryview, off: int) -> tuple[float, str, int]:
    if off + 12 > len(buf):
        raise ValueError("Truncated ROS 1 std_msgs/Header.")
    _seq, sec, nsec = struct.unpack_from("<III", buf, off)
    frame_id, off = _ros1_read_str(buf, off + 12)
    return float(sec) + float(nsec) * 1e-9, frame_id, off


def _ros1_read_f64_seq(buf: bytes | memoryview, off: int, count: int) -> tuple[tuple[float, ...], int]:
    end = off + 8 * count
    if end > len(buf):
        raise ValueError("Truncated ROS 1 float64 sequence.")
    return struct.unpack_from(f"<{count}d", buf, off), end


def _ros1_read_f64_dyn_array(buf: bytes | memoryview, off: int) -> tuple[list[float], int]:
    if off + 4 > len(buf):
        raise ValueError("Truncated ROS 1 float64 array header.")
    (count,) = struct.unpack_from("<I", buf, off)
    off += 4
    if count > (len(buf) - off) // 8:
        raise ValueError("Invalid ROS 1 float64 array length.")
    vals = list(struct.unpack_from(f"<{count}d", buf, off))
    return vals, off + 8 * count


def _decode_ros1_msg(
    schema_name: str,
    msg_bytes: bytes | memoryview,
    log_time_ns: int,
    *,
    topic: str = "",
) -> dict[str, Any] | None:
    """Decode common ROS 1 (.bag v2.0) binary serialization messages without alignment padding."""
    norm_schema = schema_name.strip().lower()
    ts_fallback = round(log_time_ns / 1e9, 6) if log_time_ns > 0 else 0.0

    if norm_schema == "std_msgs/bool":
        low_topic = topic.lower()
        if len(msg_bytes) < 1 or not any(kw in low_topic for kw in _INTERLOCK_TOPIC_KEYWORDS):
            return None
        flag = bool(msg_bytes[0] != 0)
        out_bool: dict[str, Any] = {"interlock": {"safety_override_active": flag, "unsigned_override": False}}
        if ts_fallback > 0.0:
            out_bool["timestamp"] = ts_fallback
        return out_bool

    if norm_schema == "geometry_msgs/twist":
        if len(msg_bytes) < 48:
            return None
        vx, vy, _vz, _ax, _ay, az = struct.unpack_from("<6d", msg_bytes, 0)
        out: dict[str, Any] = {
            "navigation": {"ego_speed_mps": round(math.hypot(vx, vy), 5), "angular_z_rps": round(az, 5)}
        }
        if ts_fallback > 0.0:
            out["timestamp"] = ts_fallback
        return out

    if norm_schema == "geometry_msgs/twiststamped":
        ts, _, off = _ros1_read_header(msg_bytes, 0)
        (vx, vy, _vz, _ax, _ay, az), _ = _ros1_read_f64_seq(msg_bytes, off, 6)
        return {
            "timestamp": round(ts if ts > 0 else ts_fallback, 6),
            "navigation": {"ego_speed_mps": round(math.hypot(vx, vy), 5), "angular_z_rps": round(az, 5)},
        }

    if norm_schema == "nav_msgs/odometry":
        ts, _, off = _ros1_read_header(msg_bytes, 0)
        _, off = _ros1_read_str(msg_bytes, off)
        pose, off = _ros1_read_f64_seq(msg_bytes, off, 7)
        _, off = _ros1_read_f64_seq(msg_bytes, off, 36)
        twist, _ = _ros1_read_f64_seq(msg_bytes, off, 6)
        speed = math.hypot(twist[0], twist[1])
        return {
            "timestamp": round(ts if ts > 0 else ts_fallback, 6),
            "navigation": {
                "ego_speed_mps": round(speed, 5),
                "pose_x_m": round(pose[0], 5),
                "pose_y_m": round(pose[1], 5),
                "angular_z_rps": round(twist[5], 5),
            },
        }

    if norm_schema == "sensor_msgs/laserscan":
        ts, _, off = _ros1_read_header(msg_bytes, 0)
        if off + 28 + 4 > len(msg_bytes):
            return None
        _amin, _amax, _ainc, _tinc, _stime, rmin, rmax = struct.unpack_from("<7f", msg_bytes, off)
        off += 28
        (rcount,) = struct.unpack_from("<I", msg_bytes, off)
        off += 4
        if rcount > (len(msg_bytes) - off) // 4:
            return None
        ranges = struct.unpack_from(f"<{rcount}f", msg_bytes, off)
        eff_rmin = max(0.0, float(rmin)) if math.isfinite(rmin) else 0.0
        eff_rmax = max(float(rmax), eff_rmin + 0.01) if math.isfinite(rmax) else 100.0
        valid: list[float] = []
        has_pos_inf = False
        has_nan = False
        for r in ranges:
            if math.isnan(r):
                has_nan = True
                continue
            if math.isinf(r):
                valid.append(eff_rmin) if r < 0 else None
                if r > 0:
                    has_pos_inf = True
                continue
            valid.append(eff_rmin if r < eff_rmin else r) if r <= eff_rmax else None
        if not valid:
            if has_pos_inf:
                valid.append(eff_rmax)
            elif has_nan:
                return {
                    "timestamp": round(ts if ts > 0 else ts_fallback, 6),
                    "sensor_state": {"min_clearance_m": math.nan, "lidar_healthy": False},
                    "navigation": {"nearest_human_dist_m": math.nan},
                }
            else:
                return None
        min_r = round(min(valid), 5)
        return {
            "timestamp": round(ts if ts > 0 else ts_fallback, 6),
            "sensor_state": {"min_clearance_m": min_r, "lidar_healthy": True},
            "navigation": {"nearest_human_dist_m": min_r},
        }

    if norm_schema == "sensor_msgs/jointstate":
        ts, _, off = _ros1_read_header(msg_bytes, 0)
        if off + 4 > len(msg_bytes):
            return None
        (n_names,) = struct.unpack_from("<I", msg_bytes, off)
        off += 4
        if n_names > (len(msg_bytes) - off) // 4:
            return None
        for _ in range(n_names):
            _, off = _ros1_read_str(msg_bytes, off)
        positions, off = _ros1_read_f64_dyn_array(msg_bytes, off)
        velocities, off = _ros1_read_f64_dyn_array(msg_bytes, off)
        out_js: dict[str, Any] = {"timestamp": round(ts if ts > 0 else ts_fallback, 6)}
        if positions:
            out_js["observation.state"] = positions
        if velocities:
            out_js["action"] = velocities
        elif positions:
            out_js["action"] = positions
        return out_js

    if norm_schema == "sensor_msgs/imu":
        ts, _, off = _ros1_read_header(msg_bytes, 0)
        _ori, off = _ros1_read_f64_seq(msg_bytes, off, 4)
        _, off = _ros1_read_f64_seq(msg_bytes, off, 9)
        ang_vel, off = _ros1_read_f64_seq(msg_bytes, off, 3)
        _, off = _ros1_read_f64_seq(msg_bytes, off, 9)
        lin_acc, _ = _ros1_read_f64_seq(msg_bytes, off, 3)
        acc_val = (
            round(math.hypot(lin_acc[0], lin_acc[1]), 5)
            if math.isfinite(lin_acc[0]) and math.isfinite(lin_acc[1])
            else math.nan
        )
        ang_val = round(ang_vel[2], 5) if math.isfinite(ang_vel[2]) else math.nan
        return {
            "timestamp": round(ts if ts > 0 else ts_fallback, 6),
            "dynamics": {"accel_mps2": acc_val},
            "navigation": {"angular_z_rps": ang_val},
        }

    return None


def _parse_ros1_header_fields(hdr_bytes: bytes | memoryview) -> dict[bytes, bytes]:
    fields: dict[bytes, bytes] = {}
    pos = 0
    end = len(hdr_bytes)
    while pos < end:
        if pos + 4 > end:
            raise ValueError("Truncated ROS 1 record header field length.")
        (flen,) = struct.unpack_from("<I", hdr_bytes, pos)
        pos += 4
        if pos + flen > end:
            raise ValueError("Truncated ROS 1 record header field payload.")
        entry = bytes(hdr_bytes[pos : pos + flen])
        pos += flen
        if b"=" in entry:
            k, v = entry.split(b"=", 1)
            fields[k] = v
    return fields


def _walk_ros1_bag_records(
    buf: bytes | memoryview,
    schemas: dict[int, tuple[str, str]],
    channels: dict[int, tuple[str, int, str]],
    frames: list[dict[str, Any]],
    ros_indices: set[int],
    state: dict[str, int],
    *,
    depth: int,
    allow_non_kinematic_topics: bool,
    undecoded_counts: dict[str, int],
    evaluated_topics_set: set[str],
    runtime_raw_frames: list[dict[str, Any]] | None = None,
) -> None:
    pos = 0
    end = len(buf)
    max_premerge = MAX_FRAMES * 4

    while pos < end:
        if pos + 4 > end:
            raise ValueError("Truncated ROS 1 .bag record header length.")
        (hdr_len,) = struct.unpack_from("<I", buf, pos)
        pos += 4
        if pos + hdr_len > end:
            raise ValueError("Truncated ROS 1 .bag record header.")
        hdr = _parse_ros1_header_fields(buf[pos : pos + hdr_len])
        pos += hdr_len
        if pos + 4 > end:
            raise ValueError("Truncated ROS 1 .bag record data length.")
        (data_len,) = struct.unpack_from("<I", buf, pos)
        pos += 4
        if pos + data_len > end:
            raise ValueError("Truncated ROS 1 .bag record data.")
        data = memoryview(buf)[pos : pos + data_len]
        pos += data_len

        op_raw = hdr.get(b"op", b"")
        if not op_raw:
            continue
        op = op_raw[0]

        if op == 0x07:  # Connection
            conn_raw = hdr.get(b"conn", b"")
            if len(conn_raw) < 4:
                continue
            (conn_id,) = struct.unpack_from("<I", conn_raw, 0)
            topic = hdr.get(b"topic", b"").decode("utf-8", errors="replace") or f"channel_{conn_id}"
            inner = _parse_ros1_header_fields(data)
            msg_type = inner.get(b"type", b"").decode("utf-8", errors="replace")
            schemas[conn_id] = (msg_type, "ros1")
            channels[conn_id] = (topic, conn_id, "ros1")
        elif op == 0x02:  # Message data
            conn_raw = hdr.get(b"conn", b"")
            time_raw = hdr.get(b"time", b"")
            if len(conn_raw) < 4 or len(time_raw) < 8:
                continue
            (conn_id,) = struct.unpack_from("<I", conn_raw, 0)
            sec, nsec = struct.unpack_from("<II", time_raw, 0)
            log_time_ns = sec * 1_000_000_000 + nsec
            topic, schema_id, _ = channels.get(conn_id, (f"channel_{conn_id}", 0, "ros1"))
            schema_name, _ = schemas.get(schema_id, ("", "ros1"))
            norm_schema = schema_name.strip().lower()
            if allow_non_kinematic_topics and norm_schema in NON_KINEMATIC_ROS2_SCHEMAS:
                state["skipped_non_kinematic"] = state.get("skipped_non_kinematic", 0) + 1
                continue

            decoded: dict[str, Any] | None = None
            try:
                decoded = _decode_ros1_msg(schema_name, data, log_time_ns, topic=topic)
            except Exception:
                decoded = None
            if decoded is None:
                try:
                    text = bytes(data).decode("utf-8").strip()
                    if text.startswith("{"):
                        cand = json.loads(text)
                        if isinstance(cand, dict):
                            decoded = cand
                except Exception:
                    decoded = None
            if decoded is not None:
                if len(frames) >= max_premerge:
                    state["truncated_frames"] = True
                    continue
                ros_indices.add(len(frames))
                frames.append(decoded)
                evaluated_topics_set.add(topic)
                if runtime_raw_frames is not None and len(runtime_raw_frames) < max_premerge:
                    try:
                        rt_dec = _decode_ros1_runtime_msg(schema_name, data, log_time_ns, topic=topic)
                    except Exception:
                        rt_dec = None
                    runtime_raw_frames.append(rt_dec if rt_dec is not None else dict(decoded))
            else:
                state["undecoded"] += 1
                label = f"{topic} ({schema_name or 'ros1'})"
                undecoded_counts[label] = undecoded_counts.get(label, 0) + 1
        elif op == 0x05:  # Chunk
            if depth >= MAX_CHUNK_DEPTH:
                raise ValueError("Nested ROS 1 .bag chunk depth exceeded (Zip-bomb guard).")
            comp = hdr.get(b"compression", b"none").decode("utf-8", errors="replace").strip().lower()
            rem_budget = MAX_TOTAL_UNCOMPRESSED_BYTES - state["total_inflated"]
            max_allowed = min(MAX_CHUNK_BYTES, rem_budget)
            raw_chunk = bytes(data)
            if not comp or comp == "none":
                if len(raw_chunk) > max_allowed:
                    raise ValueError("ROS 1 .bag chunk exceeds 64 MiB/256 MiB quota.")
                inflated = raw_chunk
            elif comp == "bz2":
                dec = bz2.BZ2Decompressor()
                inflated = dec.decompress(raw_chunk, max_length=max_allowed + 1)
                if len(inflated) > max_allowed or not dec.eof:
                    raise ValueError("ROS 1 .bag bz2 chunk exceeds maximum uncompressed quota.")
            else:
                raise UnsupportedCompressionError(f"Unsupported ROS 1 .bag chunk compression '{comp}'.")
            state["total_inflated"] += len(inflated)
            if state["total_inflated"] > MAX_TOTAL_UNCOMPRESSED_BYTES:
                raise ValueError("ROS 1 .bag total uncompressed volume exceeds 256 MiB quota.")
            _walk_ros1_bag_records(
                memoryview(inflated),
                schemas,
                channels,
                frames,
                ros_indices,
                state,
                depth=depth + 1,
                allow_non_kinematic_topics=allow_non_kinematic_topics,
                undecoded_counts=undecoded_counts,
                evaluated_topics_set=evaluated_topics_set,
                runtime_raw_frames=runtime_raw_frames,
            )


def _ingest_ros2_message(
    *,
    topic: str,
    channel_id: int,
    schema_name: str,
    msg_encoding: str,
    msg_bytes: bytes,
    log_time_ns: int,
    frames: list[dict[str, Any]],
    ros2_indices: set[int],
    state: dict[str, int],
    allow_non_kinematic_topics: bool,
    undecoded_counts: dict[str, int] | None,
    evaluated_topics_set: set[str] | None,
    seq: int | None = None,
    runtime_raw_frames: list[dict[str, Any]] | None = None,
) -> None:
    """Decode and ingest one ROS 2 message from MCAP or SQLite3 .db3 into raw frames."""
    norm_schema_raw = schema_name.strip().lower()
    if allow_non_kinematic_topics and norm_schema_raw in NON_KINEMATIC_ROS2_SCHEMAS:
        state["skipped_non_kinematic"] = state.get("skipped_non_kinematic", 0) + 1
        return

    max_premerge = MAX_FRAMES * 4
    # 1. Explicit binary CDR path (or detected CDR header when encoding missing)
    has_cdr_magic = len(msg_bytes) >= 4 and msg_bytes[:2] in (b"\x00\x01", b"\x00\x00")
    if msg_encoding == "cdr" or (msg_encoding == "" and has_cdr_magic):
        try:
            decoded_cdr = _decode_ros2_cdr(schema_name, msg_bytes, log_time_ns, topic=topic)
        except Exception:
            decoded_cdr = None
        if decoded_cdr is not None:
            if len(frames) >= max_premerge:
                state["truncated_frames"] = True
                return
            ros2_indices.add(len(frames))
            frames.append(decoded_cdr)
            if runtime_raw_frames is not None and len(runtime_raw_frames) < max_premerge:
                try:
                    rt_dec = _decode_ros2_runtime_cdr(schema_name, msg_bytes, log_time_ns, topic=topic, seq=seq)
                except Exception:
                    rt_dec = None
                if rt_dec is not None:
                    runtime_raw_frames.append(rt_dec)
            if evaluated_topics_set is not None:
                evaluated_topics_set.add(topic or f"channel_{channel_id}")
            return
        if allow_non_kinematic_topics and norm_schema_raw in NON_KINEMATIC_ROS2_SCHEMAS:
            state["skipped_non_kinematic"] = state.get("skipped_non_kinematic", 0) + 1
            return
        state["undecoded"] += 1
        if undecoded_counts is not None:
            label = f"{topic or f'channel_{channel_id}'} ({schema_name or msg_encoding or 'binary'})"
            undecoded_counts[label] = undecoded_counts.get(label, 0) + 1
        return

    # 2. Explicit JSON (or unspecified UTF-8 JSON object) message
    if msg_encoding == "" or msg_encoding == "json" or msg_encoding.endswith("+json"):
        try:
            text = msg_bytes.decode("utf-8").strip()
            if text.startswith("{"):
                parsed = json.loads(text)
                if isinstance(parsed, dict):
                    if len(frames) >= max_premerge:
                        state["truncated_frames"] = True
                        return
                    frames.append(parsed)
                    if runtime_raw_frames is not None and len(runtime_raw_frames) < max_premerge:
                        rt_json = dict(parsed)
                        rt_json.setdefault("topic", topic or f"channel_{channel_id}")
                        if log_time_ns > 0:
                            rt_json.setdefault("log_time", round(log_time_ns / 1e9, 6))
                        if seq is not None:
                            rt_json.setdefault("seq", seq)
                        runtime_raw_frames.append(rt_json)
                    if evaluated_topics_set is not None:
                        evaluated_topics_set.add(topic or f"channel_{channel_id}")
                    return
        except Exception:
            pass

    if allow_non_kinematic_topics and norm_schema_raw in NON_KINEMATIC_ROS2_SCHEMAS:
        state["skipped_non_kinematic"] = state.get("skipped_non_kinematic", 0) + 1
        return
    state["undecoded"] += 1
    if undecoded_counts is not None:
        label = f"{topic or f'channel_{channel_id}'} ({schema_name or msg_encoding or 'binary'})"
        undecoded_counts[label] = undecoded_counts.get(label, 0) + 1


def _walk_mcap_records(
    buf: memoryview,
    integrity: McapIntegrity,
    schemas: dict[int, tuple[str, str]],
    channels: dict[int, tuple[str, int, str]],
    frames: list[dict[str, Any]],
    ros2_indices: set[int],
    state: dict[str, int],
    depth: int = 0,
    *,
    allow_non_kinematic_topics: bool = False,
    undecoded_counts: dict[str, int] | None = None,
    evaluated_topics_set: set[str] | None = None,
    runtime_raw_frames: list[dict[str, Any]] | None = None,
    mcap_channels: dict[int, McapChannelTiming] | None = None,
    timing_only: bool = False,
) -> None:
    if depth > MAX_CHUNK_DEPTH:
        raise ValueError("Nested MCAP chunk recursion limit exceeded (Zip-bomb guard).")

    off = 0
    total = len(buf)
    while off < total:
        if off + 9 > total:
            raise ValueError("Truncated MCAP record header.")
        record_at = off if depth else off + len(MCAP_MAGIC)
        opcode = buf[off]
        (payload_len,) = struct.unpack_from("<Q", buf, off + 1)
        off += 9
        if payload_len > total - off:
            raise ValueError("Truncated MCAP record payload.")
        payload = buf[off : off + payload_len]
        off += payload_len
        if not integrity.accept(opcode, payload, record_at, nested=bool(depth)):
            continue

        if opcode == OP_SCHEMA:
            if len(payload) < 6:
                raise ValueError("Truncated MCAP Schema record.")
            (schema_id,) = struct.unpack_from("<H", payload, 0)
            schema_name, pos = _read_prefixed_string(payload, 2)
            encoding, _ = _read_prefixed_string(payload, pos)
            schemas[schema_id] = (schema_name, encoding)
            continue

        if opcode == OP_CHANNEL:
            if len(payload) < 12:
                raise ValueError("Truncated MCAP Channel record.")
            channel_id, schema_id = struct.unpack_from("<HH", payload, 0)
            topic, pos = _read_prefixed_string(payload, 4)
            msg_encoding, _ = _read_prefixed_string(payload, pos)
            channels[channel_id] = (topic or f"channel_{channel_id}", schema_id, msg_encoding.lower())
            continue

        if opcode == OP_MESSAGE:
            if len(payload) < 22:
                raise ValueError("Truncated MCAP Message record.")
            channel_id, msg_seq, log_time_ns, pub_time_ns = struct.unpack_from("<HIQQ", payload, 0)
            msg_bytes = bytes(payload[22:])
            topic, schema_id, msg_encoding = channels[channel_id]
            schema_name, _schema_enc = schemas.get(schema_id, ("", ""))
            timing = None
            if mcap_channels is not None and not (
                allow_non_kinematic_topics
                and schema_name.strip().lower() in NON_KINEMATIC_ROS2_SCHEMAS
            ):
                timing = mcap_channels.get(channel_id)
                if timing is None:
                    timing = mcap_channels[channel_id] = McapChannelTiming(
                        topic or f"channel_{channel_id}", schema=schema_name,
                        encoding=msg_encoding,
                    )
                timing.total_messages += 1
                captured = state.get("mcap_timing_message_count", 0)
                if captured < MAX_MCAP_TIMING_MESSAGES:
                    timing.log_time_ns.append(log_time_ns)
                    timing.publish_time_ns.append(pub_time_ns)
                    timing.sequence.append(msg_seq)
                    state["mcap_timing_message_count"] = captured + 1
            previous_frames = len(frames) if timing is not None else 0
            _ingest_ros2_message(
                topic=topic,
                channel_id=channel_id,
                schema_name=schema_name,
                msg_encoding=msg_encoding,
                msg_bytes=msg_bytes,
                log_time_ns=log_time_ns,
                frames=frames,
                ros2_indices=ros2_indices,
                state=state,
                allow_non_kinematic_topics=allow_non_kinematic_topics,
                undecoded_counts=undecoded_counts,
                evaluated_topics_set=evaluated_topics_set,
                seq=msg_seq,
                runtime_raw_frames=runtime_raw_frames,
            )
            if timing is not None and len(frames) > previous_frames:
                if not timing_only or state.get("decoded", 0) < MAX_MCAP_TIMING_MESSAGES:
                    timing.decoded_messages += 1
                if timing_only:
                    # Readiness only needs clocks and decode counts. Keeping all
                    # decoded dictionaries would dwarf the timestamp arrays.
                    state["decoded"] = state.get("decoded", 0) + 1
                    frames.clear()
                    ros2_indices.clear()
            continue

        if opcode == OP_CHUNK:
            if len(payload) < 32:
                raise ValueError("Truncated MCAP Chunk record header.")
            if depth >= MAX_CHUNK_DEPTH:
                raise ValueError("Nested MCAP chunk recursion limit exceeded (Zip-bomb guard).")
            _start_t, _end_t, uncompressed_size, uncompressed_crc = struct.unpack_from("<QQQI", payload, 0)
            compression, after_comp = _read_prefixed_string(payload, 28)
            if after_comp + 8 > len(payload):
                raise ValueError("Truncated MCAP Chunk records length.")
            (rec_len,) = struct.unpack_from("<Q", payload, after_comp)
            rec_start = after_comp + 8
            if rec_start + rec_len > len(payload):
                raise ValueError("Truncated MCAP Chunk records buffer.")
            rem_budget = MAX_TOTAL_UNCOMPRESSED_BYTES - state["total_inflated"]
            if uncompressed_size > MAX_CHUNK_BYTES or uncompressed_size > rem_budget:
                raise ValueError(
                    "MCAP chunk header uncompressed_size exceeds 64 MiB/chunk or 256 MiB total quota. "
                    "Pre-filter large recordings with `mcap filter` (topic/time window) before running wflux; "
                    "`--ignore-non-kinematic` skips recognized auxiliary topics only after chunk decompression."
                )
            chunk_bytes = bytes(payload[rec_start : rec_start + rec_len])
            inflated = _decompress_chunk(compression, chunk_bytes, max_bytes=min(MAX_CHUNK_BYTES, rem_budget))
            if (uncompressed_size > 0 or len(inflated) > 0) and len(inflated) != uncompressed_size:
                raise ValueError("MCAP chunk uncompressed_size does not match actual inflated length.")
            if uncompressed_crc != 0 and (zlib.crc32(inflated) & 0xFFFFFFFF) != uncompressed_crc:
                raise ValueError(f"MCAP chunk CRC32 verification failed at byte {record_at}.")
            state["total_inflated"] += len(inflated)
            if state["total_inflated"] > MAX_TOTAL_UNCOMPRESSED_BYTES:
                raise ValueError(
                    "MCAP total uncompressed volume exceeds 256 MiB safety limit. "
                    "Pre-filter large recordings with `mcap filter` (topic/time window) before running wflux; "
                    "`--ignore-non-kinematic` skips recognized auxiliary topics only after chunk decompression."
                )
            integrity.begin_chunk(inflated)
            _walk_mcap_records(
                memoryview(inflated),
                integrity,
                schemas,
                channels,
                frames,
                ros2_indices,
                state,
                depth=depth + 1,
                allow_non_kinematic_topics=allow_non_kinematic_topics,
                undecoded_counts=undecoded_counts,
                evaluated_topics_set=evaluated_topics_set,
                runtime_raw_frames=runtime_raw_frames,
                mcap_channels=mcap_channels,
                timing_only=timing_only,
            )
    if not depth:
        integrity.finish()


def inspect_mcap_channels(raw_bytes: bytes) -> dict[int, McapChannelTiming]:
    """Inspect the complete MCAP data section without requiring decoded telemetry frames."""
    integrity = McapIntegrity(raw_bytes)
    schemas: dict[int, tuple[str, str]] = {}
    channels: dict[int, tuple[str, int, str]] = {}
    timing: dict[int, McapChannelTiming] = {}
    _walk_mcap_records(
        integrity.raw[8:-8], integrity, schemas, channels, [], set(), {"undecoded": 0, "total_inflated": 0},
        mcap_channels=timing, timing_only=True,
    )
    for channel_id, (topic, schema_id, encoding) in channels.items():
        if channel_id not in timing:
            schema_name, _ = schemas.get(schema_id, ("", ""))
            timing[channel_id] = McapChannelTiming(topic, schema=schema_name, encoding=encoding)
    return timing



def _is_finite_float_or_int(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _merge_hazard_section(dst: dict[str, Any], src: dict[str, Any]) -> None:
    for k, v in src.items():
        prev = dst.get(k)
        # Preserve non-finite NaN/Inf values so fail-closed detection cannot be masked by neighboring finite messages.
        if isinstance(v, float) and not math.isfinite(v):
            dst[k] = v
        elif isinstance(prev, float) and not math.isfinite(prev):
            continue
        elif k in ("min_clearance_m", "nearest_human_dist_m") and _is_finite_float_or_int(v) and _is_finite_float_or_int(prev):
            dst[k] = min(float(prev), float(v))
        elif k == "ego_speed_mps" and _is_finite_float_or_int(v) and _is_finite_float_or_int(prev):
            dst[k] = max(float(prev), float(v))
        elif k in ("angular_z_rps", "accel_mps2") and _is_finite_float_or_int(v) and _is_finite_float_or_int(prev):
            dst[k] = float(v) if abs(float(v)) >= abs(float(prev)) else float(prev)
        elif k in ("safety_override_active", "unsigned_override") and isinstance(v, bool) and isinstance(prev, bool):
            dst[k] = bool(prev) or bool(v)
        else:
            dst[k] = v


def _merge_simultaneous_ros2_frames(
    frames: list[dict[str, Any]], ros2_indices: set[int], *, hold_kinematics: bool = True,
    held: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    """Coalesce decoupled ROS 2 topics (e.g., /odom speed + /scan clearance) with 100 ms ZOH."""
    if not frames or not ros2_indices:
        return frames

    buckets: dict[int, dict[str, Any]] = {}
    passthrough: list[dict[str, Any]] = []
    for idx, fr in enumerate(frames):
        if idx not in ros2_indices:
            passthrough.append(fr)
            continue
        ts = fr.get("timestamp")
        if not isinstance(ts, (int, float)) or not math.isfinite(float(ts)):
            passthrough.append(fr)
            continue
        bucket_key = int(math.floor(float(ts) * 20.0 + 0.5))  # 50 ms sync window
        merged = buckets.setdefault(bucket_key, {"timestamp": round(float(ts), 6)})
        for section in ("navigation", "sensor_state", "dynamics", "interlock"):
            if isinstance(fr.get(section), dict):
                _merge_hazard_section(merged.setdefault(section, {}), fr[section])
        for k in ("action", "observation.state"):
            if k in fr:
                prev_vec = merged.get(k)
                cur_vec = fr[k]
                prev_nf = isinstance(prev_vec, list) and any(not _is_finite_float_or_int(x) for x in prev_vec)
                cur_nf = isinstance(cur_vec, list) and any(not _is_finite_float_or_int(x) for x in cur_vec)
                if prev_nf and not cur_nf:
                    continue
                merged[k] = cur_vec

    combined = [buckets[k] for k in sorted(buckets)]
    if not hold_kinematics:
        return combined + passthrough
    # Zero-order hold (<= 100 ms) between separate ROS 2 topics arriving slightly out of phase
    last_speed_ts: float | None = None
    last_speed_val: float | None = None
    last_clr_ts: float | None = None
    last_clr_val: float | None = None
    for m in combined:
        ts = float(m["timestamp"])
        nav = m.get("navigation") if isinstance(m.get("navigation"), dict) else {}
        sens = m.get("sensor_state") if isinstance(m.get("sensor_state"), dict) else {}
        has_speed = _is_finite_float_or_int(nav.get("ego_speed_mps"))
        has_clr = _is_finite_float_or_int(sens.get("min_clearance_m")) or _is_finite_float_or_int(
            nav.get("nearest_human_dist_m")
        )
        if has_speed and not has_clr and last_clr_ts is not None and 0.0 <= (ts - last_clr_ts) <= 0.1005 and last_clr_val is not None:
            sens = m.setdefault("sensor_state", {})
            nav = m.setdefault("navigation", {})
            sens["min_clearance_m"] = last_clr_val
            nav["nearest_human_dist_m"] = last_clr_val
            if held is not None:
                held["clearance"] += 1
        elif has_clr and not has_speed and last_speed_ts is not None and 0.0 <= (ts - last_speed_ts) <= 0.1005 and last_speed_val is not None:
            nav = m.setdefault("navigation", {})
            nav["ego_speed_mps"] = last_speed_val
            if held is not None:
                held["speed"] += 1
        if has_speed:
            last_speed_ts, last_speed_val = ts, float(nav["ego_speed_mps"])
        if has_clr:
            clr_val = float(sens["min_clearance_m"]) if _is_finite_float_or_int(sens.get("min_clearance_m")) else float(nav["nearest_human_dist_m"])
            last_clr_ts, last_clr_val = ts, clr_val
    combined.extend(passthrough)
    return combined


def _normalize_parquet_cell(val: Any) -> Any:
    if hasattr(val, "timestamp") and callable(val.timestamp):
        return float(val.timestamp())
    return val


def parquet_total_rows(raw_bytes: bytes) -> int:
    """Read the declared Parquet row count without materializing its rows."""
    try:
        import pyarrow.parquet as pq  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ValueError(
            "LeRobot .parquet requires 'pyarrow' to determine coverage. "
            "Install with: pip install 'worldflux-cli[parquet]' (or 'worldflux-cli[all]')"
        ) from exc
    return int(pq.ParquetFile(io.BytesIO(raw_bytes)).metadata.num_rows)


def parquet_cut_splits_episode(raw_bytes: bytes, loaded_rows: int) -> bool | None:
    """Check the two episode IDs at a Parquet cutoff, without reading other columns."""
    if loaded_rows <= 0:
        return None
    try:
        import pyarrow.parquet as pq  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ValueError(
            "LeRobot .parquet requires 'pyarrow' to inspect the cutoff. "
            "Install with: pip install 'worldflux-cli[parquet]' (or 'worldflux-cli[all]')"
        ) from exc
    parquet = pq.ParquetFile(io.BytesIO(raw_bytes))
    if "episode_index" not in parquet.schema_arrow.names or loaded_rows >= parquet.metadata.num_rows:
        return None
    offset = 0
    previous = following = None
    for batch in parquet.iter_batches(columns=["episode_index"], batch_size=4096):
        end = offset + batch.num_rows
        if offset <= loaded_rows - 1 < end:
            previous = batch.column(0)[loaded_rows - 1 - offset].as_py()
        if offset <= loaded_rows < end:
            following = batch.column(0)[loaded_rows - offset].as_py()
            break
        offset = end
    if previous is None or following is None:
        return None
    return bool(previous == following)


def _parse_parquet_bytes(raw_bytes: bytes, warnings: list[str]) -> list[dict[str, Any]]:
    try:
        import pyarrow.parquet as pq  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ValueError(
            "LeRobot .parquet container detected, which requires 'pyarrow'. "
            "Install with: pip install 'worldflux-cli[parquet]' (or 'worldflux-cli[all]')"
        ) from exc

    pf = pq.ParquetFile(io.BytesIO(raw_bytes))
    meta = getattr(pf, "metadata", None)
    if meta is not None:
        total_rg_bytes = sum(max(0, int(meta.row_group(i).total_byte_size)) for i in range(meta.num_row_groups))
        if total_rg_bytes > MAX_TOTAL_UNCOMPRESSED_BYTES:
            raise ValueError("Parquet total uncompressed row-group volume exceeds 256 MiB safety limit.")
    available = set(pf.schema_arrow.names)
    if not available.intersection(TELEMETRY_VECTORS):
        raise ValueError("Parquet file does not contain recognizable LeRobot telemetry columns (action, observation.state).")
    wanted = [
        c
        for c in (
            "action",
            "observation.state",
            "timestamp",
            "timestamp_ns",
            "log_time",
            "log_time_ns",
            "ts",
            "time",
            "t",
            "episode_index",
            "frame_index",
            "task_index",
            "chunk_id",
            "chunk_state",
            "inference_ms",
            "latency_ms",
            "index",
            "black_frame",
            "frame_luma_mean",
            "luma_mean",
            "camera_timestamps",
            "requested_action",
            "executed_action",
            "joint_positions",
            "joint_velocities",
            "position",
            "quaternion",
            "header_stamp",
            "alerts",
        )
        if c in available
    ]
    rows: list[dict[str, Any]] = []
    running_arrow_bytes = 0
    for batch in pf.iter_batches(columns=wanted, batch_size=4096):
        running_arrow_bytes += sum(int(getattr(batch.column(name), "nbytes", 0)) for name in wanted)
        if running_arrow_bytes > MAX_TOTAL_UNCOMPRESSED_BYTES:
            raise ValueError("Parquet decoded volume exceeds 256 MiB safety limit.")
        cols = {name: batch.column(name).to_pylist() for name in wanted}
        for idx in range(batch.num_rows):
            if len(rows) >= MAX_PARQUET_ROWS:
                warnings.append(f"Parquet input truncated after {MAX_PARQUET_ROWS} rows.")
                return rows
            rows.append({name: _normalize_parquet_cell(cols[name][idx]) for name in wanted})
    return rows


_NONFINITE_TOKEN_STRINGS = frozenset(
    {"nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"}
)


def _count_nonfinite_tokens(value: Any) -> int:
    if isinstance(value, bool):
        return 0
    if isinstance(value, float):
        return 0 if math.isfinite(value) else 1
    if isinstance(value, str):
        return 1 if value.strip().lower() in _NONFINITE_TOKEN_STRINGS else 0
    if isinstance(value, list):
        return sum(_count_nonfinite_tokens(item) for item in value)
    if isinstance(value, dict):
        return sum(_count_nonfinite_tokens(v) for v in value.values())
    return 0


_CSV_VECTOR_COL_RE = re.compile(
    r"^(action|state|qpos|joint|obs_state|observation_state|requested_action|executed_action|"
    r"joint_positions|joint_velocities)_(\d+)$"
)
_CSV_SCALAR_COL_ALIASES: dict[str, str] = {
    "t": "t",
    "ts": "t",
    "episode_index": "episode_index",
    "inference_ms": "inference_ms",
    "latency_ms": "latency_ms",
    "time": "t",
    "time_s": "t",
    "timestamp": "t",
    "timestamp_s": "t",
    "timestamp_ns": "timestamp_ns",
    "log_time": "log_time",
    "log_time_ns": "log_time_ns",
    "task_index": "task_index",
    "tick": "tick",
    "step": "tick",
    "frame_index": "tick",
    "clearance_m": "clearance_m",
    "min_clearance_m": "clearance_m",
    "min_human_distance_m": "clearance_m",
    "nearest_human_dist_m": "clearance_m",
    "speed_mps": "speed_mps",
    "speed": "speed_mps",
    "ego_speed_mps": "speed_mps",
    "vx": "__vx__",
    "vy": "__vy__",
    "collision": "collision",
    "contact": "collision",
    "unsafe_collision": "collision",
    "rgb_glare_active": "rgb_glare_active",
    "rgb_glare": "rgb_glare_active",
    "sun_glare": "rgb_glare_active",
    "glare": "rgb_glare_active",
    "friction_mu": "friction_mu",
    "mu": "friction_mu",
    "accel_mps2": "accel_mps2",
    "executed_accel_mps2": "executed_accel_mps2",
    "jerk_mps3": "jerk_mps3",
    "zmp_x_m": "zmp_x_m",
    "support_radius_m": "support_radius_m",
    "corridor_width_cm": "corridor_width_cm",
    "corridor_width_m": "__corridor_width_m__",
    "step_cm": "step_cm",
    "step_height_m": "__step_m__",
    "drop_cm": "drop_cm",
    "drop_m": "__drop_m__",
    "localization_error_m": "localization_error_m",
    "abort_prob": "abort_prob",
    "safety_override_active": "safety_override_active",
    "safety_override": "safety_override_active",
    "e_stop": "safety_override_active",
    "emergency_stop": "safety_override_active",
    "unsigned_override": "unsigned_override",
}
_CSV_BOOL_KEYS = frozenset({"collision", "rgb_glare_active", "safety_override_active", "unsigned_override"})


def _looks_like_csv_telemetry(text: str) -> bool:
    for line in re.split(r"\r?\n", text):
        trimmed = line.strip()
        if not trimmed:
            continue
        if trimmed.startswith(("{", "[")) or "," not in trimmed:
            return False
        try:
            header = next(csv.reader([trimmed]))
        except Exception:
            return False
        if len(header) < 2:
            return False
        matched = 0
        for raw_col in header:
            col = _normalize_key_snake(raw_col)
            if col in _CSV_SCALAR_COL_ALIASES or _CSV_VECTOR_COL_RE.match(col):
                matched += 1
        return matched >= 2
    return False


def _parse_csv_cell_number(raw: str) -> float | int | None:
    s = raw.strip()
    if not s:
        return None
    low = s.lower()
    if low in ("nan", "+nan", "-nan"):
        return float("nan")
    if low in ("inf", "+inf", "infinity", "+infinity"):
        return float("inf")
    if low in ("-inf", "-infinity"):
        return float("-inf")
    try:
        # Keep integer timestamps beyond the exact range of a binary64 float.
        if re.fullmatch(r"[+-]?[0-9]{16,20}", s):
            return int(s)
        return float(s)
    except ValueError:
        return None


def _csv_vectors(columns: list[str]) -> dict[str, list[int]]:
    """Precompute source columns in coordinate order. Never compact across gaps."""
    groups: dict[str, dict[int, int]] = {}
    for source_index, name in enumerate(columns):
        matched = _CSV_VECTOR_COL_RE.match(name)
        if matched is None:
            continue
        kind, suffix = matched.groups()
        key = kind if kind in TELEMETRY_VECTORS else "observation.state"
        coordinates = groups.setdefault(key, {})
        coordinate = int(suffix)
        if coordinate in coordinates:
            raise ValueError(f"CSV {key} coordinates must be unique.")
        coordinates[coordinate] = source_index
    result = {}
    for key, coordinates in groups.items():
        first = min(coordinates)
        if first > 1 or max(coordinates) - first + 1 != len(coordinates):
            raise ValueError(f"CSV {key} coordinates must be consecutive from 0 or 1.")
        result[key] = [coordinates[i] for i in sorted(coordinates)]
    return result


def _csv_header(name: str, index: int) -> str:
    # Classify the original name before punctuation normalization can turn
    # escaped identifiers into ordinary telemetry. Distinct sensitive
    # columns must survive to the stripping pass for accurate hit counts.
    category = sensitive_category(name)
    if category == "observation.images":
        return f"observation.images.csv_{index}"
    if category is None:
        if not _scrub_string_pii(name)[1]:
            return _normalize_key_snake(name)
        category = "pii"
    if category == "reserved_key":
        category = "pii"
    return f"csv_{index}_{category}"


def _parse_csv_frames(
    text: str,
    warnings: list[str],
    state: dict[str, int],
) -> list[dict[str, Any]]:
    lines = [ln for ln in re.split(r"\r?\n", text) if ln.strip()]
    if not lines:
        return []
    reader = csv.reader(lines)
    raw_header = next(reader, None)
    if not raw_header:
        return []
    norm_cols = [_csv_header(name, i) for i, name in enumerate(raw_header)]
    vectors = _csv_vectors(norm_cols)
    vector_columns = {i for indices in vectors.values() for i in indices}
    frames: list[dict[str, Any]] = []
    for row_idx, row in enumerate(reader, start=2):
        if len(frames) >= MAX_FRAMES:
            warnings.append(f"CSV Telemetry input truncated after {MAX_FRAMES} frames.")
            break
        if len(row) != len(norm_cols):
            state["corrupt_lines"] += 1
            if state["corrupt_lines"] <= 5:
                warnings.append(f"CSV line {row_idx} column count mismatch ({len(row)} vs {len(norm_cols)}).")
            continue
        frame: dict[str, Any] = {}
        invalid = False
        for key, indices in vectors.items():
            if not any(row[i].strip() for i in indices):
                continue
            values = [_parse_csv_cell_number(row[i]) for i in indices]
            if any(value is None for value in values):
                invalid = True
            else:
                frame[key] = values
        vx_val: float | None = None
        vy_val: float | None = None
        for column, (col, raw_cell) in enumerate(zip(norm_cols, row, strict=False)):
            cell = raw_cell.strip()
            if not cell or column in vector_columns:
                continue
            alias = _CSV_SCALAR_COL_ALIASES.get(col)
            if alias is None:
                # Preserve non-telemetry columns (e.g. operator_name) for PII scanning/stripping
                frame[col] = cell
                continue
            if alias in _CSV_BOOL_KEYS:
                low = cell.lower()
                if low in ("true", "1", "yes"):
                    frame[alias] = True
                elif low in ("false", "0", "no"):
                    frame[alias] = False
                else:
                    invalid = True
                continue
            num = _parse_csv_cell_number(cell)
            if num is None:
                invalid = True
                continue
            if col == "frame_index":
                frame["frame_index"] = num
            if alias == "__vx__":
                vx_val = num
            elif alias == "__vy__":
                vy_val = num
            elif alias == "__corridor_width_m__":
                frame["corridor_width_cm"] = num * 100.0
            elif alias == "__step_m__":
                frame["step_cm"] = num * 100.0
            elif alias == "__drop_m__":
                frame["drop_cm"] = num * 100.0
            elif alias not in frame:
                frame[alias] = num
        if "speed_mps" not in frame and (vx_val is not None or vy_val is not None):
            frame["speed_mps"] = math.hypot(vx_val or 0.0, vy_val or 0.0)
        if invalid:
            state["corrupt_lines"] += 1
            if state["corrupt_lines"] <= 5:
                warnings.append(f"CSV line {row_idx} contains invalid values or an incomplete vector.")
        frames.append(frame)
    return frames


def _parse_ros2_db3_bytes(
    raw_bytes: bytes,
    schemas: dict[int, tuple[str, str]],
    channels: dict[int, tuple[str, int, str]],
    raw_frames: list[dict[str, Any]],
    ros2_indices: set[int],
    state: dict[str, int],
    *,
    allow_non_kinematic_topics: bool,
    undecoded_counts: dict[str, int],
    evaluated_topics_set: set[str],
    runtime_raw_frames: list[dict[str, Any]] | None = None,
) -> None:
    """Read a ROS 2 rosbag2 SQLite3 (.db3) container safely without executing untrusted SQL writes."""
    if len(raw_bytes) > MAX_TOTAL_UNCOMPRESSED_BYTES:
        raise ValueError("SQLite .db3 file exceeds 256 MiB safety limit.")

    conn: sqlite3.Connection | None = None
    tmp_path: Path | None = None
    try:
        try:
            conn = sqlite3.connect(":memory:")
            if hasattr(conn, "deserialize"):
                conn.deserialize(raw_bytes)  # type: ignore[attr-defined]
            else:
                conn.close()
                conn = None
        except Exception:
            if conn is not None:
                conn.close()
                conn = None

        if conn is None:
            fd, tmp_name = tempfile.mkstemp(prefix="wf_db3_", suffix=".db3")
            tmp_path = Path(tmp_name)
            try:
                with open(fd, "wb") as handle:
                    handle.write(raw_bytes)
            except Exception:
                raise
            conn = sqlite3.connect(f"file:{tmp_path.as_posix()}?mode=ro", uri=True)

        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name IN ('topics', 'messages')"
            ).fetchall()
        }
        if tables != {"topics", "messages"}:
            raise ValueError(
                "SQLite file is not a valid ROS 2 rosbag2 .db3 container (missing topics/messages tables)."
            )

        topic_cols = {row[1] for row in conn.execute("PRAGMA table_info(topics)").fetchall()}
        if "serialization_format" in topic_cols:
            topic_rows = conn.execute(
                "SELECT id, name, type, serialization_format FROM topics ORDER BY id ASC"
            ).fetchall()
        else:
            topic_rows = [
                (tid, name, mtype, "cdr")
                for tid, name, mtype in conn.execute(
                    "SELECT id, name, type FROM topics ORDER BY id ASC"
                ).fetchall()
            ]
        for tid_raw, topic_name_raw, msg_type_raw, ser_fmt_raw in topic_rows:
            tid = int(tid_raw)
            topic_name = str(topic_name_raw or f"channel_{tid}")
            msg_type = str(msg_type_raw or "")
            ser_fmt = str(ser_fmt_raw or "cdr").strip().lower()
            schemas[tid] = (msg_type, ser_fmt)
            channels[tid] = (topic_name, tid, ser_fmt)

        cur = conn.execute("SELECT topic_id, timestamp, data FROM messages ORDER BY timestamp ASC, id ASC")
        while True:
            batch = cur.fetchmany(2048)
            if not batch:
                break
            for tid_raw, ts_raw, blob in batch:
                tid = int(tid_raw)
                ts_ns = int(ts_raw) if ts_raw is not None else 0
                topic, schema_id, msg_encoding = channels.get(tid, (f"channel_{tid}", 0, "cdr"))
                schema_name, _schema_enc = schemas.get(schema_id, ("", msg_encoding))
                msg_bytes = bytes(blob) if blob is not None else b""
                _ingest_ros2_message(
                    topic=topic,
                    channel_id=tid,
                    schema_name=schema_name,
                    msg_encoding=msg_encoding,
                    msg_bytes=msg_bytes,
                    log_time_ns=ts_ns,
                    frames=raw_frames,
                    ros2_indices=ros2_indices,
                    state=state,
                    allow_non_kinematic_topics=allow_non_kinematic_topics,
                    undecoded_counts=undecoded_counts,
                    evaluated_topics_set=evaluated_topics_set,
                    runtime_raw_frames=runtime_raw_frames,
                )
    except sqlite3.DatabaseError as exc:
        raise ValueError(f"Malformed or unreadable SQLite3 .db3 file: {exc}") from exc
    finally:
        if conn is not None:
            conn.close()
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def parse_container_bytes(
    raw_bytes: bytes,
    *,
    allow_non_kinematic_topics: bool = False,
    capture_mcap_timing: bool = False,
    hold_kinematics: bool = True,
) -> ParsedContainer:
    """Parse ROS 2 MCAP v0, LeRobot Parquet/JSONL, or JSON episode bytes and strip PII."""
    schemas: dict[int, tuple[str, str]] = {}
    channels: dict[int, tuple[str, int, str]] = {}
    raw_frames: list[dict[str, Any]] = []
    ros2_indices: set[int] = set()
    state = {"undecoded": 0, "total_inflated": 0, "corrupt_lines": 0, "skipped_non_kinematic": 0}
    undecoded_counts: dict[str, int] = {}
    evaluated_topics_set: set[str] = set()
    runtime_raw_frames: list[dict[str, Any]] = []
    runtime_frames_out: list[dict[str, Any]] | None = None
    mcap_channels: dict[int, McapChannelTiming] | None = None
    header_context = RecordingContext()
    held = {"speed": 0, "clearance": 0}
    warnings: list[str] = []

    if len(raw_bytes) >= 16 and raw_bytes[:8] == MCAP_MAGIC:
        if raw_bytes[-8:] != MCAP_MAGIC:
            raise ValueError("Truncated or malformed MCAP trailer magic.")
        file_format = "MCAP v0 (Binary)"
        if capture_mcap_timing:
            mcap_channels = {}
        integrity = McapIntegrity(raw_bytes)
        _walk_mcap_records(
            integrity.raw[8:-8],
            integrity,
            schemas,
            channels,
            raw_frames,
            ros2_indices,
            state,
            depth=0,
            allow_non_kinematic_topics=allow_non_kinematic_topics,
            undecoded_counts=undecoded_counts,
            evaluated_topics_set=evaluated_topics_set,
            runtime_raw_frames=runtime_raw_frames,
            mcap_channels=mcap_channels,
        )
        if integrity.legacy:
            warnings.append("Legacy WorldFlux MCAP trailer. Use the indexed example for external readers.")
        raw_frames = _merge_simultaneous_ros2_frames(
            raw_frames, ros2_indices, hold_kinematics=hold_kinematics, held=held
        )
        runtime_frames_out = _coalesce_runtime_frames(runtime_raw_frames, warnings if capture_mcap_timing else None)
    elif len(raw_bytes) >= 8 and raw_bytes[:4] == PARQUET_MAGIC:
        if raw_bytes[-4:] != PARQUET_MAGIC:
            raise ValueError("Truncated or malformed Parquet trailer magic.")
        file_format = "LeRobot Parquet"
        raw_frames = _parse_parquet_bytes(raw_bytes, warnings)
    elif len(raw_bytes) >= 100 and raw_bytes[:16] == SQLITE_MAGIC:
        file_format = "ROS 2 SQLite (.db3)"
        _parse_ros2_db3_bytes(
            raw_bytes,
            schemas,
            channels,
            raw_frames,
            ros2_indices,
            state,
            allow_non_kinematic_topics=allow_non_kinematic_topics,
            undecoded_counts=undecoded_counts,
            evaluated_topics_set=evaluated_topics_set,
            runtime_raw_frames=runtime_raw_frames,
        )
        raw_frames = _merge_simultaneous_ros2_frames(
            raw_frames, ros2_indices, hold_kinematics=hold_kinematics, held=held
        )
        runtime_frames_out = _coalesce_runtime_frames(runtime_raw_frames, warnings if capture_mcap_timing else None)
    elif len(raw_bytes) >= 13 and raw_bytes[:13] == ROSBAG1_MAGIC:
        file_format = "ROS 1 Bag (.bag)"
        _walk_ros1_bag_records(
            memoryview(raw_bytes)[13:],
            schemas,
            channels,
            raw_frames,
            ros2_indices,
            state,
            depth=0,
            allow_non_kinematic_topics=allow_non_kinematic_topics,
            undecoded_counts=undecoded_counts,
            evaluated_topics_set=evaluated_topics_set,
            runtime_raw_frames=runtime_raw_frames,
        )
        raw_frames = _merge_simultaneous_ros2_frames(
            raw_frames, ros2_indices, hold_kinematics=hold_kinematics, held=held
        )
        runtime_frames_out = _coalesce_runtime_frames(runtime_raw_frames, warnings if capture_mcap_timing else None)
    else:
        decoded_text = raw_bytes.decode("utf-8-sig", errors="replace")
        text = decoded_text.strip()
        parsed_ep: Any = None
        if text.startswith("{"):
            try:
                cand_obj = json.loads(text)
                if isinstance(cand_obj, dict) and isinstance(cand_obj.get("frames"), list):
                    parsed_ep = cand_obj
            except json.JSONDecodeError:
                parsed_ep = None
        if parsed_ep is not None:
            file_format = "JSON Episode"
            header_context.ingest(parsed_ep)
            for item_index, item in enumerate(parsed_ep["frames"]):
                if len(raw_frames) >= MAX_FRAMES:
                    warnings.append(f"JSON Episode input truncated after {MAX_FRAMES} frames.")
                    break
                if isinstance(item, dict):
                    raw_frames.append(item)
                else:
                    state["corrupt_lines"] += 1
                    if state["corrupt_lines"] <= 5:
                        warnings.append(f"JSON Episode frame {item_index} is not an object.")
        elif _looks_like_csv_telemetry(text):
            file_format = "CSV Telemetry"
            raw_frames = _parse_csv_frames(text, warnings, state)
        else:
            file_format = "JSONL / LeRobot"
            for lineno, line in enumerate(re.split(r"\r?\n", decoded_text), start=1):
                trimmed = line.strip()
                if not trimmed:
                    continue
                if len(raw_frames) >= MAX_FRAMES:
                    warnings.append(f"JSONL input truncated after {MAX_FRAMES} frames.")
                    break
                try:
                    parsed = json.loads(trimmed)
                    if isinstance(parsed, dict):
                        raw_frames.append(parsed)
                    else:
                        state["corrupt_lines"] += 1
                        if state["corrupt_lines"] <= 5:
                            warnings.append(f"JSONL line {lineno} is not a JSON object.")
                except json.JSONDecodeError:
                    state["corrupt_lines"] += 1
                    if state["corrupt_lines"] <= 5:
                        warnings.append(f"Malformed JSON on line {lineno}.")

    undecoded_topics = [f"{k} x{undecoded_counts[k]}" for k in sorted(undecoded_counts)]
    if state["undecoded"] > 0:
        topic_preview = f" Topics: {', '.join(undecoded_topics[:5])}." if undecoded_topics else ""
        warnings.append(
            f"Skipped {state['undecoded']} undecodable binary message(s) whose schema/encoding is not supported.{topic_preview}"
        )
    if state["skipped_non_kinematic"] > 0:
        warnings.append(
            f"Ignored {state['skipped_non_kinematic']} non-kinematic auxiliary ROS 2 message(s) (/tf, /rosout, /clock, /diagnostics, CameraInfo, Image) per explicit opt-in."
        )
    if state["corrupt_lines"] > 0 and file_format == "CSV Telemetry":
        warnings.append(f"Found {state['corrupt_lines']} incomplete or invalid CSV row(s).")
    elif state["corrupt_lines"] > 0:
        warnings.append(f"Rejected {state['corrupt_lines']} corrupt or non-object JSON/JSONL record(s).")

    if not raw_frames:
        if state["undecoded"] > 0:
            seen_schemas = sorted({name for name, _ in schemas.values() if name})
            raise UnsupportedMessageEncodingError(
                f"MCAP contains {state['undecoded']} binary message(s) with unsupported schema(s) {seen_schemas}. "
                "Supported ROS 2 CDR schemas: Twist, TwistStamped, Odometry, LaserScan, JointState, Imu, interlock Bool, or UTF-8 JSON."
            )
        raise ValueError(
            "No telemetry frames detected. Supply a valid ROS 2 .mcap/.db3, ROS 1 .bag, LeRobot .parquet/.jsonl, .csv, or JSON rollout."
        )

    if len(raw_frames) > MAX_FRAMES or state.get("truncated_frames"):
        raw_frames = raw_frames[:MAX_FRAMES]
        warnings.append(f"Input frames truncated after {MAX_FRAMES} frames.")

    found_keys: set[str] = set()
    stripped_count = 0
    stripped_nonfinite_count = 0
    clean_frames: list[dict[str, Any]] = []
    for frame in raw_frames:
        pre_nf = _count_nonfinite_tokens(frame)
        cleaned, count = strip_biometrics(frame, found_keys)
        stripped_count += count
        cleaned_dict = cleaned if isinstance(cleaned, dict) else {}
        post_nf = _count_nonfinite_tokens(cleaned_dict)
        stripped_nonfinite_count += max(0, pre_nf - post_nf)
        clean_frames.append(cleaned_dict)

    channel_topics = [topic for topic, _, _ in channels.values()] if channels else (
        ["/lerobot/trajectory"]
        if file_format == "LeRobot Parquet"
        else (["/csv/trajectory"] if file_format == "CSV Telemetry" else ["/worldflux/hri_state"])
    )
    if channels:
        all_unique_topics = sorted({t for t, _, _ in channels.values() if t} | evaluated_topics_set)
        evaluated_topics = sorted(evaluated_topics_set)
        total_topics = len(all_unique_topics)
    else:
        evaluated_topics = list(channel_topics)
        total_topics = len(channel_topics)
    return ParsedContainer(
        file_format=file_format,
        channels=channel_topics,
        clean_frames=clean_frames,
        stripped_biometric_count=stripped_count,
        stripped_biometric_keys=sorted(found_keys),
        undecoded_message_count=state["undecoded"],
        corrupt_line_count=state["corrupt_lines"],
        warnings=warnings,
        undecoded_topics=undecoded_topics,
        skipped_non_kinematic_count=state["skipped_non_kinematic"],
        evaluated_topics=evaluated_topics,
        total_topics=total_topics,
        non_finite_value_count=stripped_nonfinite_count,
        runtime_frames=runtime_frames_out if runtime_frames_out is not None else clean_frames,
        mcap_channels=mcap_channels,
        header_context=header_context,
        held_clearance_count=held["clearance"],
        held_speed_count=held["speed"],
    )
