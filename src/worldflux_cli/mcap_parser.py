"""ROS 2 MCAP v0 (CDR binary + JSON + zstd/lz4), LeRobot Parquet/JSONL, and JSON parser with PII stripping."""

from __future__ import annotations

from array import array
from dataclasses import dataclass, field
from functools import lru_cache
import bz2
import csv
from datetime import datetime, timezone
import errno
import io
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import stat
import struct
import tempfile
from typing import Any, Callable
import zlib

from . import _native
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
from .protobuf_schema_decoder import decode_protobuf_with_schema, parse_protobuf_schema
from .ros2_schema_cdr import decode_ros2_cdr_with_schema, parse_embedded_ros2_schema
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


def _file_identity(st: os.stat_result) -> tuple[int, ...]:
    return (st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_dev, st.st_ino)


def _read_sized_fd(
    fd: int, size: int, expected_identity: tuple[int, ...] | None = None,
) -> bytes:
    """Consume a checked descriptor, detecting growth and short reads."""
    try:
        fh = os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise
    with fh:
        # BufferedReader can allocate the requested size up front. The safety
        # ceiling may be hundreds of MiB even for a tiny input.
        data = fh.read(size + 1)
        if expected_identity is not None and _file_identity(os.fstat(fd)) != expected_identity:
            raise ValueError("Input changed while reading. Retry with an immutable file.")
    if len(data) != size:
        raise ValueError("Input file size changed while reading. Retry with an immutable file.")
    return data


def read_bounded_input_bytes(
    path: Path,
    max_bytes: int | None = None,
    *,
    nofollow: bool = False,
) -> bytes:
    """Reject oversized or non-regular files via a single opened fd before reading bytes.

    Evaluation order:
    1. Open a single file descriptor (with `O_NOFOLLOW` when requested) to avoid stat-then-open races.
    2. Check `stat.S_ISREG(st.st_mode)` and `st.st_size <= limit` on that fd via `os.fstat(fd)`.
    3. Read at most `st.st_size + 1` bytes from that same fd and verify the size is unchanged.
    """
    limit = MAX_RAW_INPUT_BYTES if max_bytes is None else max_bytes
    # Opening a FIFO for reading can block indefinitely before the fstat check.
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NONBLOCK", 0)
    if nofollow and hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        fd = os.open(os.fspath(path), flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError(f"Refusing symlink input: {path.name}") from exc
        if exc.errno == errno.ENOENT:
            raise FileNotFoundError(str(path)) from exc
        raise
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Refusing non-regular input file: {path.name}")
        if st.st_size > limit:
            raise ValueError(
                f"Input file size ({st.st_size} bytes) exceeds {limit} byte in-memory safety limit. "
                "Pre-filter large recordings with `mcap filter` (topic/time window) before running wflux."
            )
    except BaseException:
        os.close(fd)
        raise
    return _read_sized_fd(fd, st.st_size)


def read_bounded_file_nofollow(
    parent_dir: Path,
    filename: str,
    *,
    max_bytes: int,
    allowed_root: Path | None = None,
    expected_identity: tuple[int, ...] | None = None,
) -> tuple[bytes, Path]:
    """Read a regular file from `parent_dir/filename` using dir_fd + O_NOFOLLOW + fstat."""
    if not filename or "/" in filename or "\\" in filename or filename in (".", ".."):
        raise ValueError(f"Invalid metadata filename: {filename!r}")
    candidate = parent_dir / filename
    if candidate.is_symlink() or parent_dir.is_symlink():
        raise ValueError(f"Refusing symlink or non-file LeRobot metadata: {filename}")
    resolved = candidate.resolve()
    if allowed_root is not None:
        try:
            resolved.relative_to(allowed_root.resolve())
        except ValueError as exc:
            raise PermissionError(
                f"Metadata path resolves outside allowed --root directory ({allowed_root.resolve()})."
            ) from exc
    if hasattr(os, "O_NOFOLLOW") and hasattr(os, "O_DIRECTORY") and os.open in os.supports_dir_fd:
        dir_fd: int | None = None
        try:
            if allowed_root is not None:
                root_resolved = allowed_root.resolve()
                parent_resolved = parent_dir.resolve()
                rel_parent = parent_resolved.relative_to(root_resolved)
                cur_fd = os.open(os.fspath(root_resolved), os.O_RDONLY | os.O_DIRECTORY)
                dir_fd = cur_fd
                for part in rel_parent.parts:
                    next_fd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=cur_fd)
                    os.close(cur_fd)
                    cur_fd = next_fd
                    dir_fd = cur_fd
            else:
                dir_fd = os.open(os.fspath(parent_dir), os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0)
            fd = os.open(filename, flags | getattr(os, "O_BINARY", 0), dir_fd=dir_fd)
        except OSError as exc:
            if exc.errno in (errno.ELOOP, errno.ENOTDIR):
                raise ValueError(f"Refusing symlink or non-directory LeRobot metadata: {filename}") from exc
            if exc.errno == errno.ENOENT:
                raise FileNotFoundError(str(candidate)) from exc
            raise
        finally:
            if dir_fd is not None:
                os.close(dir_fd)
    else:
        before = candidate.lstat()
        if not stat.S_ISREG(before.st_mode) or getattr(before, "st_reparse_tag", 0):
            raise ValueError(f"Refusing non-regular LeRobot metadata: {filename}")
        flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NONBLOCK", 0)
        fd = os.open(candidate, flags | getattr(os, "O_NOFOLLOW", 0))
        if expected_identity is None:
            expected_identity = _file_identity(before)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Refusing non-regular LeRobot metadata: {filename}")
        if expected_identity is not None and _file_identity(st) != expected_identity:
            raise ValueError("Input changed while opening. Retry with an immutable file.")
        if st.st_size > max_bytes:
            raise ValueError(
                f"Input file size ({st.st_size} bytes) exceeds {max_bytes} byte in-memory safety limit."
            )
    except BaseException:
        os.close(fd)
        raise
    return _read_sized_fd(fd, st.st_size, expected_identity), resolved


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
        "sensor_msgs/msg/joy",
        "sensor_msgs/joy",
        "sensor_msgs/msg/batterystate",
        "sensor_msgs/batterystate",
        "sensor_msgs/msg/navsatfix",
        "sensor_msgs/navsatfix",
        "sensor_msgs/msg/temperature",
        "sensor_msgs/temperature",
        "sensor_msgs/msg/magneticfield",
        "sensor_msgs/magneticfield",
        "sensor_msgs/msg/fluidpressure",
        "sensor_msgs/fluidpressure",
        "sensor_msgs/msg/relativehumidity",
        "sensor_msgs/relativehumidity",
        "sensor_msgs/msg/illuminance",
        "sensor_msgs/illuminance",
        "sensor_msgs/msg/timereference",
        "sensor_msgs/timereference",
        "rcl_interfaces/msg/parameterevent",
        "rcl_interfaces/parameterevent",
        "rosbag2_interfaces/msg/writesplitevent",
        "rosbag2_interfaces/writesplitevent",
        "std_msgs/msg/string",
        "std_msgs/string",
        "std_msgs/msg/empty",
        "std_msgs/empty",
        "std_msgs/msg/header",
        "std_msgs/header",
        "std_msgs/msg/float32",
        "std_msgs/float32",
        "std_msgs/msg/float64",
        "std_msgs/float64",
        "std_msgs/msg/float32multiarray",
        "std_msgs/float32multiarray",
        "std_msgs/msg/float64multiarray",
        "std_msgs/float64multiarray",
        "std_msgs/msg/int8",
        "std_msgs/int8",
        "std_msgs/msg/int16",
        "std_msgs/int16",
        "std_msgs/msg/int32",
        "std_msgs/int32",
        "std_msgs/msg/int64",
        "std_msgs/int64",
        "std_msgs/msg/uint8",
        "std_msgs/uint8",
        "std_msgs/msg/uint16",
        "std_msgs/uint16",
        "std_msgs/msg/uint32",
        "std_msgs/uint32",
        "std_msgs/msg/uint64",
        "std_msgs/uint64",
        "lifecycle_msgs/msg/transitionevent",
        "lifecycle_msgs/transitionevent",
        "visualization_msgs/msg/marker",
        "visualization_msgs/marker",
        "visualization_msgs/msg/markerarray",
        "visualization_msgs/markerarray",
        "nav_msgs/msg/occupancygrid",
        "nav_msgs/occupancygrid",
        "nav_msgs/msg/mapmetadata",
        "nav_msgs/mapmetadata",
        "foxglove.log",
        "foxglove.cameracalibration",
        "foxglove.compressedimage",
        "foxglove.compressedvideo",
        "foxglove.rawimage",
        "foxglove.frametransform",
        "foxglove.frametransforms",
        "foxglove.keyvaluepair",
        "foxglove.sceneupdate",
        "foxglove.locationfix",
        "foxglove.pointcloud",
        "foxglove.grid",
    }
)

# Nav2 / auxiliary pose-path schemas whose payload structure MUST be validated
# before explicit --ignore-non-kinematic exclusion (corrupt payloads fail closed).
VALIDATED_AUX_ROS2_SCHEMAS: frozenset[str] = frozenset(
    {
        "geometry_msgs/msg/posewithcovariancestamped",
        "geometry_msgs/posewithcovariancestamped",
        "geometry_msgs/msg/posestamped",
        "geometry_msgs/posestamped",
        "nav_msgs/msg/path",
        "nav_msgs/path",
    }
)


def _validate_aux_ros2_cdr(schema_name: str, msg_bytes: bytes) -> bool:
    """Validate CDR encapsulation, ROS 2 Header(s), NUL strings, finite floats, and trailing bytes."""
    if len(msg_bytes) < 4 or msg_bytes[:2] not in (b"\x00\x01", b"\x00\x00"):
        return False
    little_endian = msg_bytes[:2] == b"\x00\x01"
    endian = "<" if little_endian else ">"
    body = msg_bytes[4:]
    norm = schema_name.strip().lower()

    def _valid_trailing(end_off: int) -> bool:
        rem = len(body) - end_off
        return 0 <= rem <= 3 and all(b == 0 for b in body[end_off:])

    def _check_finite_f64(start_off: int, count: int) -> int | None:
        end_off = start_off + 8 * count
        if end_off > len(body):
            return None
        vals = struct.unpack_from(f"{endian}{count}d", body, start_off)
        if not all(math.isfinite(v) for v in vals):
            return None
        return end_off

    try:
        _ts, _frame, off = _cdr_read_header(body, 0, little_endian=little_endian, require_nul=True)
        if norm in ("geometry_msgs/msg/posestamped", "geometry_msgs/posestamped"):
            off = _cdr_align(off, 8)
            end_off = _check_finite_f64(off, 7)
            return end_off is not None and _valid_trailing(end_off)
        if norm in ("geometry_msgs/msg/posewithcovariancestamped", "geometry_msgs/posewithcovariancestamped"):
            off = _cdr_align(off, 8)
            # Pose (7 float64 = 56B) + covariance[36] (288B) = 43 float64 (344B)
            end_off = _check_finite_f64(off, 43)
            return end_off is not None and _valid_trailing(end_off)
        if norm in ("nav_msgs/msg/path", "nav_msgs/path"):
            off = _cdr_align(off, 4)
            if len(body) < off + 4:
                return False
            (n_poses,) = struct.unpack_from(f"{endian}I", body, off)
            off += 4
            # Fast-fail before looping; each PoseStamped has at least 12-byte header + 56-byte pose = 68 bytes
            if n_poses > (len(body) - off) // 68:
                return False
            for _ in range(n_poses):
                _pts, _pframe, off = _cdr_read_header(body, off, little_endian=little_endian, require_nul=True)
                off = _cdr_align(off, 8)
                end_off = _check_finite_f64(off, 7)
                if end_off is None:
                    return False
                off = end_off
            return _valid_trailing(off)
    except Exception:
        return False
    return False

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


class DecodeLimitError(ValueError):
    """Decoder budget exhausted before an integrity decision could be made."""


class UnsupportedCompressionError(ValueError):
    """Raised when an MCAP chunk uses an unsupported or missing compression codec."""


class MissingCodecDependencyError(UnsupportedCompressionError):
    """Raised when a supported codec (zstd/lz4) requires an optional Python package that is not installed."""


class UnsupportedMessageEncodingError(ValueError):
    """Raised when binary container payloads cannot be decoded safely."""

    def __init__(self, message: str, *, file_format: str = "MCAP") -> None:
        super().__init__(message)
        self.file_format = file_format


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
    structurally_decoded_messages: int = 0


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
    channel_clock_regression_count: int = 0
    action_frames: list[dict[str, Any]] | None = None
    schema_decoded_custom_count: int = 0
    schema_decoded_topics: list[str] = field(default_factory=list)
    unhandled_message_count: int = 0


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


@lru_cache(maxsize=4096)
def _decode_cdr_utf8_cached(raw: bytes) -> str:
    return raw.decode("utf-8", errors="replace")


def _cdr_read_str(
    buf: bytes, off: int, little_endian: bool = True, *,
    require_nul: bool = False, max_length: int | None = None,
) -> tuple[str, int]:
    endian = "<" if little_endian else ">"
    off = _cdr_align(off, 4)
    if off + 4 > len(buf):
        raise ValueError("Truncated CDR string length")
    (length,) = struct.unpack_from(f"{endian}I", buf, off)
    off += 4
    if max_length is not None and length > max_length:
        raise _JointStateLimitError("JointState name exceeds limit")
    if length == 0 or off + length > len(buf):
        raise ValueError("Truncated CDR string payload")
    raw = buf[off : off + length]
    if require_nul and not raw.endswith(b"\x00"):
        raise ValueError("CDR string missing NUL terminator")
    if raw.endswith(b"\x00"):
        raw = raw[:-1]
    decoded = _decode_cdr_utf8_cached(raw) if len(raw) <= 128 else raw.decode("utf-8", errors="replace")
    return decoded, off + length


def _cdr_read_header(buf: bytes, off: int, little_endian: bool = True, *, require_nul: bool = False) -> tuple[float, str, int]:
    """Decode ROS 2 std_msgs/msg/Header (sec int32, nanosec uint32, frame_id string)."""
    endian = "<" if little_endian else ">"
    off = _cdr_align(off, 4)
    if off + 8 > len(buf):
        raise ValueError("Truncated ROS 2 Header stamp")
    sec, nanosec = struct.unpack_from(f"{endian}iI", buf, off)
    if nanosec >= 1_000_000_000:
        raise ValueError("Invalid ROS 2 Header nanosec (>= 1e9)")
    off += 8
    # R2-M07 / R2-H08: strict single-NUL bounded UTF-8 Header decoding when require_nul=True.
    if require_nul:
        frame_id, off = _cdr_read_strict_str(buf, off, little_endian=little_endian)
    else:
        frame_id, off = _cdr_read_str(buf, off, little_endian=little_endian, require_nul=False)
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


_MAX_CDR_JOINTS = 2_048
_MAX_CDR_INTERFACES_PER_JOINT = 64
_MAX_CDR_TRAJ_POINTS = 1_024
_MAX_CDR_STR_LEN = 1_024


def _cdr_read_strict_str(buf: bytes, off: int, little_endian: bool = True) -> tuple[str, int]:
    """Read a single-NUL-terminated bounded UTF-8 CDR string (rejects missing/embedded NUL & invalid UTF-8)."""
    endian = "<" if little_endian else ">"
    off = _cdr_align(off, 4)
    if off + 4 > len(buf):
        raise ValueError("Truncated CDR string length")
    (length,) = struct.unpack_from(f"{endian}I", buf, off)
    off += 4
    if length == 0 or length > _MAX_CDR_STR_LEN or off + length > len(buf):
        raise ValueError("Invalid or truncated CDR string payload")
    raw = buf[off : off + length]
    if not raw.endswith(b"\x00"):
        raise ValueError("CDR string missing NUL terminator")
    inner = raw[:-1]
    if b"\x00" in inner:
        raise ValueError("CDR string contains embedded NUL byte")
    return inner.decode("utf-8"), off + length


def _cdr_check_trailing(buf: bytes, off: int) -> None:
    rem = len(buf) - off
    if rem < 0 or rem > 3 or any(b != 0 for b in buf[off:]):
        raise ValueError("Unexpected trailing bytes after CDR message payload")


def _parse_dynamic_joint_state_cdr(
    body: bytes, little_endian: bool, *, runtime: bool = False, topic: str = "", log_time_ns: int = 0, seq: int | None = None
) -> dict[str, Any]:
    endian = "<" if little_endian else ">"
    ts, _, off = _cdr_read_header(body, 0, little_endian=little_endian, require_nul=True)
    off = _cdr_align(off, 4)
    if off + 4 > len(body):
        raise ValueError("Truncated DynamicJointState joint_names length")
    (n_joints,) = struct.unpack_from(f"{endian}I", body, off)
    off += 4
    if n_joints > _MAX_CDR_JOINTS or n_joints > (len(body) - off) // 4:
        raise ValueError("Invalid DynamicJointState joint_names length in CDR payload.")
    jnames: list[str] = []
    seen_jnames: set[str] = set()
    for _ in range(n_joints):
        jn, off = _cdr_read_strict_str(body, off, little_endian=little_endian)
        if not jn or jn in seen_jnames:
            raise ValueError("DynamicJointState contains empty or duplicate joint name.")
        seen_jnames.add(jn)
        jnames.append(jn)
    off = _cdr_align(off, 4)
    if off + 4 > len(body):
        raise ValueError("Truncated DynamicJointState interface_values length")
    (n_ifaces,) = struct.unpack_from(f"{endian}I", body, off)
    off += 4
    if n_ifaces != n_joints or n_ifaces > (len(body) - off) // 8:
        raise ValueError("DynamicJointState interface_values length must match joint_names length.")
    pos_by_idx: list[float | None] = [None] * n_joints
    vel_by_idx: list[float | None] = [None] * n_joints
    eff_by_idx: list[float | None] = [None] * n_joints
    for j_idx in range(n_joints):
        off = _cdr_align(off, 4)
        if off + 4 > len(body):
            raise ValueError("Truncated DynamicJointState interface_names length in CDR payload.")
        (n_inames,) = struct.unpack_from(f"{endian}I", body, off)
        off += 4
        if n_inames > _MAX_CDR_INTERFACES_PER_JOINT or n_inames > (len(body) - off) // 4:
            raise ValueError("Invalid DynamicJointState interface_names length in CDR payload.")
        inames: list[str] = []
        seen_inames: set[str] = set()
        for _ in range(n_inames):
            iname, off = _cdr_read_strict_str(body, off, little_endian=little_endian)
            key = iname.strip().lower()
            if not key or key in seen_inames:
                raise ValueError("DynamicJointState contains empty or duplicate interface name.")
            seen_inames.add(key)
            inames.append(key)
        off = _cdr_align(off, 4)
        if off + 4 > len(body):
            raise ValueError("Truncated DynamicJointState values length")
        (n_vals,) = struct.unpack_from(f"{endian}I", body, off)
        off += 4
        if n_vals != n_inames:
            raise ValueError("DynamicJointState interface_names and values length mismatch.")
        values, off = _cdr_read_f64_seq(body, off, n_vals, little_endian=little_endian) if n_vals > 0 else ((), off)
        if not all(math.isfinite(v) for v in values):
            raise ValueError("DynamicJointState contains non-finite float64 value.")
        for key, val in zip(inames, values):
            if key == "position":
                pos_by_idx[j_idx] = val
            elif key == "velocity":
                vel_by_idx[j_idx] = val
            elif key == "effort":
                eff_by_idx[j_idx] = val
    _cdr_check_trailing(body, off)

    has_all_pos = n_joints > 0 and all(v is not None for v in pos_by_idx)
    has_all_vel = n_joints > 0 and all(v is not None for v in vel_by_idx)
    has_all_eff = n_joints > 0 and all(v is not None for v in eff_by_idx)
    ts_fallback = log_time_ns / 1e9 if log_time_ns > 0 else 0.0
    if runtime:
        base: dict[str, Any] = {"topic": topic}
        if log_time_ns >= 0:
            base["log_time"] = round(log_time_ns / 1e9, 6)
            base["timestamp"] = round(log_time_ns / 1e9, 6)
            base["timestamp_ns"] = int(log_time_ns)
        if seq is not None:
            base["seq"] = seq
        if ts >= 0:
            base["header_stamp"] = round(ts, 6)
            if "timestamp" not in base:
                base["timestamp"] = round(ts, 6)
        if jnames:
            base["joint_names"] = jnames
        per_joint_rt: dict[str, dict[str, float]] = {}
        for j_idx, jn in enumerate(jnames):
            ej: dict[str, float] = {}
            if pos_by_idx[j_idx] is not None:
                ej["position"] = float(pos_by_idx[j_idx])  # type: ignore[arg-type]
            if vel_by_idx[j_idx] is not None:
                ej["velocity"] = float(vel_by_idx[j_idx])  # type: ignore[arg-type]
            if eff_by_idx[j_idx] is not None:
                ej["effort"] = float(eff_by_idx[j_idx])  # type: ignore[arg-type]
            if ej:
                per_joint_rt[jn] = ej
        if per_joint_rt:
            base["interface_values"] = per_joint_rt
        if has_all_pos:
            base["joint_positions"] = [float(v) for v in pos_by_idx if v is not None]
            base["observation.state"] = list(base["joint_positions"])
        if has_all_vel:
            base["joint_velocities"] = [float(v) for v in vel_by_idx if v is not None]
        if has_all_eff:
            base["joint_efforts"] = [float(v) for v in eff_by_idx if v is not None]
        return base

    out_djs: dict[str, Any] = {
        "timestamp": round(ts if ts > 0 else ts_fallback, 6),
        "header_stamp": round(ts, 6),
    }
    if jnames:
        out_djs["joint_names"] = jnames
    # R3-H03: preserve sparse interface values per joint name and keep action strictly velocity (never flip units).
    per_joint_ifaces: dict[str, dict[str, float]] = {}
    for j_idx, jn in enumerate(jnames):
        entry_j: dict[str, float] = {}
        if pos_by_idx[j_idx] is not None:
            entry_j["position"] = float(pos_by_idx[j_idx])  # type: ignore[arg-type]
        if vel_by_idx[j_idx] is not None:
            entry_j["velocity"] = float(vel_by_idx[j_idx])  # type: ignore[arg-type]
        if eff_by_idx[j_idx] is not None:
            entry_j["effort"] = float(eff_by_idx[j_idx])  # type: ignore[arg-type]
        if entry_j:
            per_joint_ifaces[jn] = entry_j
    if per_joint_ifaces:
        out_djs["interface_values"] = per_joint_ifaces
    if has_all_pos:
        out_djs["observation.state"] = [float(v) for v in pos_by_idx if v is not None]
    if has_all_vel:
        out_djs["action"] = [float(v) for v in vel_by_idx if v is not None]
        out_djs["action_semantic"] = "velocity"
    return out_djs


def _parse_joint_trajectory_cdr(
    body: bytes, little_endian: bool, *, runtime: bool = False, topic: str = "", log_time_ns: int = 0, seq: int | None = None
) -> dict[str, Any]:
    """Decode ROS 2 trajectory_msgs/msg/JointTrajectory (LE/BE, strict bounds & finiteness)."""
    endian = "<" if little_endian else ">"
    ts, _, off = _cdr_read_header(body, 0, little_endian=little_endian, require_nul=True)
    off = _cdr_align(off, 4)
    if off + 4 > len(body):
        raise ValueError("Truncated JointTrajectory joint_names length")
    (n_joints,) = struct.unpack_from(f"{endian}I", body, off)
    off += 4
    if n_joints > _MAX_CDR_JOINTS or n_joints > (len(body) - off) // 4:
        raise ValueError("Invalid JointTrajectory joint_names length")
    jnames: list[str] = []
    seen_jnames: set[str] = set()
    for _ in range(n_joints):
        jn, off = _cdr_read_strict_str(body, off, little_endian=little_endian)
        if not jn or jn in seen_jnames:
            raise ValueError("JointTrajectory contains empty or duplicate joint name")
        seen_jnames.add(jn)
        jnames.append(jn)
    off = _cdr_align(off, 4)
    if off + 4 > len(body):
        raise ValueError("Truncated JointTrajectory points length")
    (n_pts,) = struct.unpack_from(f"{endian}I", body, off)
    off += 4
    if n_pts > _MAX_CDR_TRAJ_POINTS or n_pts > (len(body) - off) // 24:
        raise ValueError("Invalid JointTrajectory points length")

    first_pos: list[float] = []
    first_vel: list[float] = []
    first_eff: list[float] = []
    all_points: list[dict[str, Any]] = []
    prev_dur_ns: int | None = None
    last_dur_ns = 0
    for p_idx in range(n_pts):
        pt_arrays: list[list[float]] = []
        for _ in range(4):  # positions, velocities, accelerations, effort
            off = _cdr_align(off, 4)
            if off + 4 > len(body):
                raise ValueError("Truncated JointTrajectoryPoint array length")
            (arr_len,) = struct.unpack_from(f"{endian}I", body, off)
            off += 4
            if arr_len != 0 and arr_len != n_joints:
                raise ValueError("JointTrajectoryPoint array length does not match joint_names")
            if arr_len > _MAX_CDR_JOINTS:
                raise ValueError("JointTrajectoryPoint array length exceeds limit")
            vals, off = _cdr_read_f64_seq(body, off, arr_len, little_endian=little_endian) if arr_len > 0 else ((), off)
            if not all(math.isfinite(v) for v in vals):
                raise ValueError("JointTrajectoryPoint contains non-finite float64 value")
            pt_arrays.append(list(vals))
        off = _cdr_align(off, 4)
        if off + 8 > len(body):
            raise ValueError("Truncated JointTrajectoryPoint time_from_start")
        dsec, dnsec = struct.unpack_from(f"{endian}iI", body, off)
        # R2-H09: validate non-negative, nanosec < 1e9, and monotonic time_from_start across ALL points!
        if dsec < 0 or dnsec >= 1_000_000_000:
            raise ValueError("Invalid JointTrajectoryPoint time_from_start")
        dur_ns = dsec * 1_000_000_000 + dnsec
        if prev_dur_ns is not None and dur_ns < prev_dur_ns:
            raise ValueError("JointTrajectoryPoint time_from_start is not monotonic")
        prev_dur_ns = dur_ns
        last_dur_ns = dur_ns
        off += 8
        # R3-H05: preserve ALL decoded trajectory points instead of dropping points 1..N-1!
        all_points.append(
            {
                "positions": pt_arrays[0],
                "velocities": pt_arrays[1],
                "accelerations": pt_arrays[2],
                "effort": pt_arrays[3],
                "time_from_start_ns": dur_ns,
            }
        )
        if p_idx == 0:
            first_pos, first_vel, _first_acc, first_eff = pt_arrays
    _cdr_check_trailing(body, off)

    ts_fallback = log_time_ns / 1e9 if log_time_ns > 0 else 0.0
    if runtime:
        base: dict[str, Any] = {
            "topic": topic,
            "signal_role": "command",
            "point_count": n_pts,
            "points": all_points,
        }
        if log_time_ns >= 0:
            base["log_time"] = round(log_time_ns / 1e9, 6)
            base["timestamp"] = round(log_time_ns / 1e9, 6)
            base["timestamp_ns"] = int(log_time_ns)
        if seq is not None:
            base["seq"] = seq
        if ts >= 0:
            base["header_stamp"] = round(ts, 6)
            if "timestamp" not in base:
                base["timestamp"] = round(ts, 6)
        if jnames:
            base["joint_names"] = jnames
        if n_pts > 0:
            base["trajectory_duration_s"] = round(last_dur_ns / 1e9, 6)
        if first_pos:
            base["command_positions"] = first_pos
        if first_vel:
            base["command_velocities"] = first_vel
        if first_eff:
            base["command_efforts"] = first_eff
        return base

    out_jt: dict[str, Any] = {
        "timestamp": round(ts if ts > 0 else ts_fallback, 6),
        "header_stamp": round(ts, 6),
        "point_count": n_pts,
        "points": all_points,
    }
    if jnames:
        out_jt["joint_names"] = jnames
    if first_pos:
        out_jt["observation.state"] = first_pos
    if first_vel:
        out_jt["action"] = first_vel
    elif first_pos:
        out_jt["action"] = first_pos
    return out_jt


class _JointStateLimitError(ValueError):
    """An embedded schema must not bypass the built-in JointState limits."""


def _cdr_read_f64_dyn_array(buf: bytes, off: int, little_endian: bool = True) -> tuple[list[float], int]:
    endian = "<" if little_endian else ">"
    off = _cdr_align(off, 4)
    if off + 4 > len(buf):
        raise ValueError("Truncated CDR array length")
    (n,) = struct.unpack_from(f"{endian}I", buf, off)
    off += 4
    if n > _MAX_CDR_JOINTS:
        raise _JointStateLimitError("JointState array exceeds limit")
    if n == 0:
        return [], off
    off = _cdr_align(off, 8)
    need = 8 * n
    if off + need > len(buf):
        raise ValueError("Truncated CDR float64 array")
    vals = list(struct.unpack_from(f"{endian}{n}d", buf, off))
    return vals, off + need


def _cdr_joint_state(
    body: bytes, little_endian: bool,
) -> tuple[float, list[str], list[float], list[float], list[float]]:
    stamp, _, off = _cdr_read_header(body, 0, little_endian)
    off = _cdr_align(off, 4)
    if off + 4 > len(body):
        raise ValueError("Truncated JointState name array length")
    (n_names,) = struct.unpack_from("<I" if little_endian else ">I", body, off)
    off += 4
    if n_names > _MAX_CDR_JOINTS:
        raise _JointStateLimitError("Invalid JointState name array length in CDR payload.")
    if n_names > (len(body) - off) // 4:
        raise ValueError("Truncated JointState names")
    names = []
    for _ in range(n_names):
        name, off = _cdr_read_str(body, off, little_endian, max_length=_MAX_CDR_STR_LEN)
        names.append(name)
    positions, off = _cdr_read_f64_dyn_array(body, off, little_endian)
    velocities, off = _cdr_read_f64_dyn_array(body, off, little_endian)
    efforts = []
    if off < len(body):
        efforts, _ = _cdr_read_f64_dyn_array(body, off, little_endian)
    return stamp, names, positions, velocities, efforts


def _decode_ros2_cdr(
    schema_name: str,
    msg_bytes: bytes,
    log_time_ns: int,
    topic: str = "",
    *,
    dropped_nf_out: list[int] | None = None,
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
    has_log_ts = log_time_ns >= 0
    ts_fallback = round(log_time_ns / 1e9, 6) if has_log_ts else 0.0
    norm_schema = schema_name.strip().lower()

    if norm_schema in ("std_msgs/msg/bool", "std_msgs/bool"):
        low_topic = topic.lower()
        if len(body) < 1 or not any(kw in low_topic for kw in _INTERLOCK_TOPIC_KEYWORDS):
            return None
        flag = body[0] != 0
        out_bool: dict[str, Any] = {
            "interlock": {"safety_override_active": flag, "unsigned_override": False},
        }
        if has_log_ts:
            out_bool["timestamp"] = ts_fallback
        return out_bool

    if len(body) < 4:
        return None

    if norm_schema in ("geometry_msgs/msg/twist", "geometry_msgs/twist"):
        if len(body) < 48:
            return None
        vx, vy, vz, ax, ay, az = struct.unpack_from(f"{endian}6d", body, 0)
        if dropped_nf_out is not None:
            dnf = (0 if math.isfinite(vz) else 1) + (0 if math.isfinite(ax) else 1) + (0 if math.isfinite(ay) else 1)
            if dnf:
                dropped_nf_out[0] += dnf
        speed = math.hypot(vx, vy)
        out: dict[str, Any] = {
            "navigation": {"ego_speed_mps": round(speed, 5), "angular_z_rps": round(az, 5)},
        }
        if has_log_ts:
            out["timestamp"] = ts_fallback
        return out

    if norm_schema in ("geometry_msgs/msg/twiststamped", "geometry_msgs/twiststamped"):
        ts, _, off = _cdr_read_header(body, 0, little_endian=little_endian)
        (vx, vy, vz, ax, ay, az), _ = _cdr_read_f64_seq(body, off, 6, little_endian=little_endian)
        if dropped_nf_out is not None:
            dnf = (0 if math.isfinite(vz) else 1) + (0 if math.isfinite(ax) else 1) + (0 if math.isfinite(ay) else 1)
            if dnf:
                dropped_nf_out[0] += dnf
        return {
            "timestamp": round(ts if ts > 0 else ts_fallback, 6),
            "header_stamp": round(ts, 6),
            "navigation": {"ego_speed_mps": round(math.hypot(vx, vy), 5), "angular_z_rps": round(az, 5)},
        }

    if norm_schema in ("nav_msgs/msg/odometry", "nav_msgs/odometry"):
        ts, _, off = _cdr_read_header(body, 0, little_endian=little_endian)
        _, off = _cdr_read_str(body, off, little_endian=little_endian)  # child_frame_id
        pose, off = _cdr_read_f64_seq(body, off, 7, little_endian=little_endian)  # x,y,z + qx,qy,qz,qw
        pose_cov, off = _cdr_read_f64_seq(body, off, 36, little_endian=little_endian)  # pose covariance
        twist, off = _cdr_read_f64_seq(body, off, 6, little_endian=little_endian)  # linear xyz + angular xyz
        twist_cov_nf = 0
        if off < len(body):
            twist_cov, _ = _cdr_read_f64_seq(body, off, 36, little_endian=little_endian)
            twist_cov_nf = sum(1 for v in twist_cov if not math.isfinite(v))
        if dropped_nf_out is not None:
            dnf = (
                sum(1 for v in pose[2:7] if not math.isfinite(v))
                + sum(1 for v in pose_cov if not math.isfinite(v))
                + sum(1 for v in twist[2:5] if not math.isfinite(v))
                + twist_cov_nf
            )
            if dnf:
                dropped_nf_out[0] += dnf
        speed = math.hypot(twist[0], twist[1])
        return {
            "timestamp": round(ts if ts > 0 else ts_fallback, 6),
            "header_stamp": round(ts, 6),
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
                    "header_stamp": round(ts, 6),
                    "sensor_state": {"min_clearance_m": math.nan, "lidar_healthy": False},
                    "navigation": {"nearest_human_dist_m": math.nan},
                }
            else:
                return None
        min_r = round(min(valid), 5)
        return {
            "timestamp": round(ts if ts > 0 else ts_fallback, 6),
            "header_stamp": round(ts, 6),
            "sensor_state": {"min_clearance_m": min_r, "lidar_healthy": True},
            "navigation": {"nearest_human_dist_m": min_r},
        }

    if norm_schema in ("sensor_msgs/msg/jointstate", "sensor_msgs/jointstate"):
        ts, jnames, positions, velocities, efforts = _cdr_joint_state(body, little_endian)
        if dropped_nf_out is not None:
            dropped_nf_out[0] += sum(1 for v in efforts if not math.isfinite(v))
        out_js: dict[str, Any] = {
            "timestamp": round(ts if ts > 0 else ts_fallback, 6),
            "header_stamp": round(ts, 6),
        }
        if jnames:
            out_js["joint_names"] = jnames
        if positions:
            out_js["observation.state"] = positions
        if velocities:
            out_js["action"] = velocities
        elif positions:
            out_js["action"] = positions
        return out_js

    if norm_schema in ("control_msgs/msg/dynamicjointstate", "control_msgs/dynamicjointstate"):
        return _parse_dynamic_joint_state_cdr(body, little_endian, runtime=False, log_time_ns=log_time_ns)

    if norm_schema in ("trajectory_msgs/msg/jointtrajectory", "trajectory_msgs/jointtrajectory"):
        return _parse_joint_trajectory_cdr(body, little_endian, runtime=False, log_time_ns=log_time_ns)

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
            "header_stamp": round(ts, 6),
            "dynamics": {"accel_mps2": acc_val},
            "navigation": {"angular_z_rps": ang_val},
        }

    if norm_schema in ("sensor_msgs/msg/range", "sensor_msgs/range"):
        ts, _, off = _cdr_read_header(body, 0, little_endian=little_endian)
        # uint8 radiation_type followed by 4-byte aligned float32 fov, min_range, max_range, range
        if off + 1 > len(body):
            return None
        off = _cdr_align(off + 1, 4)
        if off + 16 > len(body):
            return None
        fov, rmin, rmax, rng = struct.unpack_from(f"{endian}4f", body, off)
        # Fail closed on ANY non-finite metadata (fov/min_range/max_range) or NaN/invalid range bounds.
        if (
            not math.isfinite(fov)
            or not math.isfinite(rmin)
            or not math.isfinite(rmax)
            or rmax < rmin
            or math.isnan(rng)
        ):
            return {
                "timestamp": round(ts if ts > 0 else ts_fallback, 6),
                "header_stamp": round(ts, 6),
                "sensor_state": {"min_clearance_m": math.nan, "lidar_healthy": False},
                "navigation": {"nearest_human_dist_m": math.nan},
            }
        eff_rmin = max(0.0, rmin)
        eff_rmax = max(rmax, eff_rmin + 0.01)
        if math.isinf(rng):
            val = eff_rmin if rng < 0 else eff_rmax
        elif rng < eff_rmin:
            val = eff_rmin
        elif rng > eff_rmax:
            val = eff_rmax
        else:
            val = rng
        rounded = round(val, 5)
        return {
            "timestamp": round(ts if ts > 0 else ts_fallback, 6),
            "header_stamp": round(ts, 6),
            "sensor_state": {"min_clearance_m": rounded, "lidar_healthy": True},
            "navigation": {"nearest_human_dist_m": rounded},
        }

    if norm_schema in ("geometry_msgs/msg/accel", "geometry_msgs/accel"):
        lin_acc, _ = _cdr_read_f64_seq(body, 0, 6, little_endian=little_endian)
        acc_val = (
            round(math.hypot(lin_acc[0], lin_acc[1]), 5)
            if all(math.isfinite(x) for x in lin_acc)
            else math.nan
        )
        return {
            "timestamp": round(ts_fallback, 6),
            "dynamics": {"accel_mps2": acc_val},
        }

    if norm_schema in ("geometry_msgs/msg/accelstamped", "geometry_msgs/accelstamped"):
        ts, _, off = _cdr_read_header(body, 0, little_endian=little_endian)
        lin_acc, _ = _cdr_read_f64_seq(body, off, 6, little_endian=little_endian)
        acc_val = (
            round(math.hypot(lin_acc[0], lin_acc[1]), 5)
            if all(math.isfinite(x) for x in lin_acc)
            else math.nan
        )
        return {
            "timestamp": round(ts if ts > 0 else ts_fallback, 6),
            "header_stamp": round(ts, 6),
            "dynamics": {"accel_mps2": acc_val},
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
    log_time_s = round(log_time_ns / 1e9, 6) if log_time_ns >= 0 else None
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
        if hdr_ts >= 0:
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
        if hdr_ts >= 0:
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
        if hdr_ts >= 0:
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
        hdr_ts, jnames, positions, velocities, efforts = _cdr_joint_state(body, little_endian)
        if hdr_ts >= 0:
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

    if norm_schema in ("control_msgs/msg/dynamicjointstate", "control_msgs/dynamicjointstate"):
        try:
            return _parse_dynamic_joint_state_cdr(
                body, little_endian, runtime=True, topic=topic, log_time_ns=log_time_ns, seq=seq
            )
        except ValueError:
            return None

    if norm_schema in ("trajectory_msgs/msg/jointtrajectory", "trajectory_msgs/jointtrajectory"):
        try:
            return _parse_joint_trajectory_cdr(
                body, little_endian, runtime=True, topic=topic, log_time_ns=log_time_ns, seq=seq
            )
        except ValueError:
            return None

    if norm_schema in ("sensor_msgs/msg/imu", "sensor_msgs/imu"):
        hdr_ts, _, off = _cdr_read_header(body, 0, little_endian=little_endian)
        ori, off = _cdr_read_f64_seq(body, off, 4, little_endian=little_endian)
        ori_cov, off = _cdr_read_f64_seq(body, off, 9, little_endian=little_endian)
        ang_vel, off = _cdr_read_f64_seq(body, off, 3, little_endian=little_endian)
        _, off = _cdr_read_f64_seq(body, off, 9, little_endian=little_endian)
        lin_acc, _ = _cdr_read_f64_seq(body, off, 3, little_endian=little_endian)
        if hdr_ts >= 0:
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
    log_time_s = round(log_time_ns / 1e9, 6) if log_time_ns >= 0 else None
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
        if hdr_ts >= 0:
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
        if hdr_ts >= 0:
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
        if hdr_ts >= 0:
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
        if hdr_ts >= 0:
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
            # R2-H10 / R3-H06: never coalesce command topics OR conflicting observation values!
            is_command = dest.get("signal_role") == "command" or fr.get("signal_role") == "command"
            same_role = dest.get("signal_role") == fr.get("signal_role")
            jn_a, jn_b = dest.get("joint_names"), fr.get("joint_names")
            joints_compatible = (jn_a is None or jn_b is None or jn_a == jn_b)
            _meta_keys = {"topic", "log_time", "timestamp", "timestamp_ns", "header_stamp", "seq"}
            no_conflict = all(k in _meta_keys or k not in dest or dest[k] == v for k, v in fr.items())
            if not is_command and same_role and joints_compatible and no_conflict:
                for k, v in fr.items():
                    if k == "topic":
                        continue
                    if k not in dest:
                        dest[k] = v
                seen_topics.add(topic)
                continue
        if len(merged) >= MAX_FRAMES:
            if warnings is not None:
                warnings.append(f"Runtime frames truncated after {MAX_FRAMES} frames.")
            break
        copied = dict(fr)
        merged.append(copied)
        seen_topics = {topic} if topic else set()
        cur_t = t
    return merged


def _check_zstd_frame_ends(data: bytes, codec: Any) -> None:
    """Confirm framing after a bounded python-zstandard stream read.

    stream_reader can return EOF on a partial final block or checksum, even
    after emitting the full expected output. Walk only block headers, leaving
    content and checksum validation to the codec (RFC 8878, sections 3.1.1-2).
    """
    view = memoryview(data)
    pos = 0
    while pos < len(view):
        if pos + 4 > len(view):
            raise ValueError("MCAP zstd chunk contains trailing incomplete frame bytes.")
        magic = struct.unpack_from("<I", view, pos)[0]
        if 0x184D2A50 <= magic <= 0x184D2A5F:
            if pos + 8 > len(view):
                raise ValueError("Truncated MCAP zstd skippable frame header.")
            pos += 8 + struct.unpack_from("<I", view, pos + 4)[0]
        else:
            params = codec.get_frame_parameters(view[pos:])
            pos += codec.frame_header_size(view[pos:])
            while True:
                if pos + 3 > len(view):
                    raise ValueError("Truncated MCAP zstd block header.")
                block = int.from_bytes(view[pos : pos + 3], "little")
                kind = (block >> 1) & 3
                if kind == 3:
                    raise ValueError("Invalid MCAP zstd block type.")
                # An RLE block stores one byte regardless of its decoded length.
                pos += 3 + (1 if kind == 1 else block >> 3)
                if block & 1:
                    break
            if params.has_checksum:
                pos += 4
        if pos > len(view):
            raise ValueError("MCAP zstd chunk did not reach frame EOF.")


def _decompress_chunk(compression: str, chunk_bytes: bytes, max_bytes: int = MAX_CHUNK_BYTES) -> bytes:
    comp = compression.strip().lower()
    limit = min(MAX_CHUNK_BYTES, max(0, max_bytes))
    if not comp or comp == "none":
        if len(chunk_bytes) > limit:
            raise DecodeLimitError(f"Uncompressed MCAP chunk exceeds {limit} bytes quota.")
        return chunk_bytes

    if comp == "zlib":
        dec = zlib.decompressobj()
        try:
            inflated = dec.decompress(chunk_bytes, limit + 1)
        except zlib.error as exc:
            raise ValueError(f"MCAP zlib chunk decompression failed: {exc}") from exc
        if len(inflated) > limit:
            raise DecodeLimitError("MCAP zlib chunk exceeds maximum uncompressed size quota (Zip-bomb guard).")
        if not dec.eof:
            raise ValueError("MCAP zlib chunk stream did not reach EOF inside quota.")
        if dec.unused_data:
            raise ValueError("MCAP zlib chunk contains trailing unconsumed bytes.")
        return inflated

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
                compressed = memoryview(chunk_bytes)
                pos = 0
                try:
                    while pos < len(compressed):
                        frame_start = pos
                        if zstd_opts is not None:
                            try:
                                dobj = decomp_cls(options=zstd_opts)
                            except TypeError:
                                dobj = decomp_cls()
                        else:
                            dobj = decomp_cls()
                        while pos < len(compressed) and not dobj.eof:
                            # unused_data copies read-ahead bytes at each frame end.
                            # Start small when a chunk contains concatenated frames.
                            step_size = 1024 if frame_start and pos == frame_start else 65536
                            step = compressed[pos : pos + step_size]
                            pos += len(step)
                            out = dobj.decompress(step, max_length=limit + 1 - total_out)
                            total_out += len(out)
                            if total_out > limit:
                                raise DecodeLimitError("MCAP zstd chunk exceeds maximum uncompressed size quota (Zip-bomb guard).")
                            if out:
                                decompressed_parts.append(out)
                        if not dobj.eof:
                            raise ValueError("MCAP zstd chunk did not reach frame EOF.")
                        # Rewind only the bytes read ahead. Copying the entire suffix
                        # for every frame is quadratic for concatenated recordings.
                        pos -= len(dobj.unused_data)
                        if pos <= frame_start:
                            raise ValueError("MCAP zstd chunk made no decompression progress.")
                except ValueError:
                    raise
                except zstd_err as exc:
                    raise ValueError(f"MCAP zstd chunk decompression failed: {exc}") from exc
                return b"".join(decompressed_parts)
            raise MissingCodecDependencyError("MCAP zstd decompression requires ZstdDecompressor.")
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
                            raise DecodeLimitError("MCAP zstd chunk exceeds maximum uncompressed size quota (Zip-bomb guard).")
                        stream_out.append(blk)
                _check_zstd_frame_ends(chunk_bytes, zstandard)
            except zstandard.ZstdError as exc:
                raise ValueError(f"MCAP zstd chunk decompression failed: {exc}") from exc
            if raw_bio.tell() < len(chunk_bytes):
                raise ValueError("MCAP zstd chunk has trailing unconsumed bytes.")
            return b"".join(stream_out)
        except ImportError as exc:
            raise MissingCodecDependencyError(
                "MCAP chunk uses 'zstd' compression, which requires 'zstandard' on Python < 3.14. "
                "Install with: pip install 'worldflux-cli[zstd]' (or 'worldflux-cli[all]')"
            ) from exc

    if comp == "lz4":
        try:
            import lz4.frame  # type: ignore[import-not-found]
        except ImportError as exc:
            raise MissingCodecDependencyError(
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
                raise DecodeLimitError("MCAP lz4 chunk exceeds maximum uncompressed size quota.")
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
    if nsec >= 1_000_000_000:
        raise ValueError("Invalid ROS 1 Header nsec (>= 1e9)")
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
    has_log_ts = log_time_ns >= 0
    ts_fallback = round(log_time_ns / 1e9, 6) if has_log_ts else 0.0

    if norm_schema == "std_msgs/bool":
        low_topic = topic.lower()
        if len(msg_bytes) < 1 or not any(kw in low_topic for kw in _INTERLOCK_TOPIC_KEYWORDS):
            return None
        flag = bool(msg_bytes[0] != 0)
        out_bool: dict[str, Any] = {"interlock": {"safety_override_active": flag, "unsigned_override": False}}
        if has_log_ts:
            out_bool["timestamp"] = ts_fallback
        return out_bool

    if norm_schema == "geometry_msgs/twist":
        if len(msg_bytes) < 48:
            return None
        vx, vy, _vz, _ax, _ay, az = struct.unpack_from("<6d", msg_bytes, 0)
        out: dict[str, Any] = {
            "navigation": {"ego_speed_mps": round(math.hypot(vx, vy), 5), "angular_z_rps": round(az, 5)}
        }
        if has_log_ts:
            out["timestamp"] = ts_fallback
        return out

    if norm_schema == "geometry_msgs/twiststamped":
        ts, _, off = _ros1_read_header(msg_bytes, 0)
        (vx, vy, _vz, _ax, _ay, az), _ = _ros1_read_f64_seq(msg_bytes, off, 6)
        return {
            "timestamp": round(ts if ts > 0 else ts_fallback, 6),
            "header_stamp": round(ts, 6),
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
            "header_stamp": round(ts, 6),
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
                    "header_stamp": round(ts, 6),
                    "sensor_state": {"min_clearance_m": math.nan, "lidar_healthy": False},
                    "navigation": {"nearest_human_dist_m": math.nan},
                }
            else:
                return None
        min_r = round(min(valid), 5)
        return {
            "timestamp": round(ts if ts > 0 else ts_fallback, 6),
            "header_stamp": round(ts, 6),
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
        out_js: dict[str, Any] = {
            "timestamp": round(ts if ts > 0 else ts_fallback, 6),
            "header_stamp": round(ts, 6),
        }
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
            "header_stamp": round(ts, 6),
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
                nk_map = state.setdefault("skipped_nk_counts", {})
                if isinstance(nk_map, dict):
                    label = f"{topic} ({schema_name or 'ros1'})"
                    nk_map[label] = int(nk_map.get(label, 0)) + 1
                continue

            decoded: dict[str, Any] | None = None
            try:
                decoded = _decode_ros1_msg(schema_name, data, log_time_ns, topic=topic)
            except Exception:
                decoded = None
            if decoded is not None and log_time_ns >= 0:
                last_ns_map = state.setdefault("last_channel_log_ns", {})
                if isinstance(last_ns_map, dict):
                    prev_ns = last_ns_map.get(conn_id)
                    if prev_ns is not None and log_time_ns < prev_ns:
                        state["channel_clock_regressions"] = int(state.get("channel_clock_regressions", 0)) + 1
                    last_ns_map[conn_id] = int(log_time_ns)
                decoded["timestamp_ns"] = int(log_time_ns)
                decoded["timestamp"] = log_time_ns / 1_000_000_000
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
                if norm_schema == "sensor_msgs/jointstate" or "action" in decoded:
                    act_list = state.setdefault("ros_action_indices", [])
                    if isinstance(act_list, list):
                        act_list.append(len(frames))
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
                try:
                    inflated = dec.decompress(raw_chunk, max_length=max_allowed + 1)
                except OSError as exc:
                    raise ValueError("ROS 1 .bag bz2 chunk decompression failed.") from exc
                if len(inflated) > max_allowed:
                    raise ValueError("ROS 1 .bag bz2 chunk exceeds maximum uncompressed quota.")
                if not dec.eof or dec.unused_data:
                    raise ValueError("Truncated ROS 1 .bag bz2 chunk or trailing unconsumed bytes.")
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
    schema_id: int | None = None,
    track_actions: bool = True,
) -> None:
    """Decode and ingest one ROS 2 message from MCAP or SQLite3 .db3 into raw frames."""
    def _record_skipped_nk() -> None:
        state["skipped_non_kinematic"] = state.get("skipped_non_kinematic", 0) + 1
        nk_map = state.setdefault("skipped_nk_counts", {})
        if isinstance(nk_map, dict):
            lbl = f"{topic or f'channel_{channel_id}'} ({schema_name or msg_encoding or 'binary'})"
            nk_map[lbl] = int(nk_map.get(lbl, 0)) + 1

    def _try_embedded_schema_decode() -> bool:
        """Attempt zero-dependency decoding using an OP_SCHEMA blob (fail-closed)."""
        if schema_id is None:
            return False
        blobs = state.get("_schema_blobs")
        if not isinstance(blobs, dict) or schema_id not in blobs:
            return False
        sname, senc, sdata = blobs[schema_id]
        senc_low = senc.strip().lower()
        can_decode_ros2 = msg_encoding == "cdr" and senc_low in ("ros2msg", "ros2idl")
        can_decode_pb = msg_encoding == "protobuf" and senc_low == "protobuf"
        if not (can_decode_ros2 or can_decode_pb):
            return False
        cache = state.setdefault("_parsed_schemas", {})
        if schema_id not in cache:
            if can_decode_ros2:
                cache[schema_id] = ("ros2", parse_embedded_ros2_schema(sname, senc_low, sdata))
            else:
                cache[schema_id] = ("pb", parse_protobuf_schema(sname, sdata))
        kind, parsed_schema = cache[schema_id]
        if parsed_schema is None:
            return False
        try:
            res = (
                decode_ros2_cdr_with_schema(parsed_schema, msg_bytes, log_time_ns, topic=topic)
                if kind == "ros2"
                else decode_protobuf_with_schema(parsed_schema, msg_bytes, log_time_ns, topic=topic)
            )
        except Exception:
            return False
        if res is None:
            return False
        frame, nf_cnt, pii_cnt = res
        _record_channel_clock()
        if pii_cnt:
            state["schema_pii_stripped"] = int(state.get("schema_pii_stripped", 0)) + int(pii_cnt)
        state["schema_decoded_custom"] = int(state.get("schema_decoded_custom", 0)) + 1
        sd_map = state.setdefault("schema_decoded_counts", {})
        if isinstance(sd_map, dict):
            lbl = f"{topic or f'channel_{channel_id}'} ({sname or msg_encoding or 'binary'})"
            sd_map[lbl] = int(sd_map.get(lbl, 0)) + 1
        has_kinematics = ("action" in frame) or isinstance(frame.get("navigation"), dict)
        if has_kinematics:
            # Avoid double-counting NaN/Inf values that stay in `frame` and are
            # scanned by `strip_biometrics` / `pre_nf - post_nf` during frame cleaning.
            kept_nf = 0
            if isinstance(frame.get("action"), list):
                kept_nf += _count_nonfinite_tokens(frame["action"])
            if isinstance(frame.get("navigation"), dict):
                kept_nf += _count_nonfinite_tokens(frame["navigation"])
            extra_nf = max(0, int(nf_cnt) - kept_nf)
            if extra_nf:
                state["dropped_nonfinite"] = int(state.get("dropped_nonfinite", 0)) + extra_nf
            if len(frames) >= max_premerge:
                state["truncated_frames"] = True
                return True
            if track_actions and "action" in frame:
                act_list = state.setdefault("ros_action_indices", [])
                if isinstance(act_list, list):
                    act_list.append(len(frames))
            ros2_indices.add(len(frames))
            frames.append(frame)
            if runtime_raw_frames is not None and len(runtime_raw_frames) < max_premerge:
                rt_copy = dict(frame)
                rt_copy.setdefault("topic", topic or f"channel_{channel_id}")
                if log_time_ns >= 0:
                    rt_copy.setdefault("log_time", round(log_time_ns / 1e9, 6))
                if seq is not None:
                    rt_copy.setdefault("seq", seq)
                runtime_raw_frames.append(rt_copy)
            if evaluated_topics_set is not None:
                evaluated_topics_set.add(topic or f"channel_{channel_id}")
        else:
            if nf_cnt:
                state["dropped_nonfinite"] = int(state.get("dropped_nonfinite", 0)) + int(nf_cnt)
            norm_s = sname.strip().lower()
            if allow_non_kinematic_topics and norm_s in NON_KINEMATIC_ROS2_SCHEMAS:
                _record_skipped_nk()
            else:
                state["unhandled_custom"] = int(state.get("unhandled_custom", 0)) + 1
                uh_map = state.setdefault("unhandled_custom_counts", {})
                if isinstance(uh_map, dict):
                    lbl = f"{topic or f'channel_{channel_id}'} ({sname or msg_encoding or 'binary'})"
                    uh_map[lbl] = int(uh_map.get(lbl, 0)) + 1
        return True

    norm_schema_raw = schema_name.strip().lower()
    is_json_std_string = (
        (msg_encoding == "json" or msg_encoding.endswith("+json"))
        and norm_schema_raw in ("std_msgs/msg/string", "std_msgs/string")
    )
    if allow_non_kinematic_topics and not is_json_std_string and norm_schema_raw in NON_KINEMATIC_ROS2_SCHEMAS:
        _record_skipped_nk()
        return
    if allow_non_kinematic_topics and norm_schema_raw in VALIDATED_AUX_ROS2_SCHEMAS:
        if msg_encoding == "cdr" and _validate_aux_ros2_cdr(norm_schema_raw, msg_bytes):
            _record_skipped_nk()
            return
        state["undecoded"] += 1
        if undecoded_counts is not None:
            label = f"{topic or f'channel_{channel_id}'} ({schema_name or msg_encoding or 'binary'})"
            undecoded_counts[label] = undecoded_counts.get(label, 0) + 1
        return

    def _record_channel_clock() -> None:
        # Track per-channel recording-order monotonicity across ALL encodings (CDR + JSON) BEFORE frame sync (B3 / R3-NEW-4).
        last_ns_map = state.setdefault("last_channel_log_ns", {})
        if isinstance(last_ns_map, dict) and log_time_ns >= 0:
            prev_ns = last_ns_map.get(channel_id)
            if prev_ns is not None and log_time_ns < prev_ns:
                state["channel_clock_regressions"] = int(state.get("channel_clock_regressions", 0)) + 1
            last_ns_map[channel_id] = int(log_time_ns)

    max_premerge = MAX_FRAMES * 4
    # 1. Explicit binary CDR path (or detected CDR header when encoding missing)
    has_cdr_magic = len(msg_bytes) >= 4 and msg_bytes[:2] in (b"\x00\x01", b"\x00\x00")
    if msg_encoding == "cdr" or (msg_encoding == "" and has_cdr_magic):
        dnf_box = [0]
        limit_exceeded = False
        try:
            decoded_cdr = _decode_ros2_cdr(
                schema_name, msg_bytes, log_time_ns, topic=topic, dropped_nf_out=dnf_box
            )
        except _JointStateLimitError:
            limit_exceeded = True
            decoded_cdr = None
        except Exception:
            decoded_cdr = None
        if decoded_cdr is not None:
            _record_channel_clock()
            if dnf_box[0]:
                state["dropped_nonfinite"] = int(state.get("dropped_nonfinite", 0)) + dnf_box[0]
            if log_time_ns >= 0:
                decoded_cdr["timestamp_ns"] = int(log_time_ns)
                decoded_cdr["timestamp"] = log_time_ns / 1_000_000_000
            if len(frames) >= max_premerge:
                state["truncated_frames"] = True
                return
            if track_actions and (norm_schema_raw in (
                "sensor_msgs/msg/jointstate",
                "sensor_msgs/jointstate",
                "control_msgs/msg/dynamicjointstate",
                "control_msgs/dynamicjointstate",
                "trajectory_msgs/msg/jointtrajectory",
                "trajectory_msgs/jointtrajectory",
            ) or "action" in decoded_cdr):
                act_list = state.setdefault("ros_action_indices", [])
                if isinstance(act_list, list):
                    act_list.append(len(frames))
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
        if not limit_exceeded and _try_embedded_schema_decode():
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
                    # R2-M01: Normalize/validate JSON log_time/timestamp consistently across rt True/False.
                    for _tk in ("log_time", "timestamp"):
                        if _tk in parsed and parsed[_tk] is not None:
                            _tv = parsed[_tk]
                            if isinstance(_tv, bool):
                                raise ValueError(f"Boolean {_tk} is invalid in JSON ROS message")
                            if isinstance(_tv, (int, float)):
                                try:
                                    _fv = float(_tv)
                                except OverflowError:
                                    raise ValueError(f"Overflowing {_tk} in JSON ROS message")
                                if not math.isfinite(_fv):
                                    # Preserve non-finite numeric timestamps so fail-closed NF audit counts them.
                                    continue
                            elif isinstance(_tv, str):
                                _s = _tv.strip()
                                if not _s:
                                    raise ValueError(f"Empty {_tk} string in JSON ROS message")
                                try:
                                    _fv = float(_s)
                                except (ValueError, OverflowError):
                                    try:
                                        _dt = datetime.fromisoformat(_s.replace("Z", "+00:00"))
                                        if _dt.tzinfo is None:
                                            _dt = _dt.replace(tzinfo=timezone.utc)
                                        parsed[_tk] = _dt.timestamp()
                                    except Exception:
                                        raise ValueError(f"Invalid {_tk} string in JSON ROS message")
                                else:
                                    if not math.isfinite(_fv):
                                        raise ValueError(f"Non-finite {_tk} string in JSON ROS message")
                                    parsed[_tk] = _fv
                            else:
                                raise ValueError(f"Unsupported {_tk} type in JSON ROS message")
                    _record_channel_clock()
                    if len(frames) >= max_premerge:
                        state["truncated_frames"] = True
                        return
                    if track_actions and "action" in parsed:
                        act_list = state.setdefault("ros_action_indices", [])
                        if isinstance(act_list, list):
                            act_list.append(len(frames))
                    frames.append(parsed)
                    if runtime_raw_frames is not None and len(runtime_raw_frames) < max_premerge:
                        # R4-H01: Recursively scrub untrusted JSON runtime frames before coalescing or returning.
                        cleaned_rt, _ = strip_biometrics(dict(parsed), set())
                        rt_json = cleaned_rt if isinstance(cleaned_rt, dict) else {}
                        rt_json.setdefault("topic", topic or f"channel_{channel_id}")
                        if log_time_ns >= 0:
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
    if _try_embedded_schema_decode():
        return
    state["undecoded"] += 1
    if undecoded_counts is not None:
        label = f"{topic or f'channel_{channel_id}'} ({schema_name or msg_encoding or 'binary'})"
        undecoded_counts[label] = undecoded_counts.get(label, 0) + 1


_CDR_SAFE_SCHEMA_KINDS: dict[str, int] = {
    "sensor_msgs/msg/jointstate": _native.SCHEMA_JOINT_STATE,
    "sensor_msgs/jointstate": _native.SCHEMA_JOINT_STATE,
    "trajectory_msgs/msg/jointtrajectory": _native.SCHEMA_JOINT_TRAJECTORY,
    "trajectory_msgs/jointtrajectory": _native.SCHEMA_JOINT_TRAJECTORY,
    "geometry_msgs/msg/twist": _native.SCHEMA_TWIST,
    "geometry_msgs/twist": _native.SCHEMA_TWIST,
    "geometry_msgs/msg/twiststamped": _native.SCHEMA_TWIST_STAMPED,
    "geometry_msgs/twiststamped": _native.SCHEMA_TWIST_STAMPED,
    "nav_msgs/msg/odometry": _native.SCHEMA_ODOMETRY,
    "nav_msgs/odometry": _native.SCHEMA_ODOMETRY,
}

_CDR_NUMERIC_SAFE_TOP_KEYS = frozenset(
    {
        "timestamp",
        "timestamp_ns",
        "header_stamp",
        "point_count",
        "action",
        "observation.state",
        "joint_names",
        "points",
        "navigation",
        "sensor_state",
        "dynamics",
        "interlock",
    }
)
_CDR_NUMERIC_SAFE_SUB_KEYS = frozenset(
    {
        "ego_speed_mps",
        "angular_z_rps",
        "pose_x_m",
        "pose_y_m",
        "min_clearance_m",
        "nearest_human_dist_m",
        "lidar_healthy",
        "accel_mps2",
        "safety_override_active",
        "unsigned_override",
    }
)


def _cdr_build_frames_from_native(
    decoded: dict[str, Any],
    *,
    topic: str,
    log_time_ns: int,
    seq: int | None,
    build_runtime: bool = True,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Convert a Rust ABI v3 decoded CDR object into exact audit & runtime dicts."""
    kind = decoded["k"]
    has_log_ts = log_time_ns >= 0
    ts_fallback = round(log_time_ns / 1e9, 6) if has_log_ts else 0.0
    has_nf = bool(decoded.get("nf")) if _native.has_cdr_nf_flags() else True
    log_time_s = round(log_time_ns / 1e9, 6) if (build_runtime and has_log_ts) else None
    rt_base: dict[str, Any] | None = None
    if build_runtime:
        rt_base = {"topic": topic}
        if log_time_s is not None:
            rt_base["log_time"] = log_time_s
            rt_base["timestamp"] = log_time_s
        if seq is not None:
            rt_base["seq"] = seq

    if kind == "jt":
        ht = float(decoded["ht"])
        jnames: list[str] = decoded["jn"]
        raw_pts: list[list[Any]] = decoded["pts"]
        last_dur_ns = int(decoded["ld"])
        all_points: list[dict[str, Any]] = []
        first_pos: list[float] = []
        first_vel: list[float] = []
        first_eff: list[float] = []
        for idx_p, pt in enumerate(raw_pts):
            p_arr, v_arr, a_arr, e_arr, dur_ns = pt
            all_points.append(
                {
                    "positions": p_arr,
                    "velocities": v_arr,
                    "accelerations": a_arr,
                    "effort": e_arr,
                    "time_from_start_ns": int(dur_ns),
                }
            )
            if idx_p == 0:
                first_pos, first_vel, first_eff = p_arr, v_arr, e_arr
        n_pts = len(all_points)
        audit_fr: dict[str, Any] = {
            "timestamp": log_time_ns / 1_000_000_000 if has_log_ts else round(ht if ht > 0 else ts_fallback, 6),
            "header_stamp": round(ht, 6),
            "point_count": n_pts,
            "points": all_points,
        }
        if has_log_ts:
            audit_fr["timestamp_ns"] = int(log_time_ns)
        if jnames:
            audit_fr["joint_names"] = jnames
        if first_pos:
            audit_fr["observation.state"] = first_pos
        if first_vel:
            audit_fr["action"] = first_vel
        elif first_pos:
            audit_fr["action"] = first_pos
        if not build_runtime:
            return audit_fr, None
        rt_points = [
            {
                "positions": list(pt["positions"]),
                "velocities": list(pt["velocities"]),
                "accelerations": list(pt["accelerations"]),
                "effort": list(pt["effort"]),
                "time_from_start_ns": pt["time_from_start_ns"],
            }
            for pt in all_points
        ]
        rt_fr: dict[str, Any] = {
            "topic": topic,
            "signal_role": "command",
            "point_count": n_pts,
            "points": rt_points,
        }
        if has_log_ts:
            rt_fr["log_time"] = log_time_s
            rt_fr["timestamp"] = log_time_s
            rt_fr["timestamp_ns"] = int(log_time_ns)
        if seq is not None:
            rt_fr["seq"] = seq
        if ht >= 0:
            rt_fr["header_stamp"] = round(ht, 6)
            if "timestamp" not in rt_fr:
                rt_fr["timestamp"] = round(ht, 6)
        if jnames:
            rt_fr["joint_names"] = list(jnames)
        if n_pts > 0:
            rt_fr["trajectory_duration_s"] = round(last_dur_ns / 1e9, 6)
        if first_pos:
            rt_fr["command_positions"] = list(first_pos)
        if first_vel:
            rt_fr["command_velocities"] = list(first_vel)
        if first_eff:
            rt_fr["command_efforts"] = list(first_eff)
        return audit_fr, rt_fr

    if kind == "js":
        ht_raw = decoded["ht"]
        ht = float(_native._restore_nf(ht_raw)) if has_nf else float(ht_raw)
        jnames = decoded["jn"]
        if has_nf:
            pos: list[float] = _native._restore_nf(decoded["p"])
            vel: list[float] = _native._restore_nf(decoded["v"])
        else:
            pos = decoded["p"]
            vel = decoded["v"]
        audit_fr = {
            "timestamp": log_time_ns / 1_000_000_000 if has_log_ts else round(ht if ht > 0 else ts_fallback, 6),
            "header_stamp": round(ht, 6),
        }
        if has_log_ts:
            audit_fr["timestamp_ns"] = int(log_time_ns)
        if jnames:
            audit_fr["joint_names"] = jnames
        if pos:
            audit_fr["observation.state"] = pos
        if vel:
            audit_fr["action"] = vel
        elif pos:
            audit_fr["action"] = list(pos)
        if not build_runtime or rt_base is None:
            return audit_fr, None
        eff: list[float] = _native._restore_nf(decoded["e"]) if has_nf else decoded["e"]
        if ht >= 0:
            rt_base["header_stamp"] = round(ht, 6)
            if "timestamp" not in rt_base:
                rt_base["timestamp"] = round(ht, 6)
        if jnames:
            rt_base["joint_names"] = list(jnames)
        if pos:
            rt_base["joint_positions"] = list(pos)
            rt_base["observation.state"] = list(pos)
        if vel:
            rt_base["joint_velocities"] = list(vel)
        if eff:
            rt_base["joint_efforts"] = list(eff)
        return audit_fr, rt_base

    if kind == "tw":
        if has_nf:
            vx = float(_native._restore_nf(decoded["vx"]))
            vy = float(_native._restore_nf(decoded["vy"]))
            az = float(_native._restore_nf(decoded["az"]))
        else:
            vx = float(decoded["vx"])
            vy = float(decoded["vy"])
            az = float(decoded["az"])
        speed = math.hypot(vx, vy)
        audit_fr = {
            "navigation": {"ego_speed_mps": round(speed, 5), "angular_z_rps": round(az, 5)},
        }
        if has_log_ts:
            audit_fr["timestamp_ns"] = int(log_time_ns)
            audit_fr["timestamp"] = log_time_ns / 1_000_000_000
        if not build_runtime or rt_base is None:
            return audit_fr, None
        if _is_cmd_topic(topic):
            rt_base["commanded_speed_mps"] = round(speed, 5)
            rt_base["commanded_linear_x"] = round(vx, 5)
            rt_base["commanded_angular_z"] = round(az, 5)
        else:
            rt_base["ego_speed_mps"] = round(speed, 5)
            rt_base["actual_linear_x"] = round(vx, 5)
            rt_base["angular_z_rps"] = round(az, 5)
        return audit_fr, rt_base

    if kind == "tws":
        if has_nf:
            ht = float(_native._restore_nf(decoded["ht"]))
            vx = float(_native._restore_nf(decoded["vx"]))
            vy = float(_native._restore_nf(decoded["vy"]))
            az = float(_native._restore_nf(decoded["az"]))
        else:
            ht = float(decoded["ht"])
            vx = float(decoded["vx"])
            vy = float(decoded["vy"])
            az = float(decoded["az"])
        speed = math.hypot(vx, vy)
        audit_fr = {
            "timestamp": log_time_ns / 1_000_000_000 if has_log_ts else round(ht if ht > 0 else ts_fallback, 6),
            "header_stamp": round(ht, 6),
            "navigation": {"ego_speed_mps": round(speed, 5), "angular_z_rps": round(az, 5)},
        }
        if has_log_ts:
            audit_fr["timestamp_ns"] = int(log_time_ns)
        if not build_runtime or rt_base is None:
            return audit_fr, None
        if ht >= 0:
            rt_base["header_stamp"] = round(ht, 6)
            if "timestamp" not in rt_base:
                rt_base["timestamp"] = round(ht, 6)
        if _is_cmd_topic(topic):
            rt_base["commanded_speed_mps"] = round(speed, 5)
            rt_base["commanded_linear_x"] = round(vx, 5)
            rt_base["commanded_angular_z"] = round(az, 5)
        else:
            rt_base["ego_speed_mps"] = round(speed, 5)
            rt_base["actual_linear_x"] = round(vx, 5)
            rt_base["angular_z_rps"] = round(az, 5)
        return audit_fr, rt_base

    if kind == "odom":
        if has_nf:
            ht = float(_native._restore_nf(decoded["ht"]))
            pose: list[float] = _native._restore_nf(decoded["pose"])
            cov0 = float(_native._restore_nf(decoded["cov0"]))
            vx = float(_native._restore_nf(decoded["vx"]))
            vy = float(_native._restore_nf(decoded["vy"]))
            az = float(_native._restore_nf(decoded["az"]))
        else:
            ht = float(decoded["ht"])
            pose = decoded["pose"]
            cov0 = float(decoded["cov0"])
            vx = float(decoded["vx"])
            vy = float(decoded["vy"])
            az = float(decoded["az"])
        speed = math.hypot(vx, vy)
        audit_fr = {
            "timestamp": log_time_ns / 1_000_000_000 if has_log_ts else round(ht if ht > 0 else ts_fallback, 6),
            "header_stamp": round(ht, 6),
            "navigation": {
                "ego_speed_mps": round(speed, 5),
                "pose_x_m": round(pose[0], 5),
                "pose_y_m": round(pose[1], 5),
                "angular_z_rps": round(az, 5),
            },
        }
        if has_log_ts:
            audit_fr["timestamp_ns"] = int(log_time_ns)
        if not build_runtime or rt_base is None:
            return audit_fr, None
        if ht >= 0:
            rt_base["header_stamp"] = round(ht, 6)
            if "timestamp" not in rt_base:
                rt_base["timestamp"] = round(ht, 6)
        pos3 = [round(pose[0], 5), round(pose[1], 5), round(pose[2], 5)]
        ori4 = [round(pose[3], 6), round(pose[4], 6), round(pose[5], 6), round(pose[6], 6)]
        rt_base["ego_speed_mps"] = round(speed, 5)
        rt_base["actual_linear_x"] = round(vx, 5)
        rt_base["angular_z_rps"] = round(az, 5)
        rt_base["position"] = pos3
        rt_base["pose"] = {"position": pos3, "orientation": ori4}
        rt_base["orientation_covariance_0"] = round(cov0, 6) if math.isfinite(cov0) else cov0
        return audit_fr, rt_base

    raise ValueError(f"Unexpected native CDR decode kind: {kind!r}")


class _TrustedCdrFrame(dict[str, Any]):
    """Private dict subclass marking frames built strictly by internal CDR decoders."""

    __slots__ = ("_has_nf",)

    def __init__(self, data: Any = (), *, has_nf: bool = True) -> None:
        super().__init__(data)
        self._has_nf = has_nf


def _ingest_native_cdr_record(
    *,
    topic: str,
    channel_id: int,
    norm_schema: str,
    decoded: dict[str, Any],
    log_time_ns: int,
    seq: int | None,
    frames: list[dict[str, Any]],
    ros2_indices: set[int],
    state: dict[str, Any],
    evaluated_topics_set: set[str] | None,
    runtime_raw_frames: list[dict[str, Any]] | None,
) -> None:
    last_ns_map = state.setdefault("last_channel_log_ns", {})
    if isinstance(last_ns_map, dict) and log_time_ns >= 0:
        prev_ns = last_ns_map.get(channel_id)
        if prev_ns is not None and log_time_ns < prev_ns:
            state["channel_clock_regressions"] = int(state.get("channel_clock_regressions", 0)) + 1
        last_ns_map[channel_id] = int(log_time_ns)
    max_premerge = MAX_FRAMES * 4
    if len(frames) >= max_premerge:
        state["truncated_frames"] = True
        return
    build_rt = runtime_raw_frames is not None and len(runtime_raw_frames) < max_premerge
    audit_fr, rt_fr = _cdr_build_frames_from_native(
        decoded,
        topic=topic,
        log_time_ns=log_time_ns,
        seq=seq,
        build_runtime=build_rt,
    )
    idx_new = len(frames)
    if norm_schema in (
        "sensor_msgs/msg/jointstate",
        "sensor_msgs/jointstate",
        "control_msgs/msg/dynamicjointstate",
        "control_msgs/dynamicjointstate",
        "trajectory_msgs/msg/jointtrajectory",
        "trajectory_msgs/jointtrajectory",
    ) or "action" in audit_fr:
        act_list = state.setdefault("ros_action_indices", [])
        if isinstance(act_list, list):
            act_list.append(idx_new)
    ros2_indices.add(idx_new)
    # B01: Track trusted internal CDR frame provenance strictly via private subclass type
    # (unforgeable by JSON/CSV/Parquet parsers and immune to Python id() reuse across GC).
    dnf = int(decoded.get("dnf", 0))
    if dnf:
        state["dropped_nonfinite"] = int(state.get("dropped_nonfinite", 0)) + dnf
    if decoded["k"] in ("jt", "js", "tw", "tws", "odom"):
        has_nf_flag = bool(decoded.get("nf")) if _native.has_cdr_nf_flags() else True
        audit_fr = _TrustedCdrFrame(audit_fr, has_nf=has_nf_flag)
    frames.append(audit_fr)
    if build_rt and runtime_raw_frames is not None and rt_fr is not None:
        runtime_raw_frames.append(rt_fr)
    if evaluated_topics_set is not None:
        evaluated_topics_set.add(topic or f"channel_{channel_id}")


def _walk_mcap_chunk_native_fast(
    inflated: bytes,
    integrity: McapIntegrity,
    schemas: dict[int, tuple[str, str]],
    channels: dict[int, tuple[str, int, str]],
    frames: list[dict[str, Any]],
    ros2_indices: set[int],
    state: dict[str, Any],
    *,
    allow_non_kinematic_topics: bool,
    undecoded_counts: dict[str, int] | None,
    evaluated_topics_set: set[str] | None,
    runtime_raw_frames: list[dict[str, Any]] | None,
    mcap_channels: dict[int, McapChannelTiming] | None,
) -> bool:
    """Use ABI v3 Rust chunk walker for hot CDR schemas; return False if unavailable."""
    # R2-B02: Never dispatch legacy ABI v3 libraries lacking nf/dnf capability flags.
    if not _native.is_native_available() or not _native.has_cdr_nf_flags() or len(inflated) < 4096:
        return False
    ch_kinds: dict[int, int] = {}
    for cid, (topic, sid, msg_enc) in channels.items():
        if msg_enc != "cdr":
            continue
        sname, _ = schemas.get(sid, ("", ""))
        norm_s = sname.strip().lower()
        kind = _CDR_SAFE_SCHEMA_KINDS.get(norm_s)
        if kind is not None:
            ch_kinds[cid] = kind
    if not ch_kinds:
        return False
    max_premerge = MAX_FRAMES * 4
    rem_msgs = max_premerge - len(frames)
    # M03: Once frame budget is exhausted, skip native decoding completely.
    if rem_msgs <= 0:
        return False
    try:
        chunk_res = _native.walk_mcap_chunk_ros2_json(inflated, ch_kinds, max_messages=rem_msgs)
    except _native.NativeInvalidInputError as exc:
        raise ValueError(str(exc)) from exc
    if chunk_res is None:
        return False
    mv = memoryview(inflated)
    for rec in chunk_res["records"]:
        if rec.get("fb"):
            rec_at = int(rec["at"])
            rec_len = int(rec["len"])
            single_slice = mv[rec_at : rec_at + 9 + rec_len]
            _walk_mcap_records(
                single_slice,
                integrity,
                schemas,
                channels,
                frames,
                ros2_indices,
                state,
                depth=1,
                allow_non_kinematic_topics=allow_non_kinematic_topics,
                undecoded_counts=undecoded_counts,
                evaluated_topics_set=evaluated_topics_set,
                runtime_raw_frames=runtime_raw_frames,
                mcap_channels=mcap_channels,
                timing_only=False,
                _skip_integrity_finish=True,
                _base_offset=rec_at,
            )
            continue
        rec_at = int(rec["at"])
        (payload_len,) = struct.unpack_from("<Q", mv, rec_at + 1)
        payload = mv[rec_at + 9 : rec_at + 9 + payload_len]
        if not integrity.accept(OP_MESSAGE, payload, rec_at, nested=True):
            continue
        cid = int(rec["cid"])
        msg_seq = int(rec["seq"])
        log_time_ns = int(rec["log"])
        pub_time_ns = int(rec["pub"])
        topic, sid, msg_encoding = channels[cid]
        schema_name, _ = schemas.get(sid, ("", ""))
        norm_schema_mcap = schema_name.strip().lower()
        timing = None
        if mcap_channels is not None:
            timing = mcap_channels.get(cid)
            if timing is None:
                timing = mcap_channels[cid] = McapChannelTiming(
                    topic or f"channel_{cid}", schema=schema_name, encoding=msg_encoding
                )
            timing.total_messages += 1
            captured = state.get("mcap_timing_message_count", 0)
            if captured < MAX_MCAP_TIMING_MESSAGES:
                timing.log_time_ns.append(log_time_ns)
                timing.publish_time_ns.append(pub_time_ns)
                timing.sequence.append(msg_seq)
                state["mcap_timing_message_count"] = captured + 1
        previous_frames = len(frames) if timing is not None else 0
        _ingest_native_cdr_record(
            topic=topic,
            channel_id=cid,
            norm_schema=norm_schema_mcap,
            decoded=rec["d"],
            log_time_ns=log_time_ns,
            seq=msg_seq,
            frames=frames,
            ros2_indices=ros2_indices,
            state=state,
            evaluated_topics_set=evaluated_topics_set,
            runtime_raw_frames=runtime_raw_frames,
        )
        if timing is not None and len(frames) > previous_frames:
            timing.decoded_messages += 1
    return True


MessageVisitor = Callable[[int, str, str, str, int, bytes], None]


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
    visitor: MessageVisitor | None = None,
    _skip_integrity_finish: bool = False,
    _base_offset: int = 0,
) -> None:
    if depth > MAX_CHUNK_DEPTH:
        raise ValueError("Nested MCAP chunk recursion limit exceeded (Zip-bomb guard).")

    off = 0
    total = len(buf)
    while off < total:
        if off + 9 > total:
            raise ValueError("Truncated MCAP record header.")
        record_at = _base_offset + (off if depth else off + len(MCAP_MAGIC))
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
            encoding, pos = _read_prefixed_string(payload, pos)
            schemas[schema_id] = (schema_name, encoding)
            if pos + 4 <= len(payload):
                try:
                    schema_data, _ = _read_prefixed_bytes(payload, pos)
                    blobs = state.setdefault("_schema_blobs", {})
                    if isinstance(blobs, dict):
                        blobs[schema_id] = (schema_name, encoding, schema_data)
                except ValueError:
                    pass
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
            if visitor is not None:
                visitor(channel_id, topic, schema_name, msg_encoding, log_time_ns, msg_bytes)
                continue
            norm_schema_mcap = schema_name.strip().lower()
            is_json_std_string_mcap = (
                (msg_encoding == "json" or msg_encoding.endswith("+json"))
                and norm_schema_mcap in ("std_msgs/msg/string", "std_msgs/string")
            )
            is_excluded_nk = allow_non_kinematic_topics and not is_json_std_string_mcap and (
                norm_schema_mcap in NON_KINEMATIC_ROS2_SCHEMAS
                or (
                    norm_schema_mcap in VALIDATED_AUX_ROS2_SCHEMAS
                    and msg_encoding == "cdr"
                    and _validate_aux_ros2_cdr(norm_schema_mcap, msg_bytes)
                )
            )
            timing = None
            if mcap_channels is not None and not is_excluded_nk:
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
            previous_schema_decoded = int(state.get("schema_decoded_custom", 0)) if timing is not None else 0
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
                schema_id=schema_id,
                track_actions=not timing_only,
            )
            if timing is not None:
                if len(frames) > previous_frames:
                    timing.decoded_messages += 1
                    if timing_only:
                        # Readiness only needs clocks and decode counts. Keeping all
                        # decoded dictionaries would dwarf the timestamp arrays.
                        state["decoded"] = state.get("decoded", 0) + 1
                        frames.clear()
                        ros2_indices.clear()
                if int(state.get("schema_decoded_custom", 0)) > previous_schema_decoded:
                    timing.structurally_decoded_messages += 1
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
                raise DecodeLimitError(
                    "MCAP chunk header uncompressed_size exceeds 64 MiB/chunk or 256 MiB total quota. "
                    "Pre-filter large recordings with `mcap filter` (topic/time window) before running wflux; "
                    "`--ignore-non-kinematic` skips recognized auxiliary topics only after chunk decompression."
                )
            chunk_bytes = bytes(payload[rec_start : rec_start + rec_len])
            try:
                inflated = _decompress_chunk(compression, chunk_bytes, max_bytes=uncompressed_size)
            except DecodeLimitError as exc:
                if uncompressed_size == min(MAX_CHUNK_BYTES, rem_budget):
                    raise
                raise ValueError(f"MCAP chunk exceeds declared uncompressed_size. {exc}") from exc
            if (uncompressed_size > 0 or len(inflated) > 0) and len(inflated) != uncompressed_size:
                raise ValueError("MCAP chunk uncompressed_size does not match actual inflated length.")
            if uncompressed_crc != 0 and (zlib.crc32(inflated) & 0xFFFFFFFF) != uncompressed_crc:
                raise ValueError(f"MCAP chunk CRC32 verification failed at byte {record_at}.")
            state["total_inflated"] += len(inflated)
            if state["total_inflated"] > MAX_TOTAL_UNCOMPRESSED_BYTES:
                raise DecodeLimitError(
                    "MCAP total uncompressed volume exceeds 256 MiB safety limit. "
                    "Pre-filter large recordings with `mcap filter` (topic/time window) before running wflux; "
                    "`--ignore-non-kinematic` skips recognized auxiliary topics only after chunk decompression."
                )
            integrity.begin_chunk(inflated)
            used_native_chunk = False
            if not timing_only and visitor is None:
                used_native_chunk = _walk_mcap_chunk_native_fast(
                    inflated,
                    integrity,
                    schemas,
                    channels,
                    frames,
                    ros2_indices,
                    state,
                    allow_non_kinematic_topics=allow_non_kinematic_topics,
                    undecoded_counts=undecoded_counts,
                    evaluated_topics_set=evaluated_topics_set,
                    runtime_raw_frames=runtime_raw_frames,
                    mcap_channels=mcap_channels,
                )
            if not used_native_chunk:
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
                    visitor=visitor,
                )
    if not depth and not _skip_integrity_finish:
        integrity.finish()


def visit_mcap_messages(raw: bytes, visitor: MessageVisitor) -> dict[int, tuple[str, int, str]]:
    """Walk unmerged messages, including chunks, with container integrity checks."""
    integrity = McapIntegrity(raw)
    channels: dict[int, tuple[str, int, str]] = {}
    _walk_mcap_records(
        integrity.raw[8:-8], integrity, {}, channels, [], set(),
        {"undecoded": 0, "total_inflated": 0}, visitor=visitor,
    )
    return channels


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


def _non_finite_rank(val: float) -> int:
    """Deterministic total order for non-finite floats: NaN > +Inf > -Inf."""
    if math.isnan(val):
        return 3
    return 2 if val > 0 else 1


def _non_finite_rank_opt(val: Any) -> int:
    if isinstance(val, float) and not math.isfinite(val):
        return _non_finite_rank(val)
    return 0


def _merge_hazard_section(
    dst: dict[str, Any],
    src: dict[str, Any],
    *,
    pose_state: dict[str, Any] | None = None,
) -> None:
    pose_keys = ("pose_x_m", "pose_y_m")
    src_has_pose = any(k in src for k in pose_keys)
    adopt_pose = True
    if src_has_pose and pose_state is not None:
        spd = src.get("ego_speed_mps")
        spd_nf = _non_finite_rank_opt(spd)
        spd_val = float(spd) if _is_finite_float_or_int(spd) else float("-inf")
        px = src.get("pose_x_m")
        py = src.get("pose_y_m")
        px_nf = _non_finite_rank_opt(px)
        py_nf = _non_finite_rank_opt(py)
        px_val = float(px) if _is_finite_float_or_int(px) else float("-inf")
        py_val = float(py) if _is_finite_float_or_int(py) else float("-inf")
        cand_key = (max(px_nf, py_nf), spd_nf, spd_val, px_nf, px_val, py_nf, py_val)
        prev_key = pose_state.get("key")
        if prev_key is None or cand_key > prev_key:
            pose_state["key"] = cand_key
            for pk in pose_keys:
                dst.pop(pk, None)
            adopt_pose = True
        else:
            adopt_pose = False

    for k, v in src.items():
        if k in pose_keys and pose_state is not None:
            if adopt_pose:
                dst[k] = v
            continue
        prev = dst.get(k)
        # Preserve non-finite NaN/Inf values with a strict total order (NaN > +Inf > -Inf)
        # so fail-closed detection and permutation invariance both hold regardless of arrival order.
        v_nf = isinstance(v, float) and not math.isfinite(v)
        p_nf = isinstance(prev, float) and not math.isfinite(prev)
        if v_nf and p_nf:
            if _non_finite_rank(v) > _non_finite_rank(prev):
                dst[k] = v
            continue
        if v_nf:
            dst[k] = v
        elif p_nf:
            continue
        elif k in ("min_clearance_m", "nearest_human_dist_m") and _is_finite_float_or_int(v) and _is_finite_float_or_int(prev):
            dst[k] = min(float(prev), float(v))
        elif k == "ego_speed_mps" and _is_finite_float_or_int(v) and _is_finite_float_or_int(prev):
            dst[k] = max(float(prev), float(v))
        elif k in ("angular_z_rps", "accel_mps2") and _is_finite_float_or_int(v) and _is_finite_float_or_int(prev):
            if (abs(float(v)), float(v)) > (abs(float(prev)), float(prev)):
                dst[k] = float(v)
            else:
                dst[k] = float(prev)
        elif (k == "lidar_healthy" or k.endswith("_healthy")) and isinstance(v, bool) and isinstance(prev, bool):
            dst[k] = bool(prev) and bool(v)
        elif (
            k in ("safety_override_active", "unsigned_override", "collision", "glare_active")
            and isinstance(v, bool)
            and isinstance(prev, bool)
        ):
            dst[k] = bool(prev) or bool(v)
        else:
            dst[k] = v


def _merge_simultaneous_ros2_frames(
    frames: list[dict[str, Any]], ros2_indices: set[int], *, hold_kinematics: bool = True,
    held: dict[str, int] | None = None,
    action_indices: set[int] | None = None,
    dropped_nf_out: list[int] | None = None,
) -> list[dict[str, Any]]:
    """Group complementary ROS 2 topics at exact `timestamp_ns`, then apply strictly causal 100 ms ZOH.

    No post-ZOH 50 ms re-bucketing is performed, so:
    - Arrival order never affects results (same-timestamp samples merge before ZOH).
    - Future samples never overwrite, suppress, or resurrect earlier measurements.
    - Explicit NaN/Inf resets ZOH cleanly and can never be masked by older finite values.
    - Action/JointState frames (including empty JointState) remain completely isolated.
    """
    if not frames or not ros2_indices:
        return frames

    pre_merge_nf = sum(_count_nonfinite_tokens(fr) for idx, fr in enumerate(frames) if idx in ros2_indices)

    exact_groups: dict[int, dict[str, Any]] = {}
    pose_states: dict[int, dict[str, Any]] = {}
    extra_action_frames: list[dict[str, Any]] = []
    passthrough: list[dict[str, Any]] = []
    for idx, fr in enumerate(frames):
        if idx not in ros2_indices:
            passthrough.append(fr)
            continue
        ts_ns_raw = fr.get("timestamp_ns")
        ts = fr.get("timestamp")
        has_ns = isinstance(ts_ns_raw, int) and not isinstance(ts_ns_raw, bool) and ts_ns_raw >= 0
        if has_ns:
            fr_ts_ns = int(ts_ns_raw)
        elif not isinstance(ts, (int, float)) or not math.isfinite(float(ts)):
            passthrough.append(fr)
            continue
        else:
            fr_ts_ns = int(round(float(ts) * 1_000_000_000))

        # NEVER mix action / JointState frames (including empty JointState) into hazard groups.
        has_hazard_sections = any(isinstance(fr.get(sec), dict) for sec in ("navigation", "sensor_state", "dynamics", "interlock"))
        is_explicit_action = action_indices is not None and idx in action_indices
        if (is_explicit_action or "action" in fr or "observation.state" in fr) and not has_hazard_sections:
            extra_action_frames.append(
                _TrustedCdrFrame(fr, has_nf=fr._has_nf) if type(fr) is _TrustedCdrFrame else dict(fr)
            )
            continue

        merged = exact_groups.get(fr_ts_ns)
        if merged is None:
            merged = (
                {"timestamp_ns": fr_ts_ns, "timestamp": fr_ts_ns / 1_000_000_000}
                if has_ns
                else {"timestamp": round(float(ts), 6)}
            )
            exact_groups[fr_ts_ns] = merged
        elif has_ns and "timestamp_ns" not in merged:
            merged["timestamp_ns"] = fr_ts_ns
            merged["timestamp"] = fr_ts_ns / 1_000_000_000

        if "header_stamp" in fr:
            prev_hdr = merged.get("header_stamp")
            if prev_hdr is None or float(fr["header_stamp"]) < float(prev_hdr):
                merged["header_stamp"] = fr["header_stamp"]

        for section in ("navigation", "sensor_state", "dynamics", "interlock"):
            if isinstance(fr.get(section), dict):
                ps = pose_states.setdefault(fr_ts_ns, {}) if section == "navigation" else None
                _merge_hazard_section(merged.setdefault(section, {}), fr[section], pose_state=ps)
        for k in ("action", "observation.state"):
            if k in fr:
                prev_vec = merged.get(k)
                cur_vec = fr[k]
                prev_nf = isinstance(prev_vec, list) and any(not _is_finite_float_or_int(x) for x in prev_vec)
                cur_nf = isinstance(cur_vec, list) and any(not _is_finite_float_or_int(x) for x in cur_vec)
                if prev_nf and not cur_nf:
                    continue
                merged[k] = cur_vec

    ordered_ts = sorted(exact_groups)
    exact_frames = [exact_groups[t] for t in ordered_ts]

    if hold_kinematics:
        last_speed_ts_ns: int | None = None
        last_speed_val: float | None = None
        last_clr_ts_ns: int | None = None
        last_clr_val: float | None = None
        for ts_ns, fr in zip(ordered_ts, exact_frames):
            nav = fr.get("navigation") if isinstance(fr.get("navigation"), dict) else {}
            sens = fr.get("sensor_state") if isinstance(fr.get("sensor_state"), dict) else {}

            has_explicit_speed = "ego_speed_mps" in nav
            has_finite_speed = _is_finite_float_or_int(nav.get("ego_speed_mps"))
            has_explicit_clr = ("min_clearance_m" in sens) or ("nearest_human_dist_m" in nav)
            has_finite_clr = _is_finite_float_or_int(sens.get("min_clearance_m")) or _is_finite_float_or_int(
                nav.get("nearest_human_dist_m")
            )

            if has_explicit_speed and not has_finite_speed:
                last_speed_ts_ns = last_speed_val = None
            if has_explicit_clr and not has_finite_clr:
                last_clr_ts_ns = last_clr_val = None

            if (
                has_finite_speed
                and not has_explicit_clr
                and last_clr_ts_ns is not None
                and 0 < (ts_ns - last_clr_ts_ns) <= 100_000_000
                and last_clr_val is not None
            ):
                sens = fr.setdefault("sensor_state", {})
                nav = fr.setdefault("navigation", {})
                sens["min_clearance_m"] = last_clr_val
                nav["nearest_human_dist_m"] = last_clr_val
                if held is not None:
                    held["clearance"] += 1
            elif (
                has_finite_clr
                and not has_explicit_speed
                and last_speed_ts_ns is not None
                and 0 < (ts_ns - last_speed_ts_ns) <= 100_000_000
                and last_speed_val is not None
            ):
                nav = fr.setdefault("navigation", {})
                nav["ego_speed_mps"] = last_speed_val
                if held is not None:
                    held["speed"] += 1

            # Update ZOH state ONLY from explicit finite measurements on this exact timestamp.
            if has_finite_speed:
                last_speed_ts_ns, last_speed_val = ts_ns, float(nav["ego_speed_mps"])
            if has_finite_clr:
                clr_val = (
                    float(sens["min_clearance_m"])
                    if _is_finite_float_or_int(sens.get("min_clearance_m"))
                    else float(nav["nearest_human_dist_m"])
                )
                last_clr_ts_ns, last_clr_val = ts_ns, clr_val

    def _sort_key(item: tuple[int, dict[str, Any]]) -> tuple[int, int]:
        pos, frame = item
        ns = frame.get("timestamp_ns")
        if isinstance(ns, int) and not isinstance(ns, bool):
            return (ns, pos)
        tval = frame.get("timestamp", 0.0)
        return (int(round(float(tval) * 1_000_000_000)), pos)

    combined = [f for _, f in sorted(enumerate(exact_frames + extra_action_frames), key=_sort_key)]
    if dropped_nf_out is not None and pre_merge_nf > 0:
        post_merge_nf = sum(_count_nonfinite_tokens(fr) for fr in combined)
        if pre_merge_nf > post_merge_nf:
            dropped_nf_out[0] += pre_merge_nf - post_merge_nf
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
        if type(meta.num_row_groups) is not int or meta.num_row_groups < 0:
            raise ValueError("Invalid Parquet row-group count.")
        total_rg_bytes = 0
        for i in range(meta.num_row_groups):
            size = meta.row_group(i).total_byte_size
            if type(size) is not int or size < 0:
                raise ValueError("Invalid Parquet row-group byte count.")
            total_rg_bytes += size
            if total_rg_bytes > MAX_TOTAL_UNCOMPRESSED_BYTES:
                raise DecodeLimitError(
                    f"Parquet row-group volume exceeds {MAX_TOTAL_UNCOMPRESSED_BYTES:,} bytes."
                )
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
    for batch in pf.iter_batches(columns=wanted, batch_size=512):
        running_arrow_bytes += sum(int(getattr(batch.column(name), "nbytes", 0)) for name in wanted)
        if running_arrow_bytes > MAX_TOTAL_UNCOMPRESSED_BYTES:
            raise DecodeLimitError(f"Parquet decoded volume exceeds {MAX_TOTAL_UNCOMPRESSED_BYTES:,} bytes.")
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


_ISFINITE = math.isfinite


def _count_nonfinite_tokens(value: Any) -> int:
    tv = type(value)
    if tv is float:
        return 0 if _ISFINITE(value) else 1
    if tv is int or tv is bool or value is None:
        return 0
    if tv is str:
        return 1 if value.strip().lower() in _NONFINITE_TOKEN_STRINGS else 0
    if tv is list:
        total = 0
        for item in value:
            ti = type(item)
            if ti is float:
                if not _ISFINITE(item):
                    total += 1
            elif ti is int or ti is bool or item is None:
                continue
            else:
                total += _count_nonfinite_tokens(item)
        return total
    if tv is dict:
        total = 0
        for v in value.values():
            tv2 = type(v)
            if tv2 is float:
                if not _ISFINITE(v):
                    total += 1
            elif tv2 is int or tv2 is bool or v is None:
                continue
            else:
                total += _count_nonfinite_tokens(v)
        return total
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
            with open(fd, "wb") as handle:
                handle.write(raw_bytes)
            conn = sqlite3.connect(f"{tmp_path.as_uri()}?mode=ro", uri=True)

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
        fmt = "serialization_format" if "serialization_format" in topic_cols else "'cdr'"
        topic_rows = conn.execute(f"SELECT id, name, type, {fmt} FROM topics ORDER BY id ASC")
        for tid, topic_name_raw, msg_type_raw, ser_fmt_raw in topic_rows:
            if type(tid) is not int or tid in channels:
                raise ValueError("Invalid or duplicate ROS 2 .db3 topic ID.")
            topic_name = str(topic_name_raw or f"channel_{tid}")
            msg_type = str(msg_type_raw or "")
            ser_fmt = str(ser_fmt_raw or "cdr").strip().lower()
            schemas[tid] = (msg_type, ser_fmt)
            channels[tid] = (topic_name, tid, ser_fmt)

        cur = conn.execute("SELECT topic_id, timestamp, data FROM messages ORDER BY id ASC")
        while True:
            batch = cur.fetchmany(2048)
            if not batch:
                break
            for tid, ts_raw, blob in batch:
                if type(tid) is not int or tid not in channels:
                    raise ValueError("ROS 2 .db3 message references an invalid or unknown topic ID.")
                if ts_raw is not None and type(ts_raw) is not int:
                    raise ValueError("Expected an integer ROS 2 .db3 timestamp.")
                # SQLite's BLOB affinity does not enforce the storage class.
                # bytes(integer) would allocate that many zero bytes.
                if not isinstance(blob, bytes):
                    raise ValueError("Expected a BLOB for ROS 2 .db3 message data.")
                ts_ns = ts_raw if ts_raw is not None else -1
                topic, schema_id, msg_encoding = channels[tid]
                schema_name, _schema_enc = schemas[schema_id]
                _ingest_ros2_message(
                    topic=topic,
                    channel_id=tid,
                    schema_name=schema_name,
                    msg_encoding=msg_encoding,
                    msg_bytes=blob,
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


def _copy_frame_isolated(fr: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in fr.items():
        if k == "points" and type(v) is list:
            out[k] = [
                {pk: list(pv) if type(pv) is list else pv for pk, pv in pt.items()} if type(pt) is dict else pt
                for pt in v
            ]
        elif type(v) is list:
            out[k] = list(v)
        elif type(v) is dict:
            out[k] = dict(v)
        else:
            out[k] = v
    return out


def parse_container_bytes(
    raw_bytes: bytes,
    *,
    allow_non_kinematic_topics: bool = False,
    capture_mcap_timing: bool = False,
    hold_kinematics: bool = True,
    include_runtime_frames: bool = True,
    include_action_frames: bool = True,
    _preserve_trusted_frames: bool = False,
) -> ParsedContainer:
    """Parse ROS 2 MCAP v0, LeRobot Parquet/JSONL, or JSON episode bytes and strip PII."""
    schemas: dict[int, tuple[str, str]] = {}
    channels: dict[int, tuple[str, int, str]] = {}
    raw_frames: list[dict[str, Any]] = []
    ros2_indices: set[int] = set()
    state = {"undecoded": 0, "total_inflated": 0, "corrupt_lines": 0, "skipped_non_kinematic": 0}
    undecoded_counts: dict[str, int] = {}
    evaluated_topics_set: set[str] = set()
    runtime_raw_frames: list[dict[str, Any]] | None = [] if include_runtime_frames else None
    runtime_frames_out: list[dict[str, Any]] | None = None
    mcap_channels: dict[int, McapChannelTiming] | None = None
    header_context = RecordingContext()
    held = {"speed": 0, "clearance": 0}
    warnings: list[str] = []

    raw_action_snapshot: list[dict[str, Any]] | None = None

    def _snapshot_actions() -> None:
        nonlocal raw_action_snapshot
        if not include_action_frames:
            return
        idxs = state.get("ros_action_indices")
        if isinstance(idxs, list) and idxs:
            n_raw = len(raw_frames)
            raw_action_snapshot = [
                _TrustedCdrFrame(_copy_frame_isolated(fr), has_nf=fr._has_nf)
                if type(fr) is _TrustedCdrFrame
                else _copy_frame_isolated(fr)
                for i in idxs
                if 0 <= i < n_raw
                for fr in (raw_frames[i],)
            ]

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
        _snapshot_actions()
        _dnf_merge = [0]
        raw_frames = _merge_simultaneous_ros2_frames(
            raw_frames,
            ros2_indices,
            hold_kinematics=hold_kinematics,
            held=held,
            action_indices=set(state.get("ros_action_indices") or []),
            dropped_nf_out=_dnf_merge,
        )
        if _dnf_merge[0]:
            state["dropped_nonfinite"] = int(state.get("dropped_nonfinite", 0)) + _dnf_merge[0]
        if runtime_raw_frames is not None:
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
        _snapshot_actions()
        _dnf_merge = [0]
        raw_frames = _merge_simultaneous_ros2_frames(
            raw_frames,
            ros2_indices,
            hold_kinematics=hold_kinematics,
            held=held,
            action_indices=set(state.get("ros_action_indices") or []),
            dropped_nf_out=_dnf_merge,
        )
        if _dnf_merge[0]:
            state["dropped_nonfinite"] = int(state.get("dropped_nonfinite", 0)) + _dnf_merge[0]
        if runtime_raw_frames is not None:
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
        _snapshot_actions()
        _dnf_merge = [0]
        raw_frames = _merge_simultaneous_ros2_frames(
            raw_frames,
            ros2_indices,
            hold_kinematics=hold_kinematics,
            held=held,
            action_indices=set(state.get("ros_action_indices") or []),
            dropped_nf_out=_dnf_merge,
        )
        if _dnf_merge[0]:
            state["dropped_nonfinite"] = int(state.get("dropped_nonfinite", 0)) + _dnf_merge[0]
        if runtime_raw_frames is not None:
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

    schema_decoded_map = state.get("schema_decoded_counts")
    schema_decoded_topics = (
        [f"{k} x{schema_decoded_map[k]}" for k in sorted(schema_decoded_map)]
        if isinstance(schema_decoded_map, dict)
        else []
    )
    schema_decoded_custom_count = int(state.get("schema_decoded_custom", 0))
    unhandled_message_count = int(state.get("unhandled_custom", 0))
    if schema_decoded_custom_count > 0:
        sd_preview = f" Topics: {', '.join(schema_decoded_topics[:5])}." if schema_decoded_topics else ""
        warnings.append(
            f"Validated {schema_decoded_custom_count} custom-schema message(s) via embedded schema definitions.{sd_preview}"
        )
    if unhandled_message_count > 0:
        warnings.append(
            f"{unhandled_message_count} structurally valid custom-schema message(s) were not mapped to safety axioms."
        )
    undecoded_topics = [f"{k} x{undecoded_counts[k]}" for k in sorted(undecoded_counts)]
    if state["undecoded"] > 0:
        topic_preview = f" Topics: {', '.join(undecoded_topics[:5])}." if undecoded_topics else ""
        warnings.append(
            f"Skipped {state['undecoded']} undecodable binary message(s) whose schema/encoding is not supported.{topic_preview}"
        )
    if state.get("channel_clock_regressions", 0) > 0:
        warnings.append(
            f"Detected {state['channel_clock_regressions']} per-channel recording timestamp regression(s) before 50 ms frame sync."
        )
    if state["skipped_non_kinematic"] > 0:
        nk_map = state.get("skipped_nk_counts")
        if isinstance(nk_map, dict) and nk_map:
            top_nk = sorted(nk_map.items(), key=lambda kv: (-int(kv[1]), kv[0]))[:8]
            breakdown = ", ".join(f"{k} x{v}" for k, v in top_nk)
            if len(nk_map) > 8:
                breakdown += f", +{len(nk_map) - 8} more"
            warnings.append(
                f"Ignored {state['skipped_non_kinematic']} non-kinematic auxiliary ROS 2 message(s) "
                f"per explicit opt-in. Excluded: {breakdown}."
            )
        else:
            warnings.append(
                f"Ignored {state['skipped_non_kinematic']} non-kinematic auxiliary ROS 2 message(s) "
                "per explicit opt-in."
            )
    if state["corrupt_lines"] > 0 and file_format == "CSV Telemetry":
        warnings.append(f"Found {state['corrupt_lines']} incomplete or invalid CSV row(s).")
    elif state["corrupt_lines"] > 0:
        warnings.append(f"Rejected {state['corrupt_lines']} corrupt or non-object JSON/JSONL record(s).")

    if not raw_frames:
        if state["undecoded"] > 0:
            seen_schemas = sorted({name for name, _ in schemas.values() if name})
            container_label = "MCAP" if file_format.startswith("MCAP") else file_format
            supported_desc = (
                "Supported ROS 1 schemas: Twist, TwistStamped, Odometry, LaserScan, JointState, Imu, interlock Bool, or UTF-8 JSON."
                if file_format.startswith("ROS 1")
                else "Supported ROS 2 CDR schemas: Twist, TwistStamped, Odometry, LaserScan, JointState, DynamicJointState, JointTrajectory, Imu, Range, Accel, AccelStamped, interlock Bool, or UTF-8 JSON."
            )
            raise UnsupportedMessageEncodingError(
                f"{container_label} contains {state['undecoded']} undecodable binary message(s) "
                f"with unsupported or invalid schema(s) {seen_schemas}. "
                f"{supported_desc}",
                file_format=file_format,
            )
        raise ValueError(
            "No telemetry frames detected. Supply a valid ROS 2 .mcap/.db3, ROS 1 .bag, LeRobot .parquet/.jsonl, .csv, or JSON rollout."
        )

    if len(raw_frames) > MAX_FRAMES or state.get("truncated_frames"):
        raw_frames = raw_frames[:MAX_FRAMES]
        warnings.append(f"Input frames truncated after {MAX_FRAMES} frames.")

    found_keys: set[str] = set()
    stripped_count = int(state.get("schema_pii_stripped", 0))
    if stripped_count > 0:
        found_keys.add("embedded_schema_pii")
    stripped_nonfinite_count = int(state.get("dropped_nonfinite", 0))
    clean_frames: list[dict[str, Any]] = []
    _jn_scrub_cache: dict[tuple[str, ...], tuple[list[str], int, tuple[str, ...], bool]] = {}

    def _clean_cdr_frame_fast(frame: dict[str, Any]) -> tuple[dict[str, Any], int, set[str], int]:
        """Exact fast-path biometric scrubber + nonfinite flag strictly for verified internal CDR frames."""
        if not set(frame.keys()).issubset(_CDR_NUMERIC_SAFE_TOP_KEYS):
            return ({}, 0, set(), -1)
        out_f: dict[str, Any] = {}
        cnt = 0
        fkeys: set[str] = set()
        has_nf_out = frame._has_nf if type(frame) is _TrustedCdrFrame else True
        for k, v in frame.items():
            if k == "joint_names" and isinstance(v, list):
                jtuple = tuple(x if isinstance(x, str) else "\x00non_str" for x in v)
                if "\x00non_str" in jtuple:
                    return ({}, 0, set(), -1)
                cached = _jn_scrub_cache.get(jtuple)
                if cached is None:
                    tmp_fk: set[str] = set()
                    cleaned_jn, c_jn = strip_biometrics({"joint_names": v}, tmp_fk)
                    c_list = cleaned_jn.get("joint_names", v) if isinstance(cleaned_jn, dict) else v
                    jn_has_nf = any(
                        isinstance(x, str) and x.strip().lower() in _NONFINITE_TOKEN_STRINGS for x in c_list
                    )
                    cached = (c_list, c_jn, tuple(tmp_fk), jn_has_nf)
                    _jn_scrub_cache[jtuple] = cached
                out_f["joint_names"] = list(cached[0])
                cnt += cached[1]
                fkeys.update(cached[2])
                if cached[3]:
                    has_nf_out = True
            elif k == "points" and isinstance(v, list):
                # JointTrajectory points are validated strictly finite f64 lists + int dur_ns in Rust/Python.
                out_f[k] = v
            elif k in ("action", "observation.state") and isinstance(v, list):
                out_f[k] = v
            elif isinstance(v, dict):
                if not _CDR_NUMERIC_SAFE_SUB_KEYS.issuperset(v.keys()):
                    return ({}, 0, set(), -1)
                out_f[k] = v
            else:
                out_f[k] = v
        if _preserve_trusted_frames and type(frame) is _TrustedCdrFrame and not has_nf_out:
            return (_TrustedCdrFrame(out_f, has_nf=False), cnt, fkeys, 0)
        return (out_f, cnt, fkeys, 0)

    for frame in raw_frames:
        if type(frame) is _TrustedCdrFrame:
            cleaned_fast, c_fast, fk_fast, rc_fast = _clean_cdr_frame_fast(frame)
            if rc_fast == 0:
                stripped_count += c_fast
                found_keys.update(fk_fast)
                clean_frames.append(cleaned_fast)
                continue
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
    # Build sanitized action/JointState frames in EXACT recording order so payload clock regressions stay visible (R3-NEW-2 / R4-NEW-2).
    def _build_sanitized_action_frames(snapshot: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
        if not snapshot:
            return None
        ordered = snapshot[:MAX_FRAMES]
        out_acts: list[dict[str, Any]] = []
        for fr in ordered:
            if type(fr) is _TrustedCdrFrame:
                cleaned_fast, _c_fast, _fk_fast, rc_fast = _clean_cdr_frame_fast(fr)
                if rc_fast == 0:
                    out_acts.append(cleaned_fast)
                    continue
            cleaned, _ = strip_biometrics(fr, set())
            out_acts.append(cleaned if isinstance(cleaned, dict) else {})
        return out_acts

    # M03 / R2-H01 / R4-H01: Scrub joint_names (list/mixed/str) and DynamicJointState interface_values keys in runtime_frames.
    def _scrub_runtime_obj(val: Any) -> Any:
        if isinstance(val, dict):
            return {
                (_scrub_string_pii(k)[0] if isinstance(k, str) else k): _scrub_runtime_obj(v)
                for k, v in val.items()
            }
        if isinstance(val, list):
            return [_scrub_runtime_obj(x) for x in val]
        return val

    if runtime_frames_out is not None:
        cleaned_rt_out: list[dict[str, Any]] = []
        for rt_fr in runtime_frames_out:
            jn_rt = rt_fr.get("joint_names")
            if isinstance(jn_rt, list):
                if all(isinstance(x, str) for x in jn_rt):
                    jtuple = tuple(jn_rt)
                    cached = _jn_scrub_cache.get(jtuple)
                    if cached is None:
                        tmp_fk: set[str] = set()
                        cleaned_jn, c_jn = strip_biometrics({"joint_names": jn_rt}, tmp_fk)
                        c_list = cleaned_jn.get("joint_names", jn_rt) if isinstance(cleaned_jn, dict) else jn_rt
                        jn_has_nf = any(
                            isinstance(x, str) and x.strip().lower() in _NONFINITE_TOKEN_STRINGS for x in c_list
                        )
                        cached = (c_list, c_jn, tuple(tmp_fk), jn_has_nf)
                        _jn_scrub_cache[jtuple] = cached
                    rt_fr["joint_names"] = list(cached[0])
                else:
                    cleaned_jn, _ = strip_biometrics({"joint_names": jn_rt}, set())
                    if isinstance(cleaned_jn, dict) and isinstance(cleaned_jn.get("joint_names"), list):
                        rt_fr["joint_names"] = cleaned_jn["joint_names"]
            elif isinstance(jn_rt, str):
                rt_fr["joint_names"] = _scrub_string_pii(jn_rt)[0]
            iv_rt = rt_fr.get("interface_values")
            if isinstance(iv_rt, dict):
                cleaned_iv, _ = strip_biometrics(iv_rt, set())
                if isinstance(cleaned_iv, dict):
                    rt_fr["interface_values"] = _scrub_runtime_obj(cleaned_iv)
            elif isinstance(iv_rt, list):
                cleaned_iv, _ = strip_biometrics({"interface_values": iv_rt}, set())
                if isinstance(cleaned_iv, dict) and "interface_values" in cleaned_iv:
                    rt_fr["interface_values"] = _scrub_runtime_obj(cleaned_iv["interface_values"])
            cleaned_rt_out.append(rt_fr)
        runtime_frames_out = cleaned_rt_out

    action_frames_out = _build_sanitized_action_frames(raw_action_snapshot) if include_action_frames else None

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
        channel_clock_regression_count=int(state.get("channel_clock_regressions", 0)),
        action_frames=action_frames_out,
        schema_decoded_custom_count=schema_decoded_custom_count,
        schema_decoded_topics=schema_decoded_topics,
        unhandled_message_count=unhandled_message_count,
    )
