"""Optional ctypes bridge to the zero-dependency Rust `worldflux_core` native library.

ABI version 3 guarantees:
- Returns `None` ONLY when the native library is unavailable (disabled, missing, or ABI mismatch).
- Raises `NativeInvalidInputError` for rejected inputs/arguments (`rc` in {1, 2}).
- Raises `NativeInternalError` for caught Rust panics or unexpected ABI failures (`rc` == 3).
- Validates buffer byte lengths and dimensions in Python AND Rust before any slice creation.
"""

from __future__ import annotations

import ctypes
from ctypes import (
    POINTER, Structure, byref, c_double, c_int32, c_int64, c_size_t, c_uint8, c_uint16,
    c_uint32, c_uint64, c_void_p,
)
import json
import math
import operator
import os
from pathlib import Path
import sys
from typing import Any

EXPECTED_ABI_VERSION = 3
FEAT_CDR_NF_FLAGS = 1 << 0

SCHEMA_UNKNOWN = 0
SCHEMA_JOINT_STATE = 1
SCHEMA_JOINT_TRAJECTORY = 2
SCHEMA_TWIST = 3
SCHEMA_TWIST_STAMPED = 4
SCHEMA_ODOMETRY = 5

WF_OK = 0
WF_ERR_INVALID_ARG = 1
WF_ERR_INVALID_INPUT = 2
WF_ERR_INTERNAL_PANIC = 3
_MAX_JSON_BYTES = 128 * 1024 * 1024
_MAX_SUMMARY_BYTES = 16 * 1024 * 1024
_SIZE_MAX = c_size_t(-1).value


class NativeInvalidInputError(ValueError):
    """Raised when the native core rejects malformed input or invalid arguments."""


class NativeInternalError(RuntimeError):
    """Raised when the native core encounters an internal panic or unexpected error."""


class _KinematicsStats(Structure):
    _fields_ = [
        ("nonfinite_count", c_uint64),
        ("max_step_l2", c_double),
        ("duplicate_pairs", c_uint64),
        ("stale_runs", c_uint64),
        ("valid_pairs", c_uint64),
        ("overflow_pairs", c_uint64),
    ]


def _candidate_lib_paths() -> list[Path]:
    paths: list[Path] = []
    env_lib = os.environ.get("WORLDFLUX_NATIVE_LIB", "").strip()
    if env_lib:
        paths.append(Path(env_lib))
    ext = ".dylib" if sys.platform == "darwin" else (".dll" if os.name == "nt" else ".so")
    lib_name = f"libworldflux_core{ext}" if os.name != "nt" else "worldflux_core.dll"
    here = Path(__file__).resolve().parent
    # Bundled location (wheel/local package) or sibling rust workspace build artifact.
    paths.append(here / lib_name)
    paths.append(here.parent.parent / "rust" / "worldflux_core" / "target" / "release" / lib_name)
    return paths


_LOAD_REASON: str = "uninitialized"
_LOADED_PATH: str | None = None
_LOADED_ABI_VERSION: int | None = None
_LOADED_FEATURES: int = 0


def _load_native_lib() -> ctypes.CDLL | None:
    global _LOAD_REASON, _LOADED_PATH, _LOADED_ABI_VERSION, _LOADED_FEATURES
    if os.environ.get("WORLDFLUX_DISABLE_NATIVE", "").strip() == "1":
        _LOAD_REASON = "disabled_by_env"
        _LOADED_PATH = None
        _LOADED_ABI_VERSION = None
        _LOADED_FEATURES = 0
        return None
    last_reason = "library_not_found"
    for cand in _candidate_lib_paths():
        try:
            # A bare filename passed to dlopen can search unrelated directories.
            cand = cand.absolute()
            if not cand.is_file():
                continue
            lib = ctypes.CDLL(str(cand))
            lib.wf_abi_version.argtypes = []
            lib.wf_abi_version.restype = c_uint32
            abi = int(lib.wf_abi_version())
            if abi != EXPECTED_ABI_VERSION:
                last_reason = f"abi_mismatch:expected={EXPECTED_ABI_VERSION},got={abi}"
                continue
            lib.wf_count_nonfinite_weights.argtypes = [c_int32, c_void_p, c_size_t]
            lib.wf_count_nonfinite_weights.restype = c_int64
            lib.wf_mcap_summary_json.argtypes = [c_void_p, c_size_t, POINTER(c_void_p), POINTER(c_size_t)]
            lib.wf_mcap_summary_json.restype = c_int32
            lib.wf_mcap_summary_file.argtypes = [c_void_p, c_size_t, POINTER(c_void_p), POINTER(c_size_t)]
            lib.wf_mcap_summary_file.restype = c_int32
            lib.wf_free_buffer.argtypes = [c_void_p, c_size_t]
            lib.wf_free_buffer.restype = None
            lib.wf_audit_kinematics_f64.argtypes = [
                c_void_p,
                c_size_t,
                c_size_t,
                c_size_t,
                c_double,
                POINTER(_KinematicsStats),
            ]
            lib.wf_audit_kinematics_f64.restype = c_int32
            lib.wf_sha256_bytes.argtypes = [c_void_p, c_size_t, POINTER(c_uint8)]
            lib.wf_sha256_bytes.restype = c_int32
            lib.wf_crc32_bytes.argtypes = [c_void_p, c_size_t, POINTER(c_uint32)]
            lib.wf_crc32_bytes.restype = c_int32
            lib.wf_lerobot_kinematics_json.argtypes = [
                c_void_p, c_size_t, c_size_t, c_size_t,        # actions, bytes, n_frames, dim
                c_void_p, c_size_t, c_size_t,                  # states, bytes, state_dim
                c_void_p, c_size_t,                            # has_state, len
                c_void_p, c_size_t,                            # orig_idx, len
                c_void_p, c_size_t,                            # episodes, len
                c_void_p, c_size_t,                            # frame_idx, len
                c_void_p, c_size_t,                            # has_frame_idx, len
                c_void_p, c_size_t,                            # timestamps, len
                c_void_p, c_size_t,                            # has_ts, len
                POINTER(c_uint32), c_size_t,                   # cont_idx, n_cont
                c_double, c_double,                            # action_unit_scale, lerobot_ts_scale
                POINTER(c_void_p), POINTER(c_size_t),
            ]
            lib.wf_lerobot_kinematics_json.restype = c_int32
            lib.wf_decode_cdr_joint_trajectory_json.argtypes = [
                c_void_p, c_size_t, POINTER(c_void_p), POINTER(c_size_t),
            ]
            lib.wf_decode_cdr_joint_trajectory_json.restype = c_int32
            lib.wf_decode_cdr_joint_state_json.argtypes = [
                c_void_p, c_size_t, POINTER(c_void_p), POINTER(c_size_t),
            ]
            lib.wf_decode_cdr_joint_state_json.restype = c_int32
            lib.wf_walk_mcap_chunk_ros2_json.argtypes = [
                c_void_p, c_size_t,
                POINTER(c_uint16), c_size_t,
                POINTER(c_uint8), c_size_t,
                c_int64,
                POINTER(c_void_p), POINTER(c_size_t),
            ]
            lib.wf_walk_mcap_chunk_ros2_json.restype = c_int32
            feat_fn = getattr(lib, "wf_abi_features", None)
            if feat_fn is not None:
                feat_fn.argtypes = []
                feat_fn.restype = c_uint64
                features = int(feat_fn())
            else:
                features = 0
            _LOAD_REASON = "ok"
            _LOADED_PATH = str(cand)
            _LOADED_ABI_VERSION = abi
            _LOADED_FEATURES = features
            return lib
        except (OSError, AttributeError, ValueError, TypeError, ctypes.ArgumentError) as exc:
            last_reason = f"load_error:{type(exc).__name__}:{exc}"
            continue
    _LOAD_REASON = last_reason
    _LOADED_PATH = None
    _LOADED_ABI_VERSION = None
    _LOADED_FEATURES = 0
    return None


_LIB: ctypes.CDLL | None = _load_native_lib()


def is_native_available() -> bool:
    return _LIB is not None


def has_cdr_nf_flags() -> bool:
    return _LIB is not None and bool(_LOADED_FEATURES & FEAT_CDR_NF_FLAGS)


def native_status() -> dict[str, Any]:
    return {
        "available": _LIB is not None,
        "reason": _LOAD_REASON,
        "path": _LOADED_PATH,
        "abi_version": _LOADED_ABI_VERSION,
        "expected_abi_version": EXPECTED_ABI_VERSION,
        "features": _LOADED_FEATURES,
    }


def _check_rc(rc: int, context: str) -> None:
    if rc == WF_OK:
        return
    if rc == WF_ERR_INVALID_ARG:
        raise NativeInvalidInputError(f"{context}: invalid native argument (rc=1)")
    if rc == WF_ERR_INVALID_INPUT:
        kind = "MCAP input" if "mcap" in context else "input"
        raise NativeInvalidInputError(f"{context}: malformed or rejected {kind} (rc=2)")
    if rc == WF_ERR_INTERNAL_PANIC:
        raise NativeInternalError(f"{context}: native core panicked (rc=3)")
    raise NativeInternalError(f"{context}: unexpected native return code {rc}")


def _reject_constant(value: str) -> None:
    raise ValueError(f"unexpected JSON constant {value}")


def _call_json(
    lib: ctypes.CDLL, context: str, *args: Any, restore_nf: bool = False
) -> dict[str, Any]:
    """Use the allocating library for cleanup, even if the optional backend changes."""
    out_ptr = c_void_p()
    out_len = c_size_t()
    function = getattr(lib, f"wf_{context}")
    try:
        rc = int(function(*args, byref(out_ptr), byref(out_len)))
        _check_rc(rc, context)
        if not out_ptr.value or not out_len.value:
            raise NativeInternalError(f"{context}: native library returned empty buffer")
        limit = _MAX_SUMMARY_BYTES if context.startswith("mcap_summary_") else _MAX_JSON_BYTES
        if out_len.value > limit or out_ptr.value > _SIZE_MAX - out_len.value:
            raise NativeInternalError(f"{context}: invalid native buffer range")
        payload = ctypes.string_at(out_ptr.value, out_len.value)
    finally:
        if out_ptr.value:
            lib.wf_free_buffer(out_ptr, out_len.value)

    # Release Rust's allocation before parsing, when Python objects also occupy memory.
    try:
        parsed = json.loads(
            payload.decode("utf-8"),
            parse_constant=_reject_constant,
            object_hook=_restore_tag if restore_nf else None,
        )
    except (ValueError, RecursionError) as exc:
        raise NativeInternalError(f"{context}: invalid native JSON") from exc
    if not isinstance(parsed, dict):
        raise NativeInternalError(f"{context}: native JSON output was not an object")
    return parsed


def _integer(value: int, name: str, low: int = 0, high: int = _SIZE_MAX) -> int:
    # ctypes silently truncates Python integers to the destination C width.
    if isinstance(value, bool) or not isinstance(value, int):
        raise NativeInvalidInputError(f"{name} must be an integer")
    value = operator.index(value)
    if not low <= value <= high:
        raise NativeInvalidInputError(f"{name} must be in [{low}, {high}]")
    return value


def _number(value: float, name: str) -> float:
    if isinstance(value, bool):
        raise NativeInvalidInputError(f"{name} must be a number")
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise NativeInvalidInputError(f"{name} must be a number") from exc


def _view(data: bytes | bytearray | memoryview) -> memoryview:
    try:
        return memoryview(data)
    except (TypeError, ValueError, BufferError) as exc:
        raise NativeInvalidInputError("expected a readable byte buffer") from exc


def _as_c_bytes(data: bytes | bytearray | memoryview) -> bytes:
    # Keep exact bytes zero-copy. Snapshot mutable, strided and subclass buffers
    # before ctypes releases the GIL. A subclass can also override __len__.
    return data if type(data) is bytes else _view(data).tobytes()


def count_nonfinite_weights(dtype: int, blob: bytes | bytearray | memoryview) -> int | None:
    lib = _LIB
    if lib is None:
        return None
    if not isinstance(dtype, int) or isinstance(dtype, bool):
        raise NativeInvalidInputError("dtype must be an integer")
    dtype = operator.index(dtype)
    if not -(1 << 31) <= dtype < (1 << 31):
        # Unknown ONNX dtypes count as zero, including those wider than int32.
        return 0
    raw = _as_c_bytes(blob)
    if not raw:
        return 0
    res = int(lib.wf_count_nonfinite_weights(dtype, raw, len(raw)))
    if res < 0:
        raise NativeInternalError(f"wf_count_nonfinite_weights failed (rc={res})")
    return res


def mcap_summary_json(raw_bytes: bytes) -> dict[str, Any] | None:
    lib = _LIB
    if lib is None:
        return None
    raw = _as_c_bytes(raw_bytes)
    return _call_json(lib, "mcap_summary_json", raw, len(raw))


def mcap_summary_file(path: str | Path) -> dict[str, Any] | None:
    lib = _LIB
    if lib is None:
        return None
    try:
        encoded = str.encode(os.fspath(path), "utf-8")
    except (TypeError, UnicodeError) as exc:
        raise NativeInvalidInputError("expected a UTF-8 file path") from exc
    return _call_json(lib, "mcap_summary_file", encoded, len(encoded))


def audit_kinematics_f64(
    flat_f64_bytes: bytes | bytearray | memoryview,
    n_frames: int,
    dim: int,
    stale_eps: float = 1e-6,
) -> dict[str, Any] | None:
    # Validate inputs strictly BEFORE checking _LIB availability so contract is uniform.
    n_frames = _integer(n_frames, "n_frames")
    dim = _integer(dim, "dim")
    eps = _number(stale_eps, "stale_eps")
    if math.isnan(eps) or eps < 0.0:
        raise NativeInvalidInputError("stale_eps must be non-negative and not NaN")

    mv = _view(flat_f64_bytes)
    expected_bytes = n_frames * dim * 8
    if mv.nbytes != expected_bytes:
        raise NativeInvalidInputError(
            f"flat_f64_bytes length {mv.nbytes} does not match n_frames*dim*8 ({expected_bytes})"
        )

    lib = _LIB
    if lib is None:
        return None
    if n_frames == 0 or dim == 0:
        return {
            "nonfinite_count": 0,
            "max_step_l2": 0.0,
            "duplicate_pairs": 0,
            "stale_runs": 0,
            "valid_pairs": 0,
            "overflow_pairs": 0,
        }

    raw = flat_f64_bytes if type(flat_f64_bytes) is bytes else mv.tobytes()
    out = _KinematicsStats()
    rc = int(
        lib.wf_audit_kinematics_f64(
            raw,
            len(raw),
            n_frames,
            dim,
            eps,
            byref(out),
        )
    )
    _check_rc(rc, "audit_kinematics_f64")
    return {
        "nonfinite_count": int(out.nonfinite_count),
        "max_step_l2": float(out.max_step_l2),
        "duplicate_pairs": int(out.duplicate_pairs),
        "stale_runs": int(out.stale_runs),
        "valid_pairs": int(out.valid_pairs),
        "overflow_pairs": int(out.overflow_pairs),
    }


def _restore_tag(obj: dict[str, Any]) -> Any:
    if len(obj) == 1 and "__nf" in obj:
        tag = obj["__nf"]
        if tag == "nan":
            return math.nan
        if tag == "inf":
            return math.inf
        if tag == "-inf":
            return -math.inf
    return obj


def _restore_nf(obj: Any) -> Any:
    if isinstance(obj, dict):
        return _restore_tag({k: _restore_nf(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_restore_nf(v) for v in obj]
    return obj


def sha256_bytes(data: bytes | bytearray | memoryview) -> bytes | None:
    lib = _LIB
    if lib is None:
        return None
    raw = _as_c_bytes(data)
    out = (c_uint8 * 32)()
    _check_rc(int(lib.wf_sha256_bytes(raw or None, len(raw), out)), "sha256_bytes")
    return bytes(out)


def crc32_bytes(data: bytes | bytearray | memoryview) -> int | None:
    lib = _LIB
    if lib is None:
        return None
    raw = _as_c_bytes(data)
    out = c_uint32()
    _check_rc(int(lib.wf_crc32_bytes(raw or None, len(raw), byref(out))), "crc32_bytes")
    return int(out.value)


def _buffer(data: bytes, expected: int, name: str) -> bytes:
    if type(data) is bytes:
        if len(data) != expected:
            raise NativeInvalidInputError(f"{name} length mismatch")
        return data
    mv = _view(data)
    if mv.nbytes != expected:
        raise NativeInvalidInputError(f"{name} length mismatch")
    return mv.tobytes()


def lerobot_kinematics_json(
    *,
    actions_bytes: bytes,
    n_frames: int,
    dim: int,
    states_bytes: bytes,
    state_dim: int,
    has_state: bytes,
    orig_idx_bytes: bytes,
    episodes_bytes: bytes,
    frame_idx_bytes: bytes,
    has_frame_idx: bytes,
    timestamps_bytes: bytes,
    has_ts: bytes,
    cont_idx: list[int],
    action_unit_scale: float,
    lerobot_ts_scale: float,
) -> dict[str, Any] | None:
    lib = _LIB
    if lib is None:
        return None
    n_frames = _integer(n_frames, "n_frames")
    dim = _integer(dim, "dim")
    state_dim = _integer(state_dim, "state_dim")
    action_unit_scale = _number(action_unit_scale, "action_unit_scale")
    lerobot_ts_scale = _number(lerobot_ts_scale, "lerobot_ts_scale")
    if not math.isfinite(action_unit_scale) or action_unit_scale <= 0.0:
        raise NativeInvalidInputError("action_unit_scale must be finite and > 0")
    if not math.isfinite(lerobot_ts_scale) or lerobot_ts_scale <= 0.0:
        raise NativeInvalidInputError("lerobot_ts_scale must be finite and > 0")

    actions = _buffer(actions_bytes, n_frames * dim * 8, "actions_bytes")
    states = _buffer(states_bytes, n_frames * state_dim * 8, "states_bytes")
    hs = _buffer(has_state, n_frames, "has_state")
    orig = _buffer(orig_idx_bytes, n_frames * 8, "orig_idx_bytes")
    episodes = _buffer(episodes_bytes, n_frames * 8, "episodes_bytes")
    frames = _buffer(frame_idx_bytes, n_frames * 8, "frame_idx_bytes")
    hfi = _buffer(has_frame_idx, n_frames, "has_frame_idx")
    timestamps = _buffer(timestamps_bytes, n_frames * 8, "timestamps_bytes")
    hts = _buffer(has_ts, n_frames, "has_ts")
    if not isinstance(cont_idx, (list, tuple)) or len(cont_idx) > dim:
        raise NativeInvalidInputError("invalid cont_idx length")
    indices = tuple(_integer(c, "cont_idx", 0, min(dim - 1, 0xFFFFFFFF)) for c in cont_idx)
    if len(indices) > dim or (dim and not indices):
        raise NativeInvalidInputError("invalid cont_idx length")
    # Use the length of the same immutable snapshot as the pointer.
    cont = (c_uint32 * len(indices))(*indices) if indices else None
    return _call_json(
        lib, "lerobot_kinematics_json",
        actions or None, len(actions), n_frames, dim,
        states or None, len(states), state_dim,
        hs or None, n_frames,
        orig or None, n_frames,
        episodes or None, n_frames,
        frames or None, n_frames,
        hfi or None, n_frames,
        timestamps or None, n_frames,
        hts or None, n_frames,
        cont, len(indices),
        action_unit_scale, lerobot_ts_scale,
        restore_nf=True,
    )


def decode_cdr_joint_trajectory_json(msg_bytes: bytes) -> dict[str, Any] | None:
    lib = _LIB
    if lib is None:
        return None
    raw = _as_c_bytes(msg_bytes)
    return _call_json(lib, "decode_cdr_joint_trajectory_json", raw or None, len(raw))


def decode_cdr_joint_state_json(msg_bytes: bytes) -> dict[str, Any] | None:
    lib = _LIB
    if lib is None:
        return None
    raw = _as_c_bytes(msg_bytes)
    return _call_json(lib, "decode_cdr_joint_state_json", raw or None, len(raw), restore_nf=True)


def walk_mcap_chunk_ros2_json(
    chunk_bytes: bytes,
    channel_schema_kinds: dict[int, int],
    *,
    max_messages: int = 0,
) -> dict[str, Any] | None:
    lib = _LIB
    if lib is None:
        return None
    max_messages = _integer(max_messages, "max_messages", -(1 << 63), (1 << 63) - 1)
    if not isinstance(channel_schema_kinds, dict) or len(channel_schema_kinds) > 65536:
        raise NativeInvalidInputError("invalid channel map")
    channels = tuple(channel_schema_kinds.items())
    n_ch = len(channels)
    if n_ch > 65536:
        raise NativeInvalidInputError("too many channel IDs")
    cids = (c_uint16 * n_ch)()
    kinds = (c_uint8 * n_ch)()
    for i, (cid, kind) in enumerate(channels):
        cids[i] = _integer(cid, "channel ID", 0, 65535)
        kinds[i] = _integer(kind, "schema kind", 0, 255)
    raw = _as_c_bytes(chunk_bytes)
    return _call_json(
        lib, "walk_mcap_chunk_ros2_json",
        raw or None, len(raw), cids, n_ch, kinds, n_ch, max_messages,
    )
