"""Optional ctypes bridge to the zero-dependency Rust `worldflux_core` native library.

ABI version 2 guarantees:
- Returns `None` ONLY when the native library is unavailable (disabled, missing, or ABI mismatch).
- Raises `NativeInvalidInputError` for rejected inputs/arguments (`rc` in {1, 2}).
- Raises `NativeInternalError` for caught Rust panics or unexpected ABI failures (`rc` == 3).
- Validates buffer byte lengths and dimensions in Python AND Rust before any slice creation.
"""

from __future__ import annotations

import ctypes
from ctypes import POINTER, Structure, byref, c_double, c_int32, c_int64, c_size_t, c_uint32, c_uint64, c_void_p
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

EXPECTED_ABI_VERSION = 2

WF_OK = 0
WF_ERR_INVALID_ARG = 1
WF_ERR_INVALID_INPUT = 2
WF_ERR_INTERNAL_PANIC = 3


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


def _load_native_lib() -> ctypes.CDLL | None:
    global _LOAD_REASON, _LOADED_PATH, _LOADED_ABI_VERSION
    if os.environ.get("WORLDFLUX_DISABLE_NATIVE", "").strip() == "1":
        _LOAD_REASON = "disabled_by_env"
        _LOADED_PATH = None
        _LOADED_ABI_VERSION = None
        return None
    saw_candidate = False
    last_reason = "library_not_found"
    for cand in _candidate_lib_paths():
        if not cand.is_file():
            continue
        saw_candidate = True
        try:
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
            _LOAD_REASON = "ok"
            _LOADED_PATH = str(cand)
            _LOADED_ABI_VERSION = abi
            return lib
        except (OSError, AttributeError) as exc:
            last_reason = f"load_error:{type(exc).__name__}:{exc}"
            continue
    _LOAD_REASON = last_reason if saw_candidate else "library_not_found"
    _LOADED_PATH = None
    _LOADED_ABI_VERSION = None
    return None


_LIB: ctypes.CDLL | None = _load_native_lib()


def is_native_available() -> bool:
    return _LIB is not None


def native_status() -> dict[str, Any]:
    return {
        "available": _LIB is not None,
        "reason": _LOAD_REASON,
        "path": _LOADED_PATH,
        "abi_version": _LOADED_ABI_VERSION,
        "expected_abi_version": EXPECTED_ABI_VERSION,
    }


def _check_json_rc(rc: int, out_ptr: c_void_p, out_len: c_size_t, context: str) -> dict[str, Any]:
    if rc == WF_OK:
        if not out_ptr.value or out_len.value == 0:
            raise NativeInternalError(f"{context}: native library returned empty buffer")
        try:
            payload = ctypes.string_at(out_ptr.value, out_len.value)
            parsed = json.loads(payload.decode("utf-8"))
        finally:
            _LIB.wf_free_buffer(out_ptr, out_len.value)  # type: ignore[union-attr]
        if not isinstance(parsed, dict):
            raise NativeInternalError(f"{context}: native JSON output was not an object")
        return parsed
    if out_ptr.value and out_len.value:
        _LIB.wf_free_buffer(out_ptr, out_len.value)  # type: ignore[union-attr]
    if rc == WF_ERR_INVALID_ARG:
        raise NativeInvalidInputError(f"{context}: invalid native argument (rc=1)")
    if rc == WF_ERR_INVALID_INPUT:
        raise NativeInvalidInputError(f"{context}: malformed or rejected MCAP input (rc=2)")
    if rc == WF_ERR_INTERNAL_PANIC:
        raise NativeInternalError(f"{context}: native core panicked (rc=3)")
    raise NativeInternalError(f"{context}: unexpected native return code {rc}")


def count_nonfinite_weights(dtype: int, blob: bytes | bytearray | memoryview) -> int | None:
    if _LIB is None:
        return None
    mv = memoryview(blob)
    if mv.nbytes == 0:
        return 0
    if mv.c_contiguous and isinstance(blob, bytes):
        buf: Any = blob
        blen = len(blob)
    else:
        raw_bytes = mv.tobytes()
        buf = raw_bytes
        blen = len(raw_bytes)
    res = int(_LIB.wf_count_nonfinite_weights(int(dtype), buf, blen))
    if res < 0:
        raise NativeInternalError(f"wf_count_nonfinite_weights failed (rc={res})")
    return res


def mcap_summary_json(raw_bytes: bytes) -> dict[str, Any] | None:
    if _LIB is None:
        return None
    out_ptr = c_void_p()
    out_len = c_size_t(0)
    rc = int(_LIB.wf_mcap_summary_json(raw_bytes, len(raw_bytes), byref(out_ptr), byref(out_len)))
    return _check_json_rc(rc, out_ptr, out_len, "mcap_summary_json")


def mcap_summary_file(path: str | Path) -> dict[str, Any] | None:
    if _LIB is None:
        return None
    encoded = os.fspath(path).encode("utf-8")
    out_ptr = c_void_p()
    out_len = c_size_t(0)
    rc = int(_LIB.wf_mcap_summary_file(encoded, len(encoded), byref(out_ptr), byref(out_len)))
    return _check_json_rc(rc, out_ptr, out_len, "mcap_summary_file")


def audit_kinematics_f64(
    flat_f64_bytes: bytes | bytearray | memoryview,
    n_frames: int,
    dim: int,
    stale_eps: float = 1e-6,
) -> dict[str, Any] | None:
    # Validate inputs strictly BEFORE checking _LIB availability so contract is uniform.
    if isinstance(n_frames, bool) or not isinstance(n_frames, int) or n_frames < 0:
        raise NativeInvalidInputError("n_frames must be a non-negative integer")
    if isinstance(dim, bool) or not isinstance(dim, int) or dim < 0:
        raise NativeInvalidInputError("dim must be a non-negative integer")
    if isinstance(stale_eps, bool):
        raise NativeInvalidInputError("stale_eps must be a non-negative number")
    eps = float(stale_eps)
    if math.isnan(eps) or eps < 0.0:
        raise NativeInvalidInputError("stale_eps must be non-negative and not NaN")

    mv = memoryview(flat_f64_bytes)
    expected_bytes = n_frames * dim * 8
    if mv.nbytes != expected_bytes:
        raise NativeInvalidInputError(
            f"flat_f64_bytes length {mv.nbytes} does not match n_frames*dim*8 ({expected_bytes})"
        )

    if _LIB is None:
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

    raw = flat_f64_bytes if (isinstance(flat_f64_bytes, bytes) and mv.c_contiguous) else mv.tobytes()
    out = _KinematicsStats()
    rc = int(
        _LIB.wf_audit_kinematics_f64(
            raw,
            len(raw),
            n_frames,
            dim,
            eps,
            byref(out),
        )
    )
    if rc == WF_ERR_INVALID_ARG:
        raise NativeInvalidInputError("audit_kinematics_f64: invalid native argument (rc=1)")
    if rc == WF_ERR_INTERNAL_PANIC:
        raise NativeInternalError("audit_kinematics_f64: native core panicked (rc=3)")
    if rc != WF_OK:
        raise NativeInternalError(f"audit_kinematics_f64: unexpected return code {rc}")
    return {
        "nonfinite_count": int(out.nonfinite_count),
        "max_step_l2": float(out.max_step_l2),
        "duplicate_pairs": int(out.duplicate_pairs),
        "stale_runs": int(out.stale_runs),
        "valid_pairs": int(out.valid_pairs),
        "overflow_pairs": int(out.overflow_pairs),
    }
