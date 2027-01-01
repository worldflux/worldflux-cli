"""Structured CLI error formatting, exit codes, and zero-crash output shielding."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from typing import Sequence

from ._native import NativeInternalError, NativeInvalidInputError  # noqa: F401
from .mcap_parser import UnsupportedCompressionError, UnsupportedMessageEncodingError  # noqa: F401
from .redaction import scrub_text

def _safe_exc_str(exc: BaseException) -> str:
    """Safely stringify an exception without raising secondary errors (e.g. int-str digit limit)."""
    try:
        detail = str(exc).strip() or type(exc).__name__
        # Paths and decoder diagnostics can contain credentials, terminal
        # escapes or extra lines that would masquerade as CI output.
        safe = scrub_text(detail)[0]
        return "".join(c if c.isprintable() else " " for c in safe)
    except Exception:
        return f"<{type(exc).__name__}: unformattable message>"


def _format_cli_error(exc: Exception, *, supports_force: bool = False) -> str:
    """Render concise, actionable CLI error hints without exposing raw tracebacks by default."""
    msg = _safe_exc_str(exc)
    lower = msg.lower()
    if isinstance(exc, FileNotFoundError):
        return f"wflux error: {msg}\nHint: check the file path or run `wflux quickstart --demo` to scaffold sample logs."
    if isinstance(exc, FileExistsError):
        if supports_force:
            return f"wflux error: {msg}\nHint: pass `--force` to overwrite existing files."
        return f"wflux error: {msg}\nHint: choose a different output path or remove the existing file first."
    from .mcap_parser import MissingCodecDependencyError

    if isinstance(exc, MissingCodecDependencyError):
        if "zstd" in lower:
            return f"wflux error: {msg}\nHint: install Zstandard support via `pip install 'worldflux-cli[zstd]'` (or `[all]`)."
        if "lz4" in lower:
            return f"wflux error: {msg}\nHint: install LZ4 support via `pip install 'worldflux-cli[lz4]'` (or `[all]`)."
    if isinstance(exc, UnsupportedCompressionError):
        return f"wflux error: {msg}\nHint: re-export the MCAP using an uncompressed, zlib, zstd, or lz4 chunk codec."
    if isinstance(exc, UnsupportedMessageEncodingError):
        fmt = getattr(exc, "file_format", "").lower()
        if ".db3" in fmt or "sqlite" in fmt:
            return (
                f"wflux error: {msg}\n"
                "Hint: inspect topics/serialization in this ROS 2 .db3 bag with `ros2 bag info` "
                "and re-export supported kinematic topics (/odom, /scan, /imu, /joint_states, /cmd_vel) if needed."
            )
        if ".bag" in fmt or "ros 1" in fmt:
            return (
                f"wflux error: {msg}\n"
                "Hint: inspect topics in this ROS 1 .bag with `rosbag info` "
                "and filter to supported kinematic topics (/odom, /scan, /imu, /joint_states, /cmd_vel) before running wflux."
            )
        return (
            f"wflux error: {msg}\n"
            "Hint: pre-filter unsupported schemas (such as PointCloud2 or custom CDR messages) "
            "before running wflux, e.g.:\n"
            "  mcap filter in.mcap -o out.mcap -y /odom -y /scan -y /imu -y /joint_states"
        )
    if "mcap" in lower and ("crc32" in lower or "trailer magic" in lower or "truncated" in lower):
        return (
            f"wflux error: {msg}\n"
            "Hint: keep the original recording, check the transfer or recorder, "
            "and re-export a complete MCAP before retrying."
        )
    if "mcap" in lower and ("zip-bomb" in lower or "quota" in lower or "decompression failed" in lower or "trailing unconsumed" in lower):
        return (
            f"wflux error: {msg}\n"
            "Hint: the compressed chunk is corrupt or exceeds the decompression safety quota; inspect the recording rather than reinstalling codecs."
        )
    if "unsupported output extension" in lower:
        return (
            f"wflux error: {msg}\n"
            "Hint: supported sanitize output extensions are `.jsonl`, `.json`, and `.mcap`."
        )
    if "files found for batch audit" in lower or "no supported rollout files" in lower:
        return (
            f"wflux error: {msg}\n"
            "Hint: verify the directory contains regular supported rollout files (symlinks are skipped by default for safety)."
        )
    if "symlink" in lower:
        return (
            f"wflux error: {msg}\n"
            "Hint: symlinks are skipped by default for safety; copy the files or pass non-symlink paths."
        )
    if ("pyarrow" in lower or "parquet" in lower) and (
        "no module named" in lower or "pip install" in lower
    ) and importlib.util.find_spec("pyarrow") is None:
        return f"wflux error: {msg}\nHint: install Parquet support via `pip install 'worldflux-cli[parquet]'` (or `[all]`)."
    if "unsupported schema" in lower or "pointcloud2" in lower:
        return (
            f"wflux error: {msg}\n"
            "Hint: pre-filter unsupported schemas (such as PointCloud2 or custom CDR messages) "
            "before running wflux, e.g.:\n"
            "  mcap filter in.mcap -o out.mcap -y /odom -y /scan -y /imu -y /joint_states"
        )
    if "non-kinematic" in lower or "undecoded" in lower:
        return (
            f"wflux error: {msg}\n"
            "Hint: pass `--ignore-non-kinematic` for recognized auxiliary topics "
            "(TF, /rosout, /clock, diagnostics, camera info/images), or pre-filter unsupported schemas "
            "with `mcap filter`."
        )
    if "unknown policy key" in lower or "toml" in lower:
        return f"wflux error: {msg}\nHint: run `wflux init-policy --out worldflux.toml` to generate a schema-valid policy file."
    return f"wflux error: {msg}\nHint: set `WORLDFLUX_DEBUG=1` to view the full traceback."


def _resolve_error_exit_code() -> int:
    """Resolve optional WORLDFLUX_ERROR_EXIT_CODE (1..125); defaults to 2 for compatibility."""
    raw = os.environ.get("WORLDFLUX_ERROR_EXIT_CODE", "").strip()
    if not raw:
        return 2
    try:
        code = int(raw)
    except ValueError:
        print(
            f"wflux warning: ignoring invalid WORLDFLUX_ERROR_EXIT_CODE={raw!r}; defaulting to 2.",
            file=sys.stderr,
        )
        return 2
    if 1 <= code <= 125:
        return code
    print(
        f"wflux warning: WORLDFLUX_ERROR_EXIT_CODE={code} outside 1..125; defaulting to 2.",
        file=sys.stderr,
    )
    return 2


def _argv_wants_json(argv: Sequence[str] | None) -> bool:
    tokens = list(argv) if argv is not None else sys.argv[1:]
    selected = None
    json_flag = False
    for i, tok in enumerate(tokens):
        if tok == "--":
            break
        if tok.startswith("--format="):
            selected = tok.partition("=")[2]
        elif tok == "--format" and i + 1 < len(tokens):
            selected = tokens[i + 1]
        if tok == "--json":
            # Only treat bare --json as stdout JSON when not followed by a filename-like arg
            if i + 1 >= len(tokens) or tokens[i + 1].startswith("-"):
                json_flag = True
    if selected is not None:
        return selected == "json"
    return json_flag or bool(tokens and tokens[0] == "summary")


def _emit_shielded_error(exc: BaseException, *, argv: Sequence[str] | None, supports_force: bool) -> int:

    is_expected = (
        isinstance(exc, (FileNotFoundError, FileExistsError, ValueError, RuntimeError, OSError))
        and not isinstance(exc, (RecursionError, UnicodeError, NativeInternalError))
    )
    msg = _format_cli_error(exc, supports_force=supports_force)
    safe_detail = _safe_exc_str(exc)
    if isinstance(exc, MemoryError):
        msg = "Input exceeds available memory. Retry with a smaller slice or stream chunks with `wflux batch`."
    elif isinstance(exc, RecursionError):
        msg = "Input nesting depth exceeded safe limits. Flatten the JSON/XML structure and retry."
    elif isinstance(exc, UnicodeError):
        msg = f"Input contains invalid text encoding: {safe_detail}. Re-encode as UTF-8 or pass binary container format."
    elif not is_expected:
        msg = f"Unexpected internal error ({type(exc).__name__}): {safe_detail}. Re-run with WORLDFLUX_DEBUG=1 for diagnostics."
    rc = _resolve_error_exit_code()
    # Keep expected validation/IO errors on stderr so stdout stays strictly reserved for command results.
    # For unexpected crashes in --format json mode, emit structured JSON on stdout (no raw traceback).
    if not is_expected and _argv_wants_json(argv):
        print(json.dumps({"ok": False, "status": "ERROR", "exit_code": rc, "error": msg, "error_type": type(exc).__name__}))
    else:
        print(msg, file=sys.stderr)
    return rc


