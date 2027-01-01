"""Shared local report destinations, atomic publication and replay commands."""

from __future__ import annotations

import argparse
import errno
import os
from pathlib import Path
import re
import shlex
import stat
import tempfile
import time
from typing import Sequence

from .evaluator import POLICY_PROFILES, SafetyPolicy


def _safe_sh_quote(val: str) -> str:
    return shlex.quote(str(val).replace("\r", " ").replace("\n", " "))


def _markdown_command(command: str) -> str:
    """Keep quoted filenames intact in a code span, even when they contain backticks."""
    marker = "`" * (1 + max((len(value) for value in re.findall(r"`+", command)), default=0))
    return f"{marker}{command}{marker}"


def _build_verify_cmd(
    file_name: str,
    receipt_sha256: str,
    policy: SafetyPolicy,
    *,
    policy_path: Path | None = None,
    perturbations: Sequence[str] | None = None,
    ignore_non_kinematic: bool = False,
) -> str:
    source = f"./{file_name}" if file_name.startswith("-") else file_name
    parts = [f"worldflux verify {_safe_sh_quote(source)} --receipt {receipt_sha256}"]
    if policy_path is not None:
        # A shared report should not disclose the operator's absolute home path.
        name = policy_path.name if policy_path.is_absolute() or ".." in policy_path.parts else str(policy_path)
        parts.append(f"--policy {_safe_sh_quote('./' + name if name.startswith('-') else name)}")
    elif POLICY_PROFILES.get(policy.name) != policy:
        parts.append("--policy worldflux.toml")
    elif policy.name != "iso15066":
        parts.append(f"--profile {_safe_sh_quote(policy.name)}")
    clean_perturbs = [str(p).strip() for p in (perturbations or ()) if str(p).strip()]
    if clean_perturbs:
        parts.append(f"--perturb {_safe_sh_quote(','.join(clean_perturbs))}")
    if ignore_non_kinematic:
        parts.append("--ignore-non-kinematic")
    return " ".join(parts)


_STANDARD_STREAMS = {Path("/dev/stdout"): 1, Path("/dev/stderr"): 2} if os.name == "posix" else {}


def _destination_stat(path: Path) -> os.stat_result | None:
    # On macOS stat("/dev/fd/N") describes the device node, not the redirected file.
    if path in _STANDARD_STREAMS:
        return os.fstat(_STANDARD_STREAMS[path])
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if stat.S_ISLNK(info.st_mode):
        raise ValueError(f"Refusing symlink report destination: {path}")
    return info


def _same_file(target: Path, source: Path) -> bool:
    if target in _STANDARD_STREAMS or source in _STANDARD_STREAMS:
        return os.path.samestat(
            os.fstat(_STANDARD_STREAMS[target]) if target in _STANDARD_STREAMS else target.stat(),
            os.fstat(_STANDARD_STREAMS[source]) if source in _STANDARD_STREAMS else source.stat(),
        )
    return target.samefile(source)


def _guard_report_destinations(args: argparse.Namespace, extra_outputs: Sequence[Path] = ()) -> None:
    """Protect source recordings, sidecars and policies from report path aliases."""
    outputs = [
        path for key in ("out", "json", "report", "html", "sarif", "junit", "csv", "export_repro", "export_fixes")
        if isinstance(path := getattr(args, key, None), Path)
    ]
    outputs.extend(extra_outputs)
    if not outputs:
        return
    source_args = ("input", "baseline", "candidate", "policy", "policy_base", "policy_cand",
                   "baseline_meta", "candidate_meta", "input_contract", "manifest", "requirements", "previous",
                   "source", "target", "contract", "acceptance", "urdf", "baseline_onnx", "candidate_onnx")
    inputs = [value for name in source_args if isinstance(value := getattr(args, name, None), Path)]
    if not getattr(args, "policy", None) and not getattr(args, "profile", None):
        local_policy = Path.cwd() / "worldflux.toml"
        if local_policy.is_file():
            inputs.append(local_policy)
    for path in getattr(args, "inputs", []):
        if path.is_dir():
            if any(target.exists() for target in outputs):
                inputs.extend(item for item in path.iterdir() if item.is_file()
                              and item.suffix.lower() in {".mcap", ".db3", ".bag", ".parquet", ".json", ".jsonl", ".csv"})
        else:
            inputs.append(path)
    for name in ("baseline", "candidate", "input"):
        path = getattr(args, name, None)
        if isinstance(path, Path):
            inputs.extend((Path(f"{path}.meta.json"), path.with_suffix(".meta.json")))
    for target in outputs:
        info = _destination_stat(target)
        resolved = target.resolve()
        if any(resolved == path.resolve() or (
            info is not None and path.exists() and _same_file(target, path)
        ) for path in inputs):
            raise ValueError("Inputs and report destinations must be different files.")
        inputs.append(target)


def _atomic_write_text(
    path: Path,
    content: str,
    *,
    encoding: str = "utf-8",
    newline: str | None = None,
) -> None:
    """Publish regular files atomically and stream to explicitly selected sinks."""
    info = _destination_stat(path)
    if path in _STANDARD_STREAMS:
        with open(_STANDARD_STREAMS[path], "w", encoding=encoding, newline=newline, closefd=False) as stream:
            stream.write(content)
        return
    if info is not None and stat.S_ISDIR(info.st_mode):
        raise IsADirectoryError(f"Destination path is a directory, expected a file path: {path}")
    if (os.name == "nt" and path == Path(os.devnull)) or (
        info is not None and (stat.S_ISCHR(info.st_mode) or stat.S_ISFIFO(info.st_mode))
    ):
        # Do not create or truncate a file if the sink changes before open.
        fd = os.open(path, os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0))
        with os.fdopen(fd, "w", encoding=encoding, newline=newline) as stream:
            actual = os.fstat(fd)
            if not (stat.S_ISCHR(actual.st_mode) or stat.S_ISFIFO(actual.st_mode)):
                raise ValueError("Report sink changed before opening.")
            stream.write(content)
        return
    if info is not None and not stat.S_ISREG(info.st_mode):
        raise ValueError("Unsupported report destination.")

    path.parent.mkdir(parents=True, exist_ok=True)
    # The private directory protects partial contents. Exclusive creation applies
    # the process umask without reading or temporarily changing global state.
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        tmp_path = Path(directory) / "artifact"
        with tmp_path.open("x", encoding=encoding, newline=newline) as fh:
            fh.write(content)
            fh.flush()
            if info is not None:
                tmp_path.chmod(stat.S_IMODE(info.st_mode))
            os.fsync(fh.fileno())
        for attempt in range(3):
            try:
                os.replace(tmp_path, path)
                break
            except PermissionError:
                if attempt == 2:
                    raise
                time.sleep(0.02 * (attempt + 1))
            except OSError as exc:
                if exc.errno == errno.EXDEV:
                    raise OSError(
                        errno.EXDEV,
                        f"Atomic replace crossed filesystem boundaries for '{path}'; "
                        "place destination on a single filesystem volume (existing file kept intact).",
                    ) from exc
                raise
