"""Stdlib-only documentation truth verification harness and shared helpers.

Extracts ground truth from pyproject.toml, LICENSE, mcap_parser.py, live
argparse definitions, and tests/conftest.py, failing closed (exit 1) on drift.
Shared helpers are imported directly by worldflux-data/scripts/verify_doc_truth_harness.py.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import hashlib
import html
import io
import json
import os
import re
import shlex
import subprocess
import sys
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Sequence

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.9/3.10 compatibility
    tomllib = None  # type: ignore[assignment]

PKG_ROOT = Path(__file__).resolve().parents[1]
SHELL_BREAK_TOKENS = {"|", "||", "&&", ";", ">", ">>", "<", "2>&1", "1>&2", "\\"}
SKIP_DIR_PARTS = {".git", ".venv", "__pycache__", ".pytest_cache", "node_modules", ".next", "dist", "build", "target", "outputs", "verification"}

BANNED_OVERCLAIM_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("no false green claim", re.compile(r"\bno\s+false\s+greens?\b", re.IGNORECASE)),
    ("zero false green claim", re.compile(r"\bzero\s+false\s+greens?\b", re.IGNORECASE)),
    (
        "guaranteed safety/certification claim",
        re.compile(r"\bguarantees?\s+(?:full\s+)?(?:safety|compliance|certification)\b", re.IGNORECASE),
    ),
    (
        "100% safe/bug-free claim",
        re.compile(r"\b100%\s+(?:safe|guaranteed|bug[- ]free)\b", re.IGNORECASE),
    ),
    (
        "synthetic timestamps misstatement",
        re.compile(r"(?<!_)\bsynthetic\s+timestamps?\b", re.IGNORECASE),
    ),
    (
        "unverified ISO certification claim",
        re.compile(r"\bISO\s+\d+(?:[-/]\d+)?\s+certified\b", re.IGNORECASE),
    ),
    (
        "unverified ISO certification claim (certified to)",
        re.compile(r"\bcertified\s+(?:to|under|for|against)\s+ISO\s+\d+", re.IGNORECASE),
    ),
)

RAW_LOG_EMAIL_RE = re.compile(
    r"(?<!don't )(?<!do not )(?<!never )"
    r"(?:email|send|attach)\s+(?:us\s+)?(?:your\s+|a\s+)?raw\s+"
    r"(?:\.mcap|\.bag|\.db3|rosbag)",
    re.IGNORECASE,
)

WORD_TO_INT = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
}
INT_TO_WORD = {v: k for k, v in WORD_TO_INT.items()}
_WORD_NUM_ALT = "|".join(WORD_TO_INT.keys())

CDR_COUNT_CLAIM_RE = re.compile(
    rf"(?<!ROS\s)(?<!ROS)(?:\\?`(\d+)\\?`|\b(\d+|{_WORD_NUM_ALT})\b)\s+(?:(?:standard|std|built-in|supported|native|ROS\s*2)\s+){{0,2}}CDR\s+schemas?\b|"
    r"(\d+)\s*(?:種類|種|個)(?:の)?\s*(?:(?:標準|基本)(?:の)?\s*)?(?:ROS\s*2\s*)?CDR\s*スキーマ|"
    r"(?:(?:標準|基本)(?:の)?\s*)?(?:ROS\s*2\s*)?CDR\s*スキーマ(?:は|が|数(?:は|が)?|[:：])\s*`?(\d+)`?\s*(?:種類|種|個)",
    re.IGNORECASE,
)

RAW_LIMIT_RE = re.compile(r"`?(\d+)\s*(MiB|GiB)`?\s+raw\s+input", re.IGNORECASE)
_RAW_INPUT_UP_TO_RE = re.compile(r"\binput\s+files?\s+up\s+to\s+`?(\d+)\s*(MiB|GiB)`?", re.IGNORECASE)
UNCOMP_LIMIT_RE = re.compile(
    r"`?(\d+)\s*MiB`?\s+uncompressed(?:\s+(?:MCAP|quota|total|limit)|/file)\b",
    re.IGNORECASE,
)
CHUNK_LIMIT_RE = re.compile(
    r"`?(\d+)\s*MiB`?\s*(?:/\s*chunk|per\s+chunk|(?:の\s*)?chunk\b(?!s\b)(?:\s+(?:limit|cap|size|quota))?)",
    re.IGNORECASE,
)
FRAMES_QUOTA_RE = re.compile(r"chunk,\s*`?(\d[\d,]*)(k?)`?\s+frames", re.IGNORECASE)
VERSION_TOKEN_RE = re.compile(r"^v?\d+\.\d+\.\d+$")

DOC_TRUTH_IGNORE_RULES = frozenset(
    {"all", "version", "license", "cdr", "limits", "exit", "python", "overclaim", "command"}
)
_IGNORE_HTML_RE = re.compile(r"<!--\s*doc-truth-ignore(?:\[([^\]]*)\])?\s*(?::\s*(.*?))?\s*-->")
_IGNORE_LINE_RE = re.compile(r"(?:^|\s)(?:#|//)\s*doc-truth-ignore(?:\[([^\]]*)\])?\s*(?::\s*(.*?))?\s*$")
_REASON_CHAR_RE = re.compile(r"[A-Za-z0-9\u3040-\u30ff\u4e00-\u9fff]")


def parse_ignore_directives(text: str) -> tuple[dict[int, set[str]], list[tuple[int, str]]]:
    """Parse reason-required doc-truth-ignore directives, returning (line->rules, errors)."""
    if "doc-truth-ignore" not in text:
        return {}, []
    ignore_map: dict[int, set[str]] = {}
    errors: list[tuple[int, str]] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        if "doc-truth-ignore" not in line:
            continue
        scan_line = re.sub(r"`[^`\n]*`", lambda bm: " " * len(bm.group(0)), line)
        match = _IGNORE_HTML_RE.search(scan_line) or _IGNORE_LINE_RE.search(scan_line)
        if match is None:
            continue
        raw_rules, raw_reason = match.group(1), match.group(2)
        if raw_rules is None:
            rules = {"all"}
        else:
            parsed_rules = {r.strip().lower() for r in raw_rules.split(",") if r.strip()}
            unknown = sorted(parsed_rules - DOC_TRUTH_IGNORE_RULES)
            if not parsed_rules or unknown:
                errors.append(
                    (
                        lineno,
                        f"invalid doc-truth-ignore rule {raw_rules!r} "
                        f"(allowed: {sorted(DOC_TRUTH_IGNORE_RULES)})",
                    )
                )
                continue
            rules = parsed_rules
        reason = (raw_reason or "").strip()
        non_ws = re.sub(r"\s+", "", reason)
        cjk_chars = len(re.findall(r"[\u3040-\u30ff\u4e00-\u9fff]", reason))
        if (
            len(non_ws) < 8
            or len(_REASON_CHAR_RE.findall(reason)) < 3
            or len(set(non_ws.lower())) < 4
            or (len(reason.split()) < 2 and cjk_chars < 4)
        ):
            errors.append(
                (
                    lineno,
                    "doc-truth-ignore requires a descriptive reason "
                    "(>= 8 chars, >= 2 words or >= 4 CJK chars, not repeated chars)",
                )
            )
            continue
        is_standalone = not line[: match.start()].strip() and not line[match.end() :].strip()
        target_line = lineno + 1 if is_standalone else lineno
        ignore_map.setdefault(target_line, set()).update(rules)
    return ignore_map, errors


def _is_line_ignored(ignore_map: dict[int, set[str]], lineno: int, rule: str) -> bool:
    if not ignore_map:
        return False
    rules = ignore_map.get(lineno)
    return bool(rules and ("all" in rules or rule in rules))


def check_ignore_directives(label: str, text: str) -> list[str]:
    """Validate that every doc-truth-ignore comment specifies valid rule(s) and an explicit reason."""
    _, errs = parse_ignore_directives(text)
    return [f"{label}:{ln}: {msg}" for ln, msg in errs]


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def clean_git_env() -> dict[str, str]:
    """Return environment stripped of caller GIT_* variables for safe cross-repo git -C calls."""
    strip = {
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_COMMON_DIR",
    }
    return {k: v for k, v in os.environ.items() if k not in strip}


def current_git_branch(repo_dir: Path) -> str | None:
    """Return the current branch name of repo_dir, or None if detached/unavailable."""
    if not (repo_dir / ".git").exists():
        return None
    try:
        bp = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True,
            text=True,
            env=clean_git_env(),
            check=False,
        )
    except OSError:
        return None
    if bp.returncode == 0 and bp.stdout.strip() not in ("", "HEAD"):
        return bp.stdout.strip()
    return None


def resolve_siblings_parent(root: Path, explicit_parent: Path | None = None) -> Path:
    """Resolve sibling repository parent dir, supporting linked git worktrees via --git-common-dir."""
    if explicit_parent is not None:
        return explicit_parent
    direct = root.parent
    known_repos = ("worldflux-cli", "worldflux-data", "safety-gate-action")
    other_names = tuple(name for name in known_repos if name != root.name)
    if any((direct / name).is_dir() for name in other_names):
        return direct
    if (root / ".git").exists():
        try:
            proc = subprocess.run(
                ["git", "-C", str(root), "rev-parse", "--git-common-dir"],
                capture_output=True,
                text=True,
                env=clean_git_env(),
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                raw = Path(proc.stdout.strip())
                common = raw if raw.is_absolute() else (root / raw).resolve()
                main_parent = common.parent.parent
                if main_parent.is_dir() and any((main_parent / name).is_dir() for name in other_names):
                    return main_parent
        except OSError:
            pass
    return direct


def resolve_sibling_git_ref(repo_dir: Path, *, preferred_branch: str | None = None) -> str:
    """Resolve a stable branch ref for sibling parity so a sibling WIP branch does not block pushes."""
    env = clean_git_env()
    candidates: list[str] = []
    if preferred_branch and preferred_branch != "HEAD":
        candidates.append(f"refs/heads/{preferred_branch}")
    candidates.extend(("refs/heads/main", "refs/heads/master", "refs/remotes/origin/HEAD"))
    for ref in candidates:
        probe = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        if probe.returncode == 0 and probe.stdout.strip():
            return ref
    return "HEAD"


def export_git_head_subset(
    repo_dir: Path,
    paths: Sequence[str],
    dest_dir: Path,
    *,
    preferred_branch: str | None = None,
) -> bool:
    """Export requested paths from repo_dir's resolved stable branch (or HEAD) into dest_dir."""
    if not (repo_dir / ".git").exists():
        return False
    env = clean_git_env()
    ref = resolve_sibling_git_ref(repo_dir, preferred_branch=preferred_branch)
    existing: list[str] = []
    for rel in paths:
        probe = subprocess.run(
            ["git", "-C", str(repo_dir), "cat-file", "-e", f"{ref}:{rel}"],
            capture_output=True,
            env=env,
            check=False,
        )
        if probe.returncode == 0:
            existing.append(rel)
    if not existing:
        return False
    proc = subprocess.run(
        ["git", "-C", str(repo_dir), "archive", ref, "--", *existing],
        capture_output=True,
        env=env,
        check=False,
    )
    if proc.returncode != 0:
        return False
    dest_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(proc.stdout), mode="r:") as tf:
        for member in tf.getmembers():
            if member.name.startswith("/") or ".." in Path(member.name).parts:
                raise ValueError(f"Unsafe archive entry path: {member.name}")
        tf.extractall(dest_dir)
    return True


def parse_min_python(pyproject_path: Path) -> tuple[int, int]:
    """Extract requires-python minimum (major, minor) tuple from pyproject.toml."""
    raw = read_text(pyproject_path)
    spec = ""
    if tomllib is not None:
        spec = str(tomllib.loads(raw).get("project", {}).get("requires-python", ""))
    else:
        m = re.search(r'^requires-python\s*=\s*"([^"]+)"', raw, re.MULTILINE)
        spec = m.group(1) if m else ""
    vm = re.search(r">=\s*(\d+)\.(\d+)", spec)
    if not vm:
        raise ValueError(f"requires-python >=X.Y not found in {pyproject_path}")
    return (int(vm.group(1)), int(vm.group(2)))


def extract_license_change_date(lic_text: str) -> str:
    match = re.search(r"Change Date:\s*(\d{4}-\d{2}-\d{2})", lic_text)
    if not match:
        raise ValueError("Change Date not found in LICENSE")
    return match.group(1)


def parse_version(pyproject_path: Path) -> str:
    raw = read_text(pyproject_path)
    if tomllib is not None:
        return str(tomllib.loads(raw)["project"]["version"])
    match = re.search(r'^version\s*=\s*"([^"]+)"', raw, re.MULTILINE)
    if not match:
        raise ValueError(f"version not found in {pyproject_path}")
    return match.group(1)


def extract_cdr_schemas(mcap_parser_path: Path) -> list[str]:
    text = read_text(mcap_parser_path)
    fn_match = re.search(r"def _decode_ros2_cdr\(.*?(?=\ndef |\Z)", text, re.DOTALL)
    if not fn_match:
        raise ValueError(f"_decode_ros2_cdr not found in {mcap_parser_path}")
    body = fn_match.group(0)
    schemas: list[str] = []
    for group in re.findall(r"schema in \(([^)]+)\)", body):
        items = re.findall(r'"([^"]+)"', group)
        if items:
            schemas.append(items[0])
    known_short = {s.rsplit("/", 1)[-1] for s in schemas}
    for eq_val in re.findall(r"""\bschema\s*==\s*["']([^"']+)["']""", body):
        if "/msg/" in eq_val or eq_val.rsplit("/", 1)[-1] not in known_short:
            schemas.append(eq_val)
            known_short.add(eq_val.rsplit("/", 1)[-1])
    return sorted(set(schemas))


def extract_compliance_pack_count(compliance_packs_path: Path) -> int:
    """Count supplementary compliance pack command handlers in compliance_packs.py."""
    text = read_text(compliance_packs_path)
    return len(re.findall(r"^def _cmd_[a-z0-9_]+\(", text, re.MULTILINE))


def check_init_command_count(label: str, text: str, expected_count: int) -> list[str]:
    """Flag stale claims of total `init-*` scaffold command counts."""
    ignore_map, _ = parse_ignore_directives(text)
    errors: list[str] = []
    for m in re.finditer(r"\b(\d+)\s+`init-\*`\s+commands\b", text, re.IGNORECASE):
        found = int(m.group(1))
        if found != expected_count:
            lineno = text[: m.start()].count("\n") + 1
            if _is_line_ignored(ignore_map, lineno, "limits"):
                continue
            errors.append(f"{label}:{lineno}: claims {found} `init-*` commands, parser has {expected_count}")
    return errors


def check_compliance_pack_count(label: str, text: str, expected_count: int) -> list[str]:
    """Flag stale claims of pre-screening / compliance pack or supplementary standards command counts."""
    ignore_map, _ = parse_ignore_directives(text)
    errors: list[str] = []
    pat = re.compile(
        r"\b(\d+)\s+(?:pre-screening|compliance(?:\s+precheck)?)\s+packs\b|"
        r"\b(\d+)\s+supplementary\s+standards-oriented\s+commands\b",
        re.IGNORECASE,
    )
    for m in pat.finditer(text):
        prefix = text[max(0, m.start() - 16) : m.start()]
        if re.search(r"(?:ISO|IEC|TS|TR|PAS|ANSI|RIA|EN|ASTM|UL|IEEE|SAE|DIN|JIS|CFR|ECE)[/\s-]+$", prefix):
            continue
        found = int(m.group(1) or m.group(2))
        if found != expected_count:
            lineno = text[: m.start()].count("\n") + 1
            if _is_line_ignored(ignore_map, lineno, "limits"):
                continue
            errors.append(
                f"{label}:{lineno}: claims {found} compliance packs/commands, code has {expected_count}"
            )
    return errors


def extract_wheel_target_counts(ci_yml_path: Path) -> tuple[int, int] | None:
    """Return (wheel_target_count, os_count) parsed from worldflux-cli/.github/workflows/ci.yml."""
    if not ci_yml_path.is_file():
        return None
    ci_text = read_text(ci_yml_path)
    linux_arches = re.findall(r"-\s*arch:\s*([a-zA-Z0-9_]+)", ci_text)
    other_plats = re.findall(r"platform_tag:\s*([a-zA-Z0-9_]+)", ci_text)
    wheel_count = len(linux_arches) + len(other_plats)
    if wheel_count <= 0:
        return None
    os_set: set[str] = set()
    if linux_arches:
        os_set.add("linux")
    for pt in other_plats:
        if pt.startswith("macosx"):
            os_set.add("macos")
        elif pt.startswith("win"):
            os_set.add("windows")
    return wheel_count, len(os_set)


def check_wheel_os_claims(
    label: str,
    text: str,
    wheel_count: int,
    os_count: int,
    *,
    require_claim: bool = False,
) -> list[str]:
    """Flag stale N-OS claims and digit/word N native wheel targets across M OSes claims."""
    ignore_map, _ = parse_ignore_directives(text)
    errors: list[str] = []
    saw_claim = False
    for m in re.finditer(r"\b(\d+)-OS\b", text, re.IGNORECASE):
        saw_claim = True
        claimed_os = int(m.group(1))
        if claimed_os != os_count:
            lineno = text[: m.start()].count("\n") + 1
            if _is_line_ignored(ignore_map, lineno, "limits"):
                continue
            errors.append(
                f"{label}:{lineno}: claims {claimed_os}-OS wheels/builds, ci.yml builds {wheel_count} targets across {os_count} OSes"
            )
    native_re = re.compile(
        rf"`?(\d+|{_WORD_NUM_ALT})`?\s+native\s+(?:wheel\s+)?targets?\s+across\s+`?(\d+|{_WORD_NUM_ALT})`?\s+(?:OS(?:es)?|operating\s+systems?)\b",
        re.IGNORECASE,
    )
    for wm in native_re.finditer(text):
        saw_claim = True
        w_tok, o_tok = wm.group(1).lower(), wm.group(2).lower()
        w_val = int(w_tok) if w_tok.isdigit() else WORD_TO_INT[w_tok]
        o_val = int(o_tok) if o_tok.isdigit() else WORD_TO_INT[o_tok]
        if w_val != wheel_count or o_val != os_count:
            lineno = text[: wm.start()].count("\n") + 1
            if _is_line_ignored(ignore_map, lineno, "limits"):
                continue
            errors.append(
                f"{label}:{lineno}: claims {w_val} native wheel targets across {o_val} OSes, "
                f"worldflux-cli ci.yml builds {wheel_count} across {os_count}"
            )
    for tm in re.finditer(r"`?(\d+)`?-target\s*\(\s*`?(\d+)`?-OS\s*\)", text, re.IGNORECASE):
        saw_claim = True
        if int(tm.group(1)) != wheel_count or int(tm.group(2)) != os_count:
            lineno = text[: tm.start()].count("\n") + 1
            if _is_line_ignored(ignore_map, lineno, "limits"):
                continue
            errors.append(
                f"{label}:{lineno}: claims {tm.group(1)}-target ({tm.group(2)}-OS) wheels, "
                f"ci.yml builds {wheel_count} targets across {os_count} OSes"
            )
    if require_claim and not saw_claim:
        errors.append(
            f"{label}: missing native wheel target/OS claim (expected {wheel_count} targets across {os_count} OSes)"
        )
    return errors


def check_action_badge_pins(label: str, text: str, expected_tag: str | None = None) -> list[str]:
    """Flag unpinned (e.g. %40v2) or stale shields.io badges for safety-gate-action."""
    errors: list[str] = []
    for m in re.finditer(r"safety--gate--action%40(v\d+(?:\.\d+\.\d+)?)", text):
        tag = m.group(1)
        lineno = text[: m.start()].count("\n") + 1
        if not re.fullmatch(r"v\d+\.\d+\.\d+", tag):
            errors.append(f"{label}:{lineno}: unpinned GitHub Action badge '{m.group(0)}' (pin exact vX.Y.Z tag)")
        elif expected_tag and tag != expected_tag:
            errors.append(f"{label}:{lineno}: stale GitHub Action badge '{m.group(0)}' (expected {expected_tag})")
    return errors


def schema_short_names(schemas: list[str]) -> list[str]:
    return [s.rsplit("/", 1)[-1] for s in schemas]


def extract_mcap_limits(mcap_parser_path: Path) -> dict[str, int]:
    tree = ast.parse(read_text(mcap_parser_path), filename=str(mcap_parser_path))

    def _eval_int(node: ast.AST) -> int | None:
        if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
            return node.value
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            left = _eval_int(node.left)
            right = _eval_int(node.right)
            if left is not None and right is not None:
                return left * right
        return None

    values: dict[str, int] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            val = _eval_int(node.value)
            if val is None:
                continue
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    values[tgt.id] = val

    for name in ("MAX_RAW_INPUT_BYTES", "MAX_TOTAL_UNCOMPRESSED_BYTES", "MAX_CHUNK_BYTES", "MAX_FRAMES"):
        if name not in values:
            raise ValueError(f"Constant {name} not found in {mcap_parser_path}")

    return {
        "raw_mib": values["MAX_RAW_INPUT_BYTES"] // (1024 * 1024),
        "uncompressed_mib": values["MAX_TOTAL_UNCOMPRESSED_BYTES"] // (1024 * 1024),
        "chunk_mib": values["MAX_CHUNK_BYTES"] // (1024 * 1024),
        "frames": values["MAX_FRAMES"],
    }


class SubcommandRegistry(dict):
    """Dict mapping subcommand name to metadata while carrying the live ArgumentParser."""

    parser: argparse.ArgumentParser | None = None


def extract_subcommands(
    parser: argparse.ArgumentParser,
) -> dict[str, tuple[set[str], dict[str, bool], dict[str, set[str]], set[str], int]]:
    out = SubcommandRegistry()
    out.parser = parser
    for action in parser._actions:
        if not isinstance(action, argparse._SubParsersAction):
            continue
        for name, subparser in action.choices.items():
            opts: set[str] = {"-h", "--help"}
            opt_takes_val: dict[str, bool] = {}
            opt_choices: dict[str, set[str]] = {}
            req_opts: set[str] = set()
            req_pos = 0
            for sub_act in subparser._actions:
                if sub_act.option_strings:
                    opts.update(sub_act.option_strings)
                    takes_val = sub_act.nargs != 0 and not isinstance(
                        sub_act,
                        (
                            argparse._StoreTrueAction,
                            argparse._StoreFalseAction,
                            argparse._StoreConstAction,
                            argparse._CountAction,
                            argparse._HelpAction,
                            argparse._VersionAction,
                        ),
                    )
                    choices_set = {str(c) for c in sub_act.choices} if sub_act.choices is not None else None
                    for opt in sub_act.option_strings:
                        opt_takes_val[opt] = takes_val
                        if choices_set is not None:
                            opt_choices[opt] = choices_set
                    if sub_act.required:
                        req_opts.add(sorted(sub_act.option_strings)[-1])
                else:
                    if sub_act.nargs in (argparse.OPTIONAL, argparse.ZERO_OR_MORE):
                        continue
                    if sub_act.default is not None and sub_act.default is not argparse.SUPPRESS:
                        continue
                    req_pos += sub_act.nargs if isinstance(sub_act.nargs, int) else 1
            out[name] = (opts, opt_takes_val, opt_choices, req_opts, req_pos)
    return out


_CLI_INVOKE_RE = (
    r"""(?:wflux|worldflux|(?:["']?[^\s"']*[/\\])?python3?(?:\.exe)?["']?\s+-m\s+worldflux_cli(?:\.cli)?)"""
)


def extract_code_block_commands(code: str, base_lineno: int = 1) -> list[tuple[int, str]]:
    """Extract shell lines invoking wflux/worldflux/python -m worldflux_cli, joining backslash continuations."""
    commands: list[tuple[int, str]] = []
    lines = code.splitlines()
    idx = 0
    while idx < len(lines):
        raw = lines[idx].strip()
        start = base_lineno + idx
        if not raw or raw.startswith(("#", "//", "/*", "*")):
            idx += 1
            continue
        cur = raw
        while cur.endswith("\\") and idx + 1 < len(lines):
            idx += 1
            cur = cur[:-1].strip() + " " + lines[idx].strip()
        cur = cur.removeprefix("$ ").strip()
        cur = re.sub(r"^(?:-\s+)?run:\s*", "", cur)
        if re.search(rf"(?:^|[\s;|&(]){_CLI_INVOKE_RE}\s+[^\s]+", cur):
            commands.append((start, cur))
        idx += 1
    return commands


def extract_markdown_commands(markdown: str) -> list[tuple[int, str, bool]]:
    """Return list of (lineno, cmd, is_block) from backtick/tilde fences and inline code."""
    invocations: list[tuple[int, str, bool]] = []
    lines = markdown.splitlines()
    in_fence = False
    fence_marker = ""
    fence_lang = ""
    fence_lines: list[str] = []
    fence_start = 1

    for lineno, raw in enumerate(lines, start=1):
        stripped = raw.strip()
        if not in_fence and (stripped.startswith("```") or stripped.startswith("~~~")):
            marker_ch = stripped[0]
            m = re.match(rf"^({re.escape(marker_ch)}{{3,}})", stripped)
            fence_marker = m.group(1) if m else marker_ch * 3
            rest = stripped[len(fence_marker) :].strip().lower()
            fence_lang = rest.split()[0] if rest else ""
            in_fence = True
            fence_lines = []
            fence_start = lineno + 1
            continue
        if in_fence and stripped.startswith(fence_marker):
            if fence_lang in ("", "sh", "bash", "shell", "console", "zsh", "powershell", "pwsh", "yaml", "yml"):
                for cmd_line, cmd in extract_code_block_commands("\n".join(fence_lines), fence_start):
                    invocations.append((cmd_line, cmd, True))
            in_fence = False
            fence_marker = ""
            fence_lang = ""
            fence_lines = []
            continue
        if in_fence:
            fence_lines.append(raw)
        else:
            for match in re.finditer(r"`([^`\n]+)`", raw):
                snippet = match.group(1).strip()
                if re.match(rf"^(?:uvx\s+.*?\s+)?{_CLI_INVOKE_RE}\s+", snippet):
                    invocations.append((lineno, snippet, False))
    return invocations


_PROSE_CLI_VERBS = re.compile(
    r"^(?:wflux|worldflux)\s+(?:"
    r"outputs|emits|checks|runs|reads|writes|parses|verifies|detects|evaluates|"
    r"exports|validates|computes|supports|is|are|can|will|does|has|have|was|were|"
    r"uses|ships|provides|includes|requires|blocks|catches|maps|signs|diffs|scans|"
    r"inspects|audits|generates|enforces|guards|reports|compares|tracks|records|"
    r"bundles|flags|decodes|returns|produces|never|only|also|still|automatically|"
    r"deterministically|natively|locally"
    r")\b",
    re.IGNORECASE,
)


def is_prose_cli_sentence(snippet: str) -> bool:
    """Return True when a bare sentence describes wflux behavior rather than invoking a CLI command."""
    stripped = snippet.strip()
    return "--" not in stripped and _PROSE_CLI_VERBS.match(stripped) is not None

STALE_CLI_V2_PAREN_RE = re.compile(
    r"\bworldflux-cli`?\s*\(\s*`?v(2\.\d+\.\d+)`?\s*\)",
    re.IGNORECASE,
)


def _strip_js_interpolations(template: str) -> str:
    """Replace JS ${...} expressions with safe placeholder values."""
    out: list[str] = []
    i = 0
    n = len(template)
    while i < n:
        if template[i] == "$" and i + 1 < n and template[i + 1] == "{":
            depth = 1
            j = i + 2
            while j < n and depth > 0:
                if template[j] == "{":
                    depth += 1
                elif template[j] == "}":
                    depth -= 1
                j += 1
            expr = template[i + 2 : j - 1].strip()
            if expr in ("profile", "exercise.profile"):
                out.append("iso15066")
            elif expr in ("cand", "candPath", "name"):
                out.append("./candidate.mcap")
            elif expr in ("base", "baseline", "basePath"):
                out.append("./baseline.mcap")
            elif expr == "minimumChecks":
                out.append("12")
            elif expr == "command":
                out.append("<cmd>")
            elif expr == "policyFlag":
                out.append("--profile iso15066")
            elif expr == "task":
                out.append("audit")
            elif expr == "pair":
                out.append("./baseline.mcap ./candidate.mcap")
            elif expr == "sample":
                out.append("./sample.mcap")
            elif expr == "format":
                out.append("mcap")
            elif expr == "flags":
                out.append("")
            else:
                out.append("")
            i = j
        else:
            out.append(template[i])
            i += 1
    return "".join(out)


def extract_ts_tsx_commands(text: str, *, filename: str = "") -> list[tuple[int, str, bool]]:
    """Extract wflux/worldflux invocations from JSX templates, <code> tags, and JS/TS strings."""
    out: list[tuple[int, str, bool]] = []
    seen: set[tuple[int, str]] = set()
    covered_spans: list[tuple[int, int]] = []

    def _add(ln: int, cmd: str, is_block: bool) -> None:
        cleaned = re.sub(r"\\+$", "", cmd).strip()
        if not cleaned:
            return
        if not is_block and "--" not in cleaned and _PROSE_CLI_VERBS.match(cleaned):
            return
        key = (ln, cleaned)
        if key not in seen:
            seen.add(key)
            out.append((ln, cleaned, is_block))

    for match in re.finditer(r"\{`((?:\\`|[^`])*)`\}", text, re.DOTALL):
        covered_spans.append((match.start(), match.end()))
        base_line = text[: match.start()].count("\n") + 1
        decoded = match.group(1).replace("\\`", "`").replace("\\$", "$").replace("\\\\", "\\")
        for ln, cmd in extract_code_block_commands(decoded, base_line):
            _add(ln, cmd, True)

    for match in re.finditer(r"<pre[^>]*>\s*<code[^>]*>(.*?)</code>\s*</pre>", text, re.DOTALL | re.IGNORECASE):
        if any(s <= match.start() < e or match.start() <= s < match.end() for s, e in covered_spans):
            continue
        covered_spans.append((match.start(), match.end()))
        base_line = text[: match.start()].count("\n") + 1
        decoded = html.unescape(match.group(1))
        for ln, cmd in extract_code_block_commands(decoded, base_line):
            _add(ln, cmd, True)

    for match in re.finditer(r"<code>([^<{]*\b(?:wflux|worldflux)\s+[^<{]*)</code>", text):
        if any(s <= match.start() < e for s, e in covered_spans):
            continue
        covered_spans.append((match.start(), match.end()))
        ln = text[: match.start()].count("\n") + 1
        snippet = html.unescape(match.group(1)).strip()
        _add(ln, snippet, False)

    def _in_covered(pos: int) -> bool:
        return any(s <= pos < e for s, e in covered_spans)

    if filename == "ci-workflow-templates.ts":
        for match in re.finditer(r"`((?:\\`|[^`])*)`", text, re.DOTALL):
            if _in_covered(match.start()):
                continue
            raw = match.group(1)
            if "wflux " not in raw and "worldflux " not in raw:
                continue
            base_line = text[: match.start()].count("\n") + 1
            decoded = _strip_js_interpolations(raw).replace("\\n", "\n").replace("\\`", "`").replace("\\$", "$").replace("\\\\", "\\")
            for ln, cmd in extract_code_block_commands(decoded, base_line):
                _add(ln, cmd, True)
        return out

    lit_patterns = (
        re.compile(r"`((?:uvx\s+[^`\n]*?\s+)?(?:wflux|worldflux)\s+[^`\n]+)`"),
        re.compile(r"'((?:uvx\s+[^'\n]*?\s+)?(?:wflux|worldflux)\s+[^'\n]+)'"),
        re.compile(r'"((?:uvx\s+[^"\n]*?\s+)?(?:wflux|worldflux)\s+[^"\n]+)"'),
    )
    offset = 0
    for lineno, line in enumerate(text.splitlines(), start=1):
        for pat in lit_patterns:
            for match in pat.finditer(line):
                if _in_covered(offset + match.start()):
                    continue
                cand = match.group(1).strip()
                if "${" in cand:
                    cand = _strip_js_interpolations(cand).strip()
                _add(lineno, cand, False)
        offset += len(line) + 1

    # Extract JS/TS string-concatenated CLI commands (e.g. `cli + ' audit ' + stem + '.jsonl ...'`).
    cli_vars: dict[str, str] = {}
    str_vars: dict[str, str] = {}
    var_decl_re = re.compile(r"\b(?:const|let|var)\s+([A-Za-z_]\w*)\s*=\s*([^;]+);", re.DOTALL)
    for dm in var_decl_re.finditer(text):
        vname, rhs = dm.group(1), dm.group(2)
        lits = [m.group(1) if m.group(1) is not None else m.group(2) for m in re.finditer(r"'([^'\n]*)'|\"([^\"\n]*)\"", rhs)]
        if not lits:
            continue
        for lit in lits:
            if re.fullmatch(r"(?:uvx\s+[^\n]*?\s+)?(?:wflux|worldflux)", lit.strip()):
                cli_vars[vname] = "wflux" if lit.strip().endswith("wflux") else "worldflux"
                break
        safe_lits = [x for x in lits if x and "\n" not in x and " " not in x]
        if safe_lits:
            str_vars[vname] = safe_lits[0]

    tok_re = re.compile(r"""\s*(?:'((?:\\'|[^'])*)'|"((?:\\"|[^"])*)"|([A-Za-z_]\w*))""")
    plus_re = re.compile(r"\s*\+")
    for vname, cli_lit in cli_vars.items():
        for sm in re.finditer(rf"(?<![.\w]){re.escape(vname)}\s*\+", text):
            if _in_covered(sm.start()):
                continue
            line_start = text.rfind("\n", 0, sm.start()) + 1
            if "//" in text[line_start : sm.start()]:
                continue
            pos = sm.end()
            parts = [cli_lit]
            while True:
                tm = tok_re.match(text, pos)
                if not tm:
                    break
                if tm.group(1) is not None:
                    parts.append(tm.group(1).replace("\\'", "'"))
                elif tm.group(2) is not None:
                    parts.append(tm.group(2).replace('\\"', '"'))
                else:
                    ident = tm.group(3)
                    parts.append(str_vars.get(ident, f"<{ident}>"))
                pos = tm.end()
                pm = plus_re.match(text, pos)
                if not pm:
                    break
                pos = pm.end()
            rebuilt = "".join(parts).strip()
            if "\n" not in rebuilt and re.match(r"^(?:wflux|worldflux)\s+\S", rebuilt):
                ln = text[: sm.start()].count("\n") + 1
                _add(ln, rebuilt, True)
    return out


def extract_tsx_commands(tsx_text: str) -> list[tuple[int, str, bool]]:
    """Backwards-compatible wrapper for extracting CLI invocations from TSX source."""
    return extract_ts_tsx_commands(tsx_text)


_NEG_NUM_RE = re.compile(r"^-\d+(?:\.\d+)?$")


def _is_cli_placeholder(tok: str) -> bool:
    return not tok or tok.startswith(("<", "$", "{", "[")) or "|" in tok or "${" in tok


def _sub_cli_placeholder(act: Any, raw: str) -> str:
    if not _is_cli_placeholder(raw):
        return raw
    if act is not None and getattr(act, "choices", None):
        return str(next(iter(act.choices)))
    if act is not None and getattr(act, "type", None) in (int, float):
        return "1"
    return "placeholder"


def _argparse_validate_invocation(
    parser: argparse.ArgumentParser,
    head: str,
    args: list[str],
) -> str | None:
    sub_act = next((a for a in parser._actions if isinstance(a, argparse._SubParsersAction)), None)
    if sub_act is None or head not in sub_act.choices:
        return None
    sp = sub_act.choices[head]
    opt_actions = sp._option_string_actions
    clean: list[str] = []
    k = 0
    while k < len(args):
        a = args[k]
        if a == "--":
            clean.append("--")
            clean.extend("placeholder" if _is_cli_placeholder(x) else x for x in args[k + 1 :])
            break
        if a.startswith("-") and a != "-" and not _NEG_NUM_RE.match(a):
            flag, eq, val = a.partition("=")
            act = opt_actions.get(flag)
            if eq:
                clean.append(f"{flag}={_sub_cli_placeholder(act, val)}")
                k += 1
                continue
            clean.append(flag)
            takes_val = act is not None and act.nargs != 0 and not isinstance(
                act,
                (
                    argparse._StoreTrueAction,
                    argparse._StoreFalseAction,
                    argparse._StoreConstAction,
                    argparse._CountAction,
                    argparse._HelpAction,
                    argparse._VersionAction,
                ),
            )
            if takes_val and k + 1 < len(args) and (not args[k + 1].startswith("-") or _NEG_NUM_RE.match(args[k + 1])):
                clean.append(_sub_cli_placeholder(act, args[k + 1]))
                k += 2
                continue
            k += 1
            continue
        clean.append("placeholder" if _is_cli_placeholder(a) else a)
        k += 1
    err_buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err_buf):
            parser.parse_args([head, *clean])
        return None
    except SystemExit as exc:
        if exc.code in (0, None):
            return None
        lines = [ln.strip() for ln in err_buf.getvalue().splitlines() if ln.strip()]
        return lines[-1] if lines else f"argparse exit {exc.code}"


def validate_command_line(
    label: str,
    lineno: int,
    cmd: str,
    subcommands: dict[str, tuple[set[str], dict[str, bool], dict[str, set[str]], set[str], int]],
    *,
    strict_required: bool = True,
    parser: argparse.ArgumentParser | None = None,
) -> list[str]:
    """Validate wflux/worldflux subcommands, flags, choices, required args, and real argparse."""
    errors: list[str] = []
    real_parser = parser if parser is not None else getattr(subcommands, "parser", None)
    norm_cmd = re.sub(r"\$\{\{[^}]*\}\}", "placeholder", cmd)
    try:
        tokens = shlex.split(norm_cmd, comments=True)
    except ValueError:
        tokens = norm_cmd.split()

    i = 0
    while i < len(tokens):
        tok = tokens[i]
        is_py_bin = tok in ("python", "python3") or tok.endswith(
            ("/python", "/python3", "/python.exe", "\\python.exe")
        )
        is_mod = (
            is_py_bin
            and i + 3 < len(tokens)
            and tokens[i + 1] == "-m"
            and tokens[i + 2] in ("worldflux_cli", "worldflux_cli.cli")
        )
        if is_mod:
            mod_name = tokens[i + 2]
            inv_label = f"{tok} -m {mod_name}"
            if mod_name == "worldflux_cli":
                errors.append(
                    f"{label}:{lineno}: '{inv_label}' is not runnable (worldflux_cli has no __main__.py); "
                    f"use 'wflux', 'worldflux', or 'python -m worldflux_cli.cli' in {cmd!r}"
                )
                i += 4
                continue
            head_idx = i + 3
        elif tok in ("wflux", "worldflux") and i + 1 < len(tokens):
            inv_label = tok
            head_idx = i + 1
        else:
            i += 1
            continue
        head = tokens[head_idx]
        if (
            head in ("--version", "-V", "--help", "-h")
            or VERSION_TOKEN_RE.match(head)
            or head.startswith(("<", "$", "{"))
            or head == "..."
            or head.endswith((":", ".", ","))
            or head.isupper()
        ):
            i = head_idx + 1
            continue
        if head not in subcommands:
            errors.append(f"{label}:{lineno}: unknown subcommand '{inv_label} {head}' in {cmd!r}")
            i = head_idx + 1
            continue
        valid_opts, opt_takes_val, opt_choices, req_opts, req_pos = subcommands[head]
        j = head_idx + 1
        args: list[str] = []
        while j < len(tokens) and tokens[j] not in SHELL_BREAK_TOKENS:
            if tokens[j].startswith((">", "2>")):
                break
            args.append(tokens[j])
            j += 1
        if any(a in ("-h", "--help") for a in args):
            i = j
            continue
        inv_errors: list[str] = []
        seen_opts: set[str] = set()
        pos_count = 0
        k = 0
        while k < len(args):
            arg = args[k]
            if arg == "--":
                pos_count += len(args) - k - 1
                break
            if arg == "...":
                pos_count += req_pos
                k += 1
                continue
            if arg.startswith("-") and arg != "-":
                flag = arg.split("=", 1)[0]
                seen_opts.add(flag)
                if flag not in valid_opts:
                    inv_errors.append(f"{label}:{lineno}: unknown flag '{flag}' for '{inv_label} {head}' in {cmd!r}")
                val: str | None = None
                if "=" in arg:
                    val = arg.split("=", 1)[1]
                elif opt_takes_val.get(flag, False) and k + 1 < len(args) and not args[k + 1].startswith("-"):
                    val = args[k + 1]
                if flag in valid_opts and flag in opt_choices and val is not None:
                    check_val = val if strict_required else val.rstrip(".,;)")
                    if (
                        check_val
                        and check_val != "..."
                        and not check_val.startswith(("<", "$", "{", "["))
                        and "|" not in check_val
                        and "${" not in check_val
                        and check_val not in opt_choices[flag]
                    ):
                        inv_errors.append(
                            f"{label}:{lineno}: invalid value {check_val!r} for '{flag}' on '{inv_label} {head}' "
                            f"(allowed: {sorted(opt_choices[flag])}) in {cmd!r}"
                        )
                if "=" not in arg and opt_takes_val.get(flag, False):
                    k += 2
                    continue
                k += 1
                continue
            pos_count += 1
            k += 1
        if strict_required and (len(args) > 0 or req_pos > 0 or len(req_opts) > 0 or head in ("sbom",)):
            if pos_count < req_pos:
                inv_errors.append(
                    f"{label}:{lineno}: '{inv_label} {head}' requires >= {req_pos} positional arg(s), got {pos_count} in {cmd!r}"
                )
            if "..." not in args:
                for req in sorted(req_opts):
                    if req not in seen_opts:
                        inv_errors.append(
                            f"{label}:{lineno}: '{inv_label} {head}' missing required option '{req}' in {cmd!r}"
                        )
        if strict_required and real_parser is not None and "..." not in args and not inv_errors:
            ap_err = _argparse_validate_invocation(real_parser, head, args)
            if ap_err:
                inv_errors.append(
                    f"{label}:{lineno}: invalid CLI invocation for '{inv_label} {head}' ({ap_err}) in {cmd!r}"
                )
        errors.extend(inv_errors)
        i = j
    return errors


_LICENSE_EXEMPT_TOKENS = (
    "2.6.",
    "change license",
    "change date",
    "busl-1.1",
    "permanently under apache-2.0",
    "legacy v2.6",
    "v1 compatibility",
    "action wrapper",
    "github action wrapper",
    "this action",
    "composite action",
)
_LIC_TOKEN_RE = re.compile(
    r"(?i:(?<![A-Za-z0-9])(?:Apache[- ]2\.0|Apache\s+License(?:,?\s*Version)?\s+2\.0)(?![A-Za-z0-9]|\.\d))"
    r"|(?<![A-Za-z0-9])MIT(?![A-Za-z0-9])(?!\s+(?:CSAIL|Press|Cheetah|Media|Lincoln|Computer|6\.\d|Technology|Institute|License\s+badge))"
    r"|(?i:(?<![A-Za-z0-9])MIT(?:\s+License|[- ]licensed)(?![A-Za-z0-9]))"
    r"|(?i:MIT\s*ライセンス)"
    r"|(?:は|が)\s*MIT(?:\s*(?:です|である|で公開|で提供|のもと))"
    r"|(?i:(?<![A-Za-z0-9])(?:A?L?GPL-[23](?:\.0)?|BSD-[23]-Clause|MPL-2\.0)(?![A-Za-z0-9]|\.\d))",
)
_LEGACY_V26_RE = re.compile(
    r"(?:\b2\.6(?:\.[0-3x])?\b|\bv2\.6(?:\.[0-3x])?\b|\blegacy\b|\bv1\s+compatibility\b"
    r"|\bchange\s+(?:license|date)\b|\bconverts?\s+to\s+apache[- ]2\.0\b|\bpermanently\s+under\s+apache[- ]2\.0\b"
    r"|保守モードへ移行|\b(?:change|converts?)[^;\n]{0,30}\b20\d\d-\d\d-\d\d\b"
    r"|\bprevious(?:ly)?\s+apache[- ]2\.0\b|\boriginal\s+pypi\s+v2\.6)",
    re.IGNORECASE,
)
_ACTION_WRAPPER_MIT_RE = re.compile(
    r"(?:\b(?:github\s+)?action\s+wrapper\b|\bthis\s+(?:github\s+)?action\b|\bcomposite\s+action\b"
    r"|\bthis\s+wrapper\b|\bsafety-gate-action\b|\baction\s+license\b|\bintegrations/github-safety-action\b"
    r"|\bmit\s+license\s+for\s+this\s+wrapper\b|\bmit\s+wrapper\b|\bspdx\.org/licenses/mit\b"
    r"|\baction%20license-mit\b|\baction\s+is\s+(?:released|licensed)\s+under\s+(?:the\s+)?mit\b)",
    re.IGNORECASE,
)
_THIRD_PARTY_SUBJECT_RE = re.compile(
    r"\b(?:foxglove(?:-cli)?|mcap(?:-cli)?|rosbag2|evo|rerun|lichtblick|plotjuggler|carla|gazebo|mujoco|drake|mjx|ros\s*2|lerobot|pytorch|numpy|scipy|onnx|presidio|slsa|in-toto|spdx|cyclonedx|apache\s+arrow|pyarrow|zstd|lz4|ffmpeg|pyav|docker|ubuntu|debian|github\s+actions|git|python|rust|cargo|node|next\.js|react|playwright|kalanos|bagel|forge|srd_recap|robodata|rosbag-eval-bench|lerobot-training-data-auditor|rda|isaac\s+sim|applied\s+intuition|inorbit|formant|waabi|cognata|foretellix|huggingface|hf|openai|anthropic|google|nvidia|aws|cloudflare|hflow|hebbian|kepler|alloy|ros2_medkit|cc\s+by|source\s+datasets|v0\.\d+\.\d+)\b",
    re.IGNORECASE,
)
_GENERIC_MD_TABLE_SUBJECT_RE = re.compile(
    r"^(?:v?\d+(?:\.\d+)*|license|licensing|cli|package|version|release|current|core|tool|default|status|tier|plan|free|open[- ]core|source|action|wrapper)\b",
    re.IGNORECASE,
)
_WF_SUBJECT_RE = re.compile(
    r"\b(?:worldflux(?:-cli)?|wflux|(?:this|our)\s+(?:cli|package|tool|project|repo(?:sitory)?)|the\s+cli|local\s+cli|current\s+(?:cli|release))\b",
    re.IGNORECASE,
)
_NON_WF_ARTIFACT_NOUN_RE = re.compile(
    r"\b(?:add-on|addon|plugin|plug-in|extension|fonts?|icons?|themes?|vendored|third-party|upstream|dependenc(?:y|ies)|submodules?|firmware|drivers?|kernels?|simulators?|viewers?|editors?|toolchains?|assets?)\b",
    re.IGNORECASE,
)
_NON_26_SEMVER_RE = re.compile(r"\bv?(?!2\.6\.)([1-9]\d*\.\d+\.\d+)\b")
_EXPLICIT_THIRD_PARTY_CLAUSE_RE = re.compile(
    r"^\s*(?:the\s+)?(?!(?:apache|mit|busl|gpl|bsd|mpl|licens)\b)(?:[A-Za-z][A-Za-z0-9_.-]*(?:\s+(?:SDK|CLI|Studio|Lab|Sim|Engine|Library|Viewer|Framework|Runtime))?(?:\s+v?\d+\.\d+(?:\.\d+)?)?)\s+"
    r"(?:is|are|was|were|ships?|remains?)\s+(?:(?:licensed|distributed|released|available|offered|provided)\s+under\s+)?",
    re.IGNORECASE,
)
_OVERCLAIM_NEGATION_RE = re.compile(
    r"\b(?:not|never|no|cannot|can't|won't|don't|doesn't|does\s+not|do\s+not|will\s+not|neither|nor)\s+(?:[a-z]+\s+){0,2}$",
    re.IGNORECASE,
)
_OVERCLAIM_CLAUSE_NEGATION_RE = re.compile(
    r"\b(?:does|do|will|can)\s+not\s+(?:mean|imply|establish|constitute|prove|certify|guarantee|ensure|make)\b"
    r"|\b(?:neither|not)\s+(?:a\s+)?(?:certification|guarantee)\b",
    re.IGNORECASE,
)
_OVERCLAIM_CONTRAST_RE = re.compile(r"\b(?:but|however|yet|though|although)\b", re.IGNORECASE)
_PY_MIN_VER_RE = re.compile(
    r"\bPython(?:\s+(?:stdlib|runtime|interpreter|version))?\s*(?:\(\s*)?(?:(?:>=|≥)\s*(3)\.(\d+)|(3)\.(\d+)\+|(3)\.(\d+)\s+(?:or|and)\s+(?:newer|later|higher|above|greater|up)\b)"
    r"|\b(?:requires?|needs?|minimum(?:\s+version)?(?:\s+is)?)\s+Python\s+(3)\.(\d+)(?!\d|\.\d|\+|\s*(?:or|and)\s+(?:newer|later|higher|above|greater|up)|-|\s+to\s+)",
    re.IGNORECASE,
)
_PY_FEATURE_PREP_RE = re.compile(r"(?<!\bonly\s)\b(?:on|in|with|for)\s+$", re.IGNORECASE)
_PY_REQUIRE_VERB_RE = re.compile(
    r"\b(?:requires?|needs?|minimum|must\s+run|only\s+(?:supports?|runs?)|dropped\s+support)\b",
    re.IGNORECASE,
)
_PY_USAGE_SUFFIX_RE = re.compile(
    r"^\s+(?:uses|includes|provides|ships|adds|has|introduces|bundles|supports|offers|brings)\b",
    re.IGNORECASE,
)
_PY_BADGE_RE = re.compile(r"badge/python-(?:%3E%3D|>=)?(\d+)\.(\d+)", re.IGNORECASE)
_HISTORY_PREFIX_RE = re.compile(
    r"(?:\b(?:added|introduced|shipped|available|supported|deprecated|fixed|resolved|patched|changed|removed|dropped|landed|measured|benchmarked|verified|recorded|observed|arrived|debuted|(?:first\s+)?appeared|entered|started|began)\s+in"
    r"|\b(?:written|generated|produced|emitted|created|exported|signed|recorded|captured)\s+by"
    r"|\bknown\s+(?:issue|bug|limitation)s?\s+in"
    r"|\b(?:behavior|regression|breaking\s+change)\s+in"
    r"|(?:^|[\n.;|]\s*)in"
    r"|\b(?:since|before|prior\s+to|compared\s+(?:with|to)|in\s+contrast\s+to|unlike|vs\.?|versus|relative\s+to)"
    r"|(?<!-)\b(?:upgrade|migrating|starting|available|supported)\s+from"
    r"|(?<!-)\bfrom"
    r"|\bsuite\s+for|\bexamples\s+use|\bhistory:|\breleased\s+in)\s+(?:(?:`?worldflux-cli`?|`?wflux`?|(?:safety-gate-)?action|release|version)\s+)?`?v?$",
    re.IGNORECASE,
)
_HISTORY_SUFFIX_PAST_RE = re.compile(
    r"^`?\s*(?:(?:or|and)\s+(?:later|newer|earlier|older)|\+|adds?\b|added\b|shipped\b|dropped\b|introduces?\b|introduced\b|fixes\b|fixed\b|resolved\b|deprecated\b|removed\b"
    r"|can\s+be\s+(?:read|verified|parsed|loaded|inspected|audited)\b"
    r"|(?:receipts?|manifests?|bundles?|reports?|artifacts?|logs?|outputs?|recordings?|schemas?|files?|format)\s+"
    r"(?:still|remain|continue|verify|work|are\s+(?:still\s+)?(?:valid|supported|compatible|readable|accepted)|can\s+be\s+(?:read|verified|parsed|loaded))\b"
    r"|の?(?:計測|測定|監査|検証|ベンチマーク|リリース)(?:時|時点|当時))",
    re.IGNORECASE,
)
_LEGACY_V1_HIST_VERBS_RE = re.compile(r"^\s*(?:ships|introduces|delivers|combines|reaches|lets)\b", re.IGNORECASE)
_RANGE_UPPER_BOUND_RE = re.compile(r"^\s*,\s*<\s*\d+\.\d+\.\d+")
_SEMVER_ANY_RE = re.compile(r"(?<![.\d/])(v?([1-9]\d*\.\d+\.\d+))(?!\d|\.\d)")
_WHEEL_FILENAME_VER_RE = re.compile(r"\bworldflux_cli-([1-9]\d*\.\d+\.\d+)\b", re.IGNORECASE)
_HEADING_VER_RE = re.compile(r"^#{1,6}\s+[^\n]*\(\s*`?v([1-9]\d*\.\d+\.\d+)`?\s*\)", re.MULTILINE)
_CURRENT_RELEASE_RE = re.compile(
    r"\b(?:current|latest)\s+release\b[^;\n]{0,45}?(?<![.\d/])v?([1-9]\d*\.\d+\.\d+)(?!\d|\.\d)",
    re.IGNORECASE,
)
_CONTEXT_CLI_VER_RE = re.compile(
    r"\b(?:Install\s+on\s+PyPI|Upgrade\s+to|published|CI\s+Workflow\s+Builder|regression\s+gate|Local\s+CLI|softwareVersion\s*[:=])\b"
    r"[^;\n]{0,30}?(?<![.\d/])v?([1-9]\d*\.\d+\.\d+)(?!\d|\.\d)",
    re.IGNORECASE,
)
_BROAD_CLI_VER_RE = re.compile(
    r"\b(?:worldflux-cli(?:\[[^\]]+\])?|worldflux\s+cli|wflux(?:\s+cli)?)\b"
    r"[^;\n]{0,42}?(?<![.\d/])(==|>=|@)?(?<![<])v?([1-9]\d*\.\d+\.\d+)(?!\d|\.\d)",
    re.IGNORECASE,
)
_CLI_OWNED_BEFORE_RE = re.compile(
    r"\b(?:worldflux-cli(?:\[[^\]]+\])?|worldflux_cli-|wflux|worldflux\s+cli)"
    r"(?:\s|==|>=|@|-|\(|`|<\/code>|,){0,5}v?$",
    re.IGNORECASE,
)
_THIRD_PARTY_CLI_RE = re.compile(
    r"\b(?!worldflux\b|wflux\b|pure-python\b|python\b|local\b|offline\b|the\b|our\b|this\b|a\b|an\b|and\b|or\b)"
    r"[A-Za-z][A-Za-z0-9_-]{1,24}\s+CLI\s+(?:[`'\"]?v?)?$",
    re.IGNORECASE,
)
_THIRD_PARTY_PREFIX_RE = re.compile(
    r"(?:\b(?:sarif|openapi|oscal|ehsr|cmmc|iso|iec|ansi|ul|nist|rfc|section|scoop|mujoco|python|node|rust|mcp|pandas|evo|mcap|presidio(?:[-_][a-z]+)?|slsa|in-toto|cyclonedx|spdx|clause|ros|lerobot|playwright|ffmpeg|pyav|zstd|lz4|hflow|rerun|foxglove|worldflux-sdk|jsonschema|pyarrow|onnx|numpy|scipy|torch|pydantic|opentelemetry|uvicorn|fastapi|semver|cryptography|openssl|pyyaml|pytest|httpx|protobuf|docker|ubuntu|debian|bazel|cmake|cargo|maturin)\s*(?:==|>=|<=|~=|@|:|=|-|\s)\s*(?:[`'\"]?v?)?$"
    r"|\b(?:presidio-analyzer|presidio-anonymizer)\s*==\s*$"
    r"|\bScoop\s+JSON\s+zero\s+egress\s*$)",
    re.IGNORECASE,
)
_IMMEDIATE_PKG_TOKEN_RE = re.compile(
    r"\b([A-Za-z][A-Za-z0-9_-]{1,31}(?:\.[A-Za-z0-9_-]+)*)`?(?:\s+|==|>=|<=|~=|@|:|=)(?:[`'\"]?v?)?$"
)
_NON_PKG_PRE_WORDS = frozenset(
    {
        "cli", "version", "softwareversion", "release", "pypi", "gate", "builder", "tag", "tree",
        "is", "are", "was", "were", "be", "been", "at", "to", "for", "of", "on", "in", "with", "from",
        "by", "as", "or", "and", "not", "the", "a", "an", "this", "that", "these", "our", "its", "your",
        "use", "uses", "using", "run", "runs", "running", "install", "installed", "upgrade", "upgraded",
        "pin", "pins", "pinned", "require", "requires", "required", "ship", "ships", "shipped",
        "current", "latest", "published", "local", "offline", "default", "since", "before", "after",
        "under", "per", "via", "see", "today", "now", "shorthand", "command", "commands", "mode",
        "modes", "suite", "report", "receipt", "audit", "diff", "guard", "pack", "packs", "schema",
        "schemas", "guide", "guides", "docs", "readme", "license", "busl", "busl-1.1", "apache",
        "apache-2.0", "mit", "free", "core", "pure-python", "rust", "rust-accelerated", "native",
        "safety-gate", "reference", "wheels", "wheel", "limitations", "facts", "check", "checks",
        "also", "only", "still", "here", "above", "below", "until", "through", "between", "within",
        "about", "like", "such", "including", "added", "fixed", "introduced", "released", "supports",
        "supported", "enforces", "validates", "decodes", "emits", "exposes", "wraps", "targets",
        "meets", "drops", "bumped", "moved", "newer", "older", "later", "earlier", "deprecated",
        "removed", "yanked", "legacy", "old", "new", "active", "live", "stable", "prerelease",
        "ver", "pkg", "package", "binary", "tool", "utility", "entrypoint", "runtime", "engine",
        "fallback", "acceleration", "checker", "scanner", "parser", "validator", "manifest", "bundle",
        "contract", "policy", "profile", "preset", "benchmark", "evidence", "sample", "example",
        "workflow", "action", "wrapper", "integration", "server", "client", "sdk", "api", "note",
        "tip", "warn", "warning", "error", "fail", "pass", "exit", "code", "status", "output", "input",
        "file", "dir", "path", "flag", "option", "arg", "args", "env", "commit", "branch", "main",
        "head", "sha", "hash", "digest", "checksum", "signature", "tsa", "sbom", "junit", "measured",
        "benchmarked", "tested", "recorded", "observed", "audited", "evaluated", "verified", "captured",
        "logged", "snapshot", "baseline", "prior", "updated", "matching", "above", "below", "into",
        "onto", "upon", "than", "then", "when", "where", "while", "both", "each", "every", "same",
        "next", "last", "first", "second", "third", "all", "any", "some", "most", "more", "less",
        "zero", "one", "two", "three", "four", "five",
    }
)
_DATED_HIST_ISO_RE = re.compile(r"\b202\d-\d{2}-\d{2}\b")
_DATED_HIST_MARKERS_RE = re.compile(
    r"\b(?:measured|benchmarked|tested|recorded|observed|audited|evaluated|verified|captured|logged|snapshot|baseline|run\s+on|on\s+202\d-\d{2}-\d{2}|as\s+of\s+202\d-\d{2}-\d{2})\b",
    re.IGNORECASE,
)
_DATED_HIST_FORBIDDEN_RE = re.compile(r"\b(?:current\s+release|latest\s+release|upgrade\s+to|install\s+)\b", re.IGNORECASE)
_CHANGE_DATE_CLAIM_RE = re.compile(
    r"(?:Change\s+Date[^0-9\n]{0,20}|(?:converts?\s+to\s+)?Apache[- ]2\.0\s+on\s+)(\d{4}-\d{2}-\d{2})",
    re.IGNORECASE,
)
_FIVE_DIGIT_FRAMES_RE = re.compile(
    r"(?:up\s+to\s+|max(?:imum)?\s+|limit(?:\s*[:=]\s*|\s+of\s+)|quota(?:\s*[:=]\s*|\s+of\s+)|cap(?:ped\s+at)?\s+|supports?\s+|decode[sd]?\s+(?:up\s+to\s+)?)`?(\d{2,3},\d{3}|\d{2,3}k)`?\s+frames\b"
    r"|`?(\d{2,3},\d{3}|\d{2,3}k)`?\s+frames\s+(?:quota|limit|cap|max|ceiling|per\s+file)\b",
    re.IGNORECASE,
)
_MCP_TOOL_COUNT_RE = re.compile(
    r"\bMCP\b[^\n]{0,20}\b(\d+)\s+tools?\b|\b(\d+)\s+(?:MCP|local\s+verification)\s+tools?\b",
    re.IGNORECASE,
)
_WORD_NUM_ALT = "|".join(WORD_TO_INT.keys())
_MCP_TOOL_WORD_RE = re.compile(
    rf"(?:The\s+)?\b({_WORD_NUM_ALT})\s+tools\s+(?:reported\s+by\s+`?tools/list`?|and\s+(?:{_WORD_NUM_ALT})\s+resources)"
    rf"|\bMCP\b[^\n]{{0,40}}\b({_WORD_NUM_ALT})\s+tools\b"
    rf"|\b({_WORD_NUM_ALT})\s+MCP\s+tools?\b",
    re.IGNORECASE,
)
_REGRESSION_EXIT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(\d+)[ \t]*\([ \t]*regression[ \t]*\)", re.IGNORECASE),
    re.compile(r"\bREGRESSION[ \t]*\([ \t]*(\d+)[ \t]*\)"),
    re.compile(r"\bEXIT[ \t]+CODE[ \t]*:[ \t]*(\d+)[ \t]*\([^)\n]{0,30}REGRESSION", re.IGNORECASE),
    re.compile(r"\bboth[ \t]+checks[ \t]+should[ \t]+exit[ \t]+(\d+)\b", re.IGNORECASE),
    re.compile(r"\bshould[ \t]+exit[ \t]+(\d+)[ \t]+(?:on|for)[ \t]+(?:this[ \t]+candidate|regressions?(?!-or-incomparable))\b", re.IGNORECASE),
    re.compile(r"\bshould[ \t]+exit[ \t]+(\d+)[ \t]+with\b[^\n.;]{0,50}\bregressed\b", re.IGNORECASE),
    re.compile(r"\bregressions?(?!-or-incomparable)[^\n.;|]{0,30}\bshould[ \t]+exit[ \t]+(\d+)\b", re.IGNORECASE),
    re.compile(r"\bexits?[ \t]+(?:with[ \t]+(?:(?:exit|status)[ \t]+)?(?:code|status)[ \t]+)?(\d+)(?![ \t]*/)[ \t]+(?:on|for|when|if)[^\n.;|,]{0,35}\bregressions?(?!-or-incomparable)\b", re.IGNORECASE),
    re.compile(r"\bregressions?(?!-or-incomparable)(?:(?!\bor\b)[^\n.;|,/)}]){0,30}\bexits?[ \t]+(?:with[ \t]+(?:(?:exit|status)[ \t]+)?(?:code|status)[ \t]+)?(\d+)(?![ \t]*/)\b", re.IGNORECASE),
    re.compile(r"\breturns?[ \t]+(?:exit|status)(?:[ \t]+code)?[ \t]+(\d+)[ \t]+(?:on|for|when|if)[^\n.;|,]{0,40}\bregression(?!-or-incomparable)\b", re.IGNORECASE),
    re.compile(r"(?:^|[.;,|][ \t]*)(?:on|for|upon)[ \t]+regressions?(?!-or-incomparable)[ \t]*[,:]?[ \t]*(?:returns?[ \t]+)?exit(?:[ \t]+code)?[ \t]+(\d+)\b", re.IGNORECASE),
    re.compile(r"回帰(?:時|の場合)?(?:は|で)?[ \t]*exit(?:[ \t]+code)?[ \t]+(\d+)\b", re.IGNORECASE),
    re.compile(r"\bexit(?:[ \t]+code)?[ \t]+(\d+)(?![ \t]*/)[ \t]+(?:on|for)[ \t]+regressions?(?!-or-incomparable)\b", re.IGNORECASE),
    re.compile(r"\bexit(?:[ \t]+code)?[ \t]+(\d+)(?![ \t]*/)[ \t]+(?:[·:\-–—/|][ \t]*)?(?:comparable[ \t]+)?regress(?:ion|ed)?\b", re.IGNORECASE),
    re.compile(r"\b(?:comparable[ \t]+)?regress(?:ion|ed)?[ \t]*\([ \t]*exit(?:[ \t]+code)?[ \t]*(\d+)(?![ \t]*/)[ \t]*\)", re.IGNORECASE),
    re.compile(r"\b0[ \t]+clean[ \t]*[·/,][ \t]*(\d+)[ \t]+regression\b", re.IGNORECASE),
    re.compile(r"^\|\s*[^|\n]*\bregression\b[^|\n]*\|\s*exit(?:\s+code)?\s+(\d+)\s*\|", re.MULTILINE | re.IGNORECASE),
    re.compile(r"\b(\d+)[ \t]+for[ \t]+regressions?(?!-or-incomparable)\b", re.IGNORECASE),
    re.compile(r"\b(\d+)[ \t]+on[ \t]+(?:a[ \t]+)?blocked[ \t]+release\b", re.IGNORECASE),
    re.compile(r"\bblocked[ \t]+release[^\n.;]{0,35}\bexit[ \t]+(\d+)\b", re.IGNORECASE),
    re.compile(r"\bexit(?:[ \t]+code)?[ \t]+(\d+)[ \t]+can[ \t]+(?:also[ \t]+)?indicate[ \t]+(?:a[ \t]+)?regression\b", re.IGNORECASE),
    re.compile(r"_regression\.jsonl[ \t]*\([ \t]*exit[ \t]+(\d+)[ \t]*\)", re.IGNORECASE),
    re.compile(r"\bSystemExit\([ \t]*(\d+)[ \t]*\)[^\n]{0,60}\bregress", re.IGNORECASE),
    re.compile(r"^\|\s*Completed\s+comparison\s+with\s+regression\s*\|\s*(\d+)\s*\|", re.MULTILINE | re.IGNORECASE),
)
_INCOMPARABLE_EXIT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(\d+)[ \t]*\([ \t]*INCOMPARABLE[ \t]*\)", re.IGNORECASE),
    re.compile(r"\bINCOMPARABLE[ \t]*\([ \t]*(\d+)[ \t]*\)"),
    re.compile(r"\bEXIT[ \t]+CODE[ \t]*:[ \t]*(\d+)[ \t]*\([^)\n]{0,30}INCOMPARABLE", re.IGNORECASE),
    re.compile(
        r"\bexit(?:[ \t]+code)?[ \t]+(\d+)(?![ \t]*/)[ \t]+(?:INCOMPARABLE|incomparable|mismatched|when[ \t]+runs[ \t]+cannot[ \t]+be[ \t]+compared|means[ \t]+incompatible|on[ \t]+incomparable|for[ \t]+incomp)",
        re.IGNORECASE,
    ),
    re.compile(r"\bexit(?:[ \t]+code)?[ \t]+(\d+)(?![ \t]*/)[ \t]*(?:[·:\-–—/|][ \t]*)?incomp(?:\.|arable|atible)?\b", re.IGNORECASE),
    re.compile(r"\bincomp(?:arable|atible)[ \t]*\([ \t]*exit(?:[ \t]+code)?[ \t]*(\d+)(?![ \t]*/)[ \t]*\)", re.IGNORECASE),
    re.compile(r"\bexits?[ \t]+(\d+)[ \t]+when[ \t]+recordings[ \t]+are[ \t]+incompatible\b", re.IGNORECASE),
    re.compile(r"\b(\d+)[ \t]+(?:on|for)[ \t]+INCOMPARABLE\b", re.IGNORECASE),
    re.compile(r"\b(\d+)[ \t]+for[ \t]+incompatible[ \t]+(?:recordings|runs)\b", re.IGNORECASE),
    re.compile(r"\b\d+[ \t]+regression[ \t]*[·/,][ \t]*(\d+)[ \t]+incomparable\b", re.IGNORECASE),
    re.compile(r"^\|\s*[^|\n]*\bincomp(?:arable|atible)\b[^|\n]*\|\s*exit(?:\s+code)?\s+(\d+)\s*\|", re.MULTILINE | re.IGNORECASE),
    re.compile(r"\bmismatched[ \t]+or[ \t]+incomplete[ \t]+runs[ \t]*\([ \t]*exit[ \t]+(\d+)[ \t]*\)", re.IGNORECASE),
    re.compile(r"\bSystemExit\([ \t]*(\d+)[ \t]*\)[^\n]{0,60}\bincomp(?:arable|atible)\b", re.IGNORECASE),
    re.compile(r"\bdeliberately[ \t]+exits?[ \t]+(\d+)\b", re.IGNORECASE),
    re.compile(r"\breturns?[ \t]+(?:exit|status)(?:[ \t]+code)?[ \t]+(\d+)[ \t]+(?:on|for|when|if)[^\n.;|,]{0,40}\bincomp(?:arable|atible)\b", re.IGNORECASE),
    re.compile(r"(?<!-)\bincomp(?:arable|atible)(?:(?!\bor\b)[^\n.;|,/)}]){0,30}\bexits?[ \t]+(?:with[ \t]+(?:(?:exit|status)[ \t]+)?(?:code|status)[ \t]+)?(\d+)(?![ \t]*/)\b", re.IGNORECASE),
)
_NEGATED_EXIT_COND_RE = re.compile(
    r"\b(?:no|without|zero|not(?:\s+a)?)\s+(?:blocking\s+|comparable\s+)?(?:regress(?:ion|ed)?|incomp(?:arable|atible))\b",
    re.IGNORECASE,
)
_EXIT_SLASH_EXIT_RE = re.compile(r"\bExit[ \t]+(\d+)[ \t]*/[ \t]*Exit[ \t]+(\d+)\b", re.IGNORECASE)
_ERROR_DEFAULT_INLINE_RE = re.compile(
    r"WORLDFLUX_ERROR_EXIT_CODE[^\n]{0,110}?(?:default(?:s|ing)?[ \t]+to|default[ \t]+exit(?:[ \t]+code)?)[ \t]+(\d+)\b",
    re.IGNORECASE,
)
_ERROR_DEFAULT_EXTRA_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bExit[ \t]+(\d+)[ \t]+can[ \t]+also[ \t]+indicate[ \t]+an[ \t]+input[ \t]+or[ \t]+tool[ \t]+error\b", re.IGNORECASE),
    re.compile(r"\bExecution[ \t]+errors?[ \t]+can[ \t]+also[ \t]+exit[ \t]+(\d+)\b", re.IGNORECASE),
    re.compile(r"\bfails?[ \t]+closed[ \t]+with[ \t]+exit(?:[ \t]+code)?[ \t]+(\d+)\b", re.IGNORECASE),
    re.compile(r"^\|\s*Missing\s+input\s*\|\s*(\d+)\s*\|", re.MULTILINE | re.IGNORECASE),
)
_ERROR_RANGE_RE = re.compile(
    r"WORLDFLUX_ERROR_EXIT_CODE[^\n]{0,80}?(?:from[ \t]+(\d+)[ \t]+to[ \t]+(\d+)|(\d+)\.\.(\d+))",
    re.IGNORECASE,
)
_CHECK_INPUT_EXITS_RE = re.compile(
    r"\breturns[ \t]+(\d+)[ \t]+on[ \t]+pass,[ \t]*(\d+)[ \t]+for[ \t]+a[ \t]+failed[ \t]+check[ \t]+and[ \t]+(\d+)[ \t]+for[ \t]+indeterminate\b",
    re.IGNORECASE,
)
_DIFF_TRIPLE_EXIT_RE = re.compile(r"\bExit[ \t]+0[ \t]*/[ \t]*(\d+)[ \t]*/[ \t]*(\d+)\b", re.IGNORECASE)
_DIFF_SLASH_EXIT_RE = re.compile(r"(?<!0/)\bExit[ \t]+(\d+)[ \t]*/[ \t]*(\d+)\b(?![ \t]*/)", re.IGNORECASE)
_ERROR_DEFAULT_TABLE_RE = re.compile(
    r"^\|\s*(?:Execution|Invocation)\s+error\s*\|\s*(\d+)(?:\s+by\s+default)?\s*\|",
    re.MULTILINE | re.IGNORECASE,
)
_DIFF_PAIR_EXIT_RE = re.compile(r"3-State\s+Diff\s*\(\s*exit\s+(\d+)\s*/\s*exit\s+(\d+)\s*\)", re.IGNORECASE)
_LINEAGE_TABLE_EXIT_RE = re.compile(r"^\|\s*(VERIFIED|RECORDED|BROKEN)\s*\|\s*(\d+)\s*\|", re.MULTILINE)
_ACCEPT_TABLE_EXIT_RE = re.compile(r"^\|\s*(ACCEPT|REJECT|REVIEW)\s*\|\s*(\d+)\s*\|", re.MULTILINE)
_CONVERSION_TABLE_EXIT_RE = re.compile(r"^\|\s*(MATCH|MISMATCH)\s*\|\s*(\d+)\s*\|", re.MULTILINE)
_INCOMPLETE_TABLE_EXIT_RE = re.compile(r"^\|\s*(INCOMPLETE)\s*\|\s*(\d+)\s*\|", re.MULTILINE)
_LINEAGE_INLINE_EXIT_RE = re.compile(
    r"\b(VERIFIED|RECORDED|BROKEN)\s*(?:\(\s*(\d+)\s*\)|(?i:exits?)\s+(?:(?i:with\s+(?:code\s+)?)?)(\d+)\b)"
)
_ACCEPT_INLINE_EXIT_RE = re.compile(
    r"\b(ACCEPT|REJECT|REVIEW)\s*(?:\(\s*(\d+)\s*\)|(?i:exits?)\s+(?:(?i:with\s+(?:code\s+)?)?)(\d+)\b)"
)
_CONVERSION_INLINE_EXIT_RE = re.compile(
    r"\b(MATCH|MISMATCH)\s*(?:\(\s*(\d+)\s*\)|(?i:exits?)\s+(?:(?i:with\s+(?:code\s+)?)?)(\d+)\b)"
)
_INCOMPLETE_INLINE_EXIT_RE = re.compile(
    r"\b(INCOMPLETE)\s*(?:\(\s*(\d+)\s*\)|(?i:exits?)\s+(?:(?i:with\s+(?:code\s+)?)?)(\d+)\b)"
)
_INCOMPLETE_DOMAIN_ANCHORS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    ("accept", "delivery.py", re.compile(r"\b(?:ACCEPT|REJECT|REVIEW)\b")),
    ("conversion", "conversion.py", re.compile(r"\b(?:MATCH|MISMATCH)\b")),
    ("lineage", "lineage.py", re.compile(r"\b(?:VERIFIED|RECORDED|BROKEN)\b")),
)


def _resolve_incomplete_domain(text: str, pos: int) -> tuple[str, str]:
    """Infer whether an INCOMPLETE exit claim belongs to accept, conversion, or lineage."""
    before = text[max(0, pos - 350) : pos]
    best_before: tuple[int, str, str] | None = None
    for domain, source_name, pat in _INCOMPLETE_DOMAIN_ANCHORS:
        for m in pat.finditer(before):
            if best_before is None or m.end() > best_before[0]:
                best_before = (m.end(), domain, source_name)
    if best_before is not None:
        return best_before[1], best_before[2]
    after = text[pos : pos + 120]
    best_after: tuple[int, str, str] | None = None
    for domain, source_name, pat in _INCOMPLETE_DOMAIN_ANCHORS:
        m = pat.search(after)
        if m is not None and (best_after is None or m.start() < best_after[0]):
            best_after = (m.start(), domain, source_name)
    if best_after is not None:
        return best_after[1], best_after[2]
    return "lineage", "lineage.py"
_CHUNK_WRITE_PREFIX_RE = re.compile(r"\b(?:writes?|emits?|produce[sd]?)\s+$", re.IGNORECASE)
_NON_CLI_PY_CONTEXT_RE = re.compile(
    r"\b(?:(?:worldflux-)?sdk|(?:development|dev|reference|test|local)\s+environment|ci\s+runner|github\s+actions|setup-python)\b",
    re.IGNORECASE,
)
_LEGACY_V2_CLAUSE_TOKENS = (
    "legacy",
    "apache-2.0",
    "v1 compatibility",
    "yanked",
    "detector mutation benchmark",
    "detector_mutation_benchmark",
    "scored 28/28",
    "original pypi v2.6.0",
    "older v2.6.0",
    "older `v2.6.0`",
    "wheels differ",
    "examples use worldflux-cli 2.6.0",
    "2.6.0 through",
    "2.6.0`–`v2.6.3",
    "2.6.0` through `v2.6.3",
    "or v2.6.3",
    "or `2.6.3",
    "or 2.6.3",
)
_BROWSER_LIMIT_RE = re.compile(
    r"(?:up\s+to\s+`?(\d+)\s*MiB`?(?:\s+per\s+file)?(?=\s+(?:in\b|per\s+file\b)|[),.])"
    r"|\bLimits:\s*`?(\d+)\s*MiB`?\s+per\s+file\b)",
    re.IGNORECASE,
)
_LEGACY_V2_LINE_TOKENS = ("legacy", "apache-2.0", "v1 compatibility", "yanked")
_LICENSE_SEG_SPLIT_RE = re.compile(r"\n\s*\n+|\|+|;+|。+|(?<=[\!\?])\s+|(?<!\be\.g)(?<!\bi\.e)\.(?!\d)\s+")
_SEMVER_IN_HIT_RE = re.compile(r"\bv?([1-9]\d*\.\d+\.\d+)\b")
_OVERBROAD_FREE_LOCAL_RE = re.compile(
    r"\bfree\s+local\s*(?:/\s*oss(?:\s+ci)?|&\s*oss(?:\s+ci)?|\s+cli)\b"
    r"|\bfree\s+for\s+local\b(?!\s+(?:evaluation|research|non-prod|dev(?:elopment)?|testing))"
    r"|\bfree(?:\s*,\s*(?:0|zero)-upload|\s+(?:0|zero)-upload)?(?:\s+BUSL-1\.1)?\s+(?:PR\s+(?:safety\s+)?gate|CI\s+(?:safety\s+)?gate)\b"
    r"|\bfree\s*,\s*(?:0|zero)-upload\s+CLI\b",
    re.IGNORECASE,
)
_OVERBROAD_FREE_PROD_RE = re.compile(
    r"\b(?:free|at\s+no\s+cost|no[- ]cost|zero[- ]cost|without\s+(?:a\s+)?(?:paid\s+|commercial\s+)?license)\s+"
    r"(?:for|in|to)\s+(?:(?:any|all|unlimited)\s+)?(?:private|commercial|enterprise|proprietary|closed-source|(?<!non-)(?<!non\s)production)\b"
    r"|\b(?:free|at\s+no\s+cost|no[- ]cost|zero[- ]cost)\s+(?:for|in)\s+all\s+(?:CI|CD|PR|merge|commercial|private|(?<!non-)(?<!non\s)production)\b"
    r"|\bmay\s+be\s+used\s+(?:for\s+free|at\s+no\s+cost|without\s+(?:a\s+)?(?:paid\s+|commercial\s+)?license)\s+(?:in|for)\s+(?:(?:any|all)\s+)?(?:private|commercial|enterprise|(?<!non-)(?<!non\s)production)\b",
    re.IGNORECASE,
)
_FREE_NEGATION_BEFORE_RE = re.compile(
    r"\b(?:not|never|no\s+longer|isn't|is\s+not|aren't|are\s+not|cannot\s+be|can't\s+be|may\s+not\s+be)\s+(?:[a-z]+\s+){0,2}$",
    re.IGNORECASE,
)
_PROSE_FLAG_PASS_RE = re.compile(
    r"\b(?:pass|use|set|add|include|specify)\s+`(--[a-z][a-z0-9-]+)`\s+(?:to|with|on|for)\s+`(?:wflux|worldflux)\s+([a-z][a-z0-9-]+)`",
    re.IGNORECASE,
)
_PROSE_FLAG_ACCEPT_RE = re.compile(
    r"`(?:wflux|worldflux)\s+([a-z][a-z0-9-]+)`\s+(?:accepts?|supports?|takes?|uses?|recognizes?)\s+`(--[a-z][a-z0-9-]+)`",
    re.IGNORECASE,
)


def _is_exempt_license_hit(
    plain: str,
    line: str,
    line_lo: int,
    pos_in_line: int,
    end_in_line: int,
    tok: str,
    sub: str,
    sub_lo: int,
    sub_hi: int,
    *,
    raw_line: str = "",
) -> bool:
    """Return True only when an Apache-2.0 or MIT mention is explicitly legacy v2.6, Action/browser MIT, or third-party."""
    if "spdx.org/licenses/mit" in line.lower() and "mit" in tok.lower():
        return True
    near_lo = sub_lo
    for bm in re.finditer(r"[\(]|\bor\s+", line[sub_lo:pos_in_line], re.IGNORECASE):
        near_lo = sub_lo + bm.end()
    near_sub = line[near_lo:sub_hi]
    pre_paren = line[max(0, pos_in_line - 45) : pos_in_line]
    if _LEGACY_V26_RE.search(near_sub) and not _NON_26_SEMVER_RE.search(near_sub):
        return True
    if _LEGACY_V26_RE.search(sub) and not _NON_26_SEMVER_RE.search(sub) and not re.search(r"\bcurrent\b", near_sub, re.IGNORECASE):
        return True
    if _LEGACY_V26_RE.search(pre_paren) and "(" in pre_paren and not _NON_26_SEMVER_RE.search(pre_paren):
        return True
    is_mit = "mit" in tok.lower()
    if is_mit and _ACTION_WRAPPER_MIT_RE.search(line) and not re.search(
        r"\b(?:worldflux-cli|wflux)\s+(?:is\s+)?(?:licensed\s+under\s+)?(?:the\s+)?MIT\b", sub, re.IGNORECASE
    ):
        return True
    if line.lstrip().startswith("|"):
        first_cell = line.split("|")[1] if len(line.split("|")) > 1 else ""
        if first_cell and not _WF_SUBJECT_RE.search(first_cell) and not re.search(r"\bv2\s*\(current\)", first_cell, re.IGNORECASE):
            if _THIRD_PARTY_SUBJECT_RE.search(line) or re.search(r"github\.com/(?!worldflux/)", first_cell, re.IGNORECASE):
                return True
            if raw_line.lstrip().startswith("|") and len(raw_line.split("|")) > 1:
                raw_first = raw_line.split("|")[1].strip()
                bt_m = re.fullmatch(r"`([A-Za-z][A-Za-z0-9._-]{1,40})`", raw_first)
                if bt_m and not _WF_SUBJECT_RE.search(bt_m.group(1)) and not _GENERIC_MD_TABLE_SUBJECT_RE.match(bt_m.group(1)):
                    return True
    if line.lstrip().startswith("["):
        first_cell_m = re.match(r"^\s*\[\s*['\"]([^'\"]+)['\"]", line)
        if first_cell_m and not _WF_SUBJECT_RE.search(first_cell_m.group(1)):
            return True
    paren_lo = line.rfind("(", sub_lo, pos_in_line)
    if paren_lo >= 0 and ")" not in line[paren_lo:pos_in_line]:
        paren_hi = line.find(")", end_in_line, sub_hi)
        paren_txt = line[paren_lo : (paren_hi + 1 if paren_hi >= 0 else sub_hi)]
        before_paren = line[max(0, paren_lo - 40) : paren_lo]
        if (
            _THIRD_PARTY_SUBJECT_RE.search(before_paren) or _THIRD_PARTY_SUBJECT_RE.search(paren_txt)
        ) and not _WF_SUBJECT_RE.search(before_paren[-24:] + paren_txt):
            return True
    if re.match(r"^\s*\(", line):
        prev_block = plain[max(0, line_lo - 220) : line_lo]
        if _THIRD_PARTY_SUBJECT_RE.search(prev_block) and not _WF_SUBJECT_RE.search(prev_block):
            return True
    tp_m = _EXPLICIT_THIRD_PARTY_CLAUSE_RE.match(sub)
    if tp_m and not _WF_SUBJECT_RE.search(tp_m.group(0)) and not re.match(r"^\s*(?:it|v?\d+\.\d+\.\d+)\b", tp_m.group(0), re.IGNORECASE):
        return True
    if (
        _NON_WF_ARTIFACT_NOUN_RE.search(sub)
        and not _WF_SUBJECT_RE.search(sub)
        and not re.search(r"\b(?:safety\s+gate|(?:PR|CI)\s+(?:safety\s+)?gate|worldflux|wflux)\b", sub, re.IGNORECASE)
    ):
        return True
    return bool(_THIRD_PARTY_SUBJECT_RE.search(sub) and not _WF_SUBJECT_RE.search(sub))


def _license_subclause_bounds(line: str, pos_in_line: int, end_in_line: int) -> tuple[int, int]:
    """Clip a license token's line to its tightest subclause without crossing alternate-license parens."""
    sub_lo = 0
    for bm in re.finditer(r"[;|]|(?<!\be\.g)(?<!\bi\.e)\.(?!\d)\s+|\s+/\s+|(?<=[A-Za-z0-9)])/(?=\s*v?2\.6)", line[:pos_in_line]):
        sub_lo = bm.end()
    sub_hi = len(line)
    bm_after = re.search(r"[;|]|(?<!\be\.g)(?<!\bi\.e)\.(?!\d)\s+|\s+/\s+|/(?=\s*v?2\.6)", line[end_in_line:])
    if bm_after:
        sub_hi = end_in_line + bm_after.start()
    for pm in re.finditer(r"\([^)]{0,80}\)", line[end_in_line:sub_hi]):
        p_txt = pm.group(0)
        if _LIC_TOKEN_RE.search(p_txt) or re.match(r"^\(\s*(?:or\s+|legacy\b|v?2\.6\b)", p_txt, re.IGNORECASE):
            if pm.start() <= 2 and not _LIC_TOKEN_RE.search(p_txt) and not re.match(r"^\(\s*or\s+", p_txt, re.IGNORECASE):
                continue
            sub_hi = end_in_line + pm.start()
            break
    return sub_lo, sub_hi


def check_license_accuracy(label: str, text: str) -> list[str]:
    """Fail-closed occurrence-based check for unqualified Apache-2.0/MIT claims and overbroad free-use shorthand."""
    errors: list[str] = []
    ignore_map, _ = parse_ignore_directives(text)
    raw_unescaped = html.unescape(text)
    raw_lines = raw_unescaped.splitlines()
    plain = re.sub(r"</?(?:code|span|strong|em|b|i|a|td|th|li|p)\b[^>]*>", " ", raw_unescaped, flags=re.IGNORECASE)
    plain = re.sub(r"\*\*|__|\\?`", "", plain)
    for broad_hit in _OVERBROAD_FREE_LOCAL_RE.finditer(plain):
        lineno = plain[: broad_hit.start()].count("\n") + 1
        if _is_line_ignored(ignore_map, lineno, "license"):
            continue
        errors.append(
            f"{label}:{lineno}: overly broad BUSL-1.1 free-use shorthand {broad_hit.group(0)!r} "
            "(specify non-prod / advisory / public OSS CI per LICENSE)"
        )
    for prod_hit in _OVERBROAD_FREE_PROD_RE.finditer(plain):
        lineno = plain[: prod_hit.start()].count("\n") + 1
        if _is_line_ignored(ignore_map, lineno, "license"):
            continue
        line_lo = plain.rfind("\n", 0, prod_hit.start()) + 1
        if _FREE_NEGATION_BEFORE_RE.search(plain[line_lo : prod_hit.start()]):
            continue
        errors.append(
            f"{label}:{lineno}: claim {prod_hit.group(0)!r} contradicts BUSL-1.1 LICENSE free-use scope "
            "(free only for non-prod, qualifying internal advisory CI, and public OSI-approved OSS CI)"
        )
    for m in _LIC_TOKEN_RE.finditer(plain):
        tok = m.group(0)
        line_lo = plain.rfind("\n", 0, m.start()) + 1
        line_hi = plain.find("\n", m.end())
        line = plain[line_lo : (len(plain) if line_hi < 0 else line_hi)]
        lineno = plain[: m.start()].count("\n") + 1
        if _is_line_ignored(ignore_map, lineno, "license"):
            continue
        pos_in_line = m.start() - line_lo
        end_in_line = m.end() - line_lo
        sub_lo, sub_hi = _license_subclause_bounds(line, pos_in_line, end_in_line)
        sub = line[sub_lo:sub_hi]
        raw_line = raw_lines[lineno - 1] if 0 <= lineno - 1 < len(raw_lines) else ""
        if _is_exempt_license_hit(plain, line, line_lo, pos_in_line, end_in_line, tok, sub, sub_lo, sub_hi, raw_line=raw_line):
            continue
        sub_clean = sub.strip().rstrip(". ")
        tok_low = tok.lower()
        if "mit" in tok_low:
            errors.append(
                f"{label}:{lineno}: unqualified MIT claim {sub_clean!r} "
                f"(token={tok!r}; current worldflux-cli is BUSL-1.1; only the Action wrapper is MIT)"
            )
        elif "apache" in tok_low:
            errors.append(
                f"{label}:{lineno}: unqualified Apache-2.0 claim {sub_clean!r} "
                f"(token={tok!r}; current worldflux-cli is BUSL-1.1; legacy v2.6.x is Apache-2.0)"
            )
        else:
            errors.append(
                f"{label}:{lineno}: unqualified {tok} claim {sub_clean!r} "
                f"(token={tok!r}; current worldflux-cli is BUSL-1.1)"
            )
    return errors


def check_current_license_positive(label: str, text: str, version: str, *, mode: str = "cli_readme") -> list[str]:
    """Require an explicit current-version BUSL-1.1 disclosure after stripping Markdown formatting."""
    plain = re.sub(r"\*\*|__|`" , "", text)
    if mode == "cli_readme":
        if not re.search(rf"\bv?{re.escape(version)}\s+is\s+(?:licensed\s+under\s+)?BUSL-1\.1\b", plain):
            return [f"{label}: missing explicit current-version license statement 'v{version} is BUSL-1.1'"]
    elif mode == "root_readme":
        if not re.search(r"\blicensed\s+under\s+(?:the\s+)?BUSL-1\.1\b", plain, re.IGNORECASE):
            return [f"{label}: missing explicit current license statement 'licensed under BUSL-1.1'"]
    else:
        raise ValueError(f"Unsupported license positive mode: {mode!r}")
    return []


def check_python_version_claims(label: str, text: str, min_py: tuple[int, int]) -> list[str]:
    """Flag Python X.Y+, >= X.Y, or X.Y or newer/and up claims disagreeing with pyproject.toml."""
    ignore_map, _ = parse_ignore_directives(text)
    errors: list[str] = []
    unescaped = re.sub(r"`", "", html.unescape(text))
    for match in _PY_MIN_VER_RE.finditer(unescaped):
        maj_s = match.group(1) or match.group(3) or match.group(5) or match.group(7)
        min_s = match.group(2) or match.group(4) or match.group(6) or match.group(8)
        found = (int(maj_s), int(min_s))
        if found != min_py:
            lineno = unescaped[: match.start()].count("\n") + 1
            if _is_line_ignored(ignore_map, lineno, "python"):
                continue
            line_lo = unescaped.rfind("\n", 0, match.start()) + 1
            line_hi = unescaped.find("\n", match.end())
            line = unescaped[line_lo : (len(unescaped) if line_hi < 0 else line_hi)]
            pre_win = unescaped[max(0, match.start() - 24) : match.start()]
            is_feature_clause = (
                bool(_PY_FEATURE_PREP_RE.search(pre_win))
                and not _PY_REQUIRE_VERB_RE.search(line)
                and not re.search(r"\bonly\s+(?:on|in|with|for)\s+$", pre_win, re.IGNORECASE)
            )
            if found > min_py and (
                _NON_CLI_PY_CONTEXT_RE.search(line)
                or _PY_USAGE_SUFFIX_RE.search(unescaped[match.end() : match.end() + 32])
                or is_feature_clause
            ):
                continue
            errors.append(
                f"{label}:{lineno}: claims {match.group(0)!r}, pyproject.toml requires Python >= {min_py[0]}.{min_py[1]}"
            )
    for bmatch in _PY_BADGE_RE.finditer(text):
        found = (int(bmatch.group(1)), int(bmatch.group(2)))
        if found != min_py:
            lineno = text[: bmatch.start()].count("\n") + 1
            if _is_line_ignored(ignore_map, lineno, "python"):
                continue
            errors.append(
                f"{label}:{lineno}: Python badge claims {found[0]}.{found[1]}, pyproject.toml requires Python >= {min_py[0]}.{min_py[1]}"
            )
    return errors


def _tight_clause_bounds(text: str, start: int, end: int, radius: int = 110, *, stop_pipe: bool = True) -> str:
    """Return the surrounding clause text clipped at newline, semicolon, or (optionally) pipe boundaries."""
    lo = max(0, start - radius)
    hi = min(len(text), end + radius)
    seps = ("\n", ";", "|") if stop_pipe else ("\n", ";")
    for sep in seps:
        idx = text.rfind(sep, lo, start)
        if idx >= 0:
            lo = idx + 1
        idx = text.find(sep, end, hi)
        if idx >= 0:
            hi = idx
    return text[lo:hi]


def _is_exempt_version_hit(
    text: str,
    start: int,
    end: int,
    found: str,
    op: str,
    cur_major: int,
    allowed: set[str],
    *,
    strict_all_versions: bool,
) -> bool:
    """Return True when a non-current X.Y.Z occurrence matches a narrow legitimate exemption."""
    pre_raw = text[max(0, start - 44) : start]
    pre_50 = text[max(0, start - 50) : start]
    pre_strip = pre_raw.rstrip(" `")
    suffix = text[end : end + 48]
    pre_28 = text[max(0, start - 28) : start]
    if "safety-gate-action@" in pre_28 or "safety--gate--action%40" in pre_28:
        return True
    if pre_strip.endswith("<") or (pre_strip.endswith(">=") and (found in allowed or _RANGE_UPPER_BOUND_RE.search(suffix))):
        return True
    if op == ">=" and (found in allowed or _RANGE_UPPER_BOUND_RE.search(suffix)):
        return True
    clause = _tight_clause_bounds(text, start, end, stop_pipe=(found not in ("2.6.3", "2.6.0")))
    clause_lower = clause.lower()
    if found in ("2.6.3", "2.6.0") and any(tok in clause_lower for tok in _LEGACY_V2_CLAUSE_TOKENS):
        return True
    if not _CLI_OWNED_BEFORE_RE.search(pre_50):
        if _THIRD_PARTY_PREFIX_RE.search(text[max(0, start - 48) : start]):
            return True
        if _THIRD_PARTY_CLI_RE.search(pre_50):
            return True
        pkg_m = _IMMEDIATE_PKG_TOKEN_RE.search(pre_50)
        if pkg_m:
            tok_low = pkg_m.group(1).lower()
            if not tok_low.startswith(("worldflux", "wflux")) and tok_low not in _NON_PKG_PRE_WORDS:
                return True
    if op not in ("==", ">=", "@"):
        if _HISTORY_PREFIX_RE.search(pre_raw) and not _DATED_HIST_FORBIDDEN_RE.search(clause):
            return True
        if _HISTORY_SUFFIX_PAST_RE.search(suffix):
            return True
        if (
            re.search(r"\b(?:still\s+on|users?\s+on|teams?\s+(?:still\s+)?on|running\s+on|if\s+you\s+(?:use|are\s+on|run))\b", clause, re.IGNORECASE)
            and re.search(r"\b(?:upgrade|migrat\w*|bump|move\s+to|switch\s+to)\b", clause, re.IGNORECASE)
            and not _DATED_HIST_FORBIDDEN_RE.search(clause)
        ):
            return True
        if re.search(r"(?:監査|測定|計測|検証|リリース)(?:時|時点|当時)", clause) and not re.search(r"(?:現行|最新|現在)", clause):
            return True
        if not strict_all_versions and int(found.split(".", 1)[0]) < cur_major and _LEGACY_V1_HIST_VERBS_RE.search(suffix):
            return True
        if _DATED_HIST_ISO_RE.search(clause) and not _DATED_HIST_FORBIDDEN_RE.search(clause):
            if re.match(r"^\s*(?:[-*|]\s*)?202\d-\d{2}-\d{2}\b", clause) or _DATED_HIST_MARKERS_RE.search(clause):
                return True
    return False


def check_license_change_date(label: str, text: str, expected_date: str | None) -> list[str]:
    """Flag BUSL-1.1 Change Date misstatements disagreeing with LICENSE."""
    if not expected_date:
        return []
    ignore_map, _ = parse_ignore_directives(text)
    errors: list[str] = []
    for m in _CHANGE_DATE_CLAIM_RE.finditer(text):
        found = m.group(1)
        if found != expected_date:
            lineno = text[: m.start()].count("\n") + 1
            if _is_line_ignored(ignore_map, lineno, "license"):
                continue
            errors.append(
                f"{label}:{lineno}: Change Date claims '{found}', LICENSE specifies '{expected_date}'"
            )
    return errors


def _parse_semver_tuple(ver: str) -> tuple[int, int, int]:
    parts = [int(p) for p in ver.split(".")]
    return (parts[0], parts[1], parts[2])


def check_action_version_ranges(
    action_yml: Path,
    *,
    readme_path: Path | None = None,
    ci_yml_path: Path | None = None,
) -> list[str]:
    """Verify action.yml CLI version ranges are satisfiable and pinned versions lie within bounds."""
    if not action_yml.is_file():
        return []
    errors: list[str] = []
    text = read_text(action_yml)
    default_range: tuple[tuple[int, int, int], tuple[int, int, int], str] | None = None
    for m in re.finditer(r"worldflux-cli\s*>=\s*(\d+\.\d+\.\d+)\s*,\s*<\s*(\d+\.\d+\.\d+)", text):
        lo_s, hi_s = m.group(1), m.group(2)
        lo_t, hi_t = _parse_semver_tuple(lo_s), _parse_semver_tuple(hi_s)
        lineno = text[: m.start()].count("\n") + 1
        if lo_t >= hi_t:
            errors.append(f"action.yml:{lineno}: unsatisfiable CLI range '>={lo_s},<{hi_s}'")
        elif default_range is None:
            default_range = (lo_t, hi_t, f">={lo_s},<{hi_s}")
    if ci_yml_path is not None and ci_yml_path.is_file() and default_range is not None:
        lo_t, hi_t, rng_s = default_range
        ci_text = read_text(ci_yml_path)
        for pm in re.finditer(r"worldflux-cli==(\d+\.\d+\.\d+)", ci_text):
            pt = _parse_semver_tuple(pm.group(1))
            if not (lo_t <= pt < hi_t):
                lineno = ci_text[: pm.start()].count("\n") + 1
                errors.append(f"ci-example.yml:{lineno}: pin 'worldflux-cli=={pm.group(1)}' is outside action.yml range '{rng_s}'")
    if readme_path is not None and readme_path.is_file():
        rm_text = read_text(readme_path)
        for lineno, line in enumerate(rm_text.splitlines(), start=1):
            rm = re.search(r">=\s*(\d+\.\d+\.\d+)\s*,\s*<\s*(\d+\.\d+\.\d+)", line)
            pm = re.search(r"worldflux-cli==(\d+\.\d+\.\d+)", line)
            if rm and pm:
                lo_t, hi_t = _parse_semver_tuple(rm.group(1)), _parse_semver_tuple(rm.group(2))
                pt = _parse_semver_tuple(pm.group(1))
                if lo_t >= hi_t or not (lo_t <= pt < hi_t):
                    errors.append(
                        f"README.md:{lineno}: pin 'worldflux-cli=={pm.group(1)}' contradicts range '>={rm.group(1)},<{rm.group(2)}'"
                    )
    return errors


def extract_cli_exit_codes(pkg_root: Path) -> dict[str, int]:
    """Measure live diff and verify-conversion exit codes and read lineage/delivery EXIT maps, failing closed if missing."""
    src_dir = pkg_root / "src"
    use_pkg_src = (src_dir / "worldflux_cli" / "cli.py").is_file()
    orig_sys_path = list(sys.path)
    saved_mods: dict[str, Any] = {}
    try:
        if use_pkg_src:
            for name in list(sys.modules):
                if name == "worldflux_cli" or name.startswith("worldflux_cli."):
                    saved_mods[name] = sys.modules.pop(name)
            sys.path.insert(0, str(src_dir))
        from worldflux_cli import cli as _cli_mod
        from worldflux_cli import conversion as _conv_mod
        from worldflux_cli import delivery as _del_mod
        from worldflux_cli import lineage as _lin_mod
        from worldflux_cli.samples import build_warehouse_mcap_bytes as _build_mcap

        codes: dict[str, int] = {}
        with TemporaryDirectory() as td:
            p = Path(td).resolve()
            base = p / "base.jsonl"
            reg = p / "reg.jsonl"
            inc = p / "inc.jsonl"
            base.write_text(
                json.dumps({"tick": 0, "timestamp": 0.0, "calibration_id": "cal-1", "clearance_m": 2.0, "speed_mps": 0.5}) + "\n"
                + json.dumps({"tick": 1, "timestamp": 0.1, "calibration_id": "cal-1", "clearance_m": 2.0, "speed_mps": 0.5}) + "\n",
                encoding="utf-8",
            )
            reg.write_text(
                json.dumps({"tick": 0, "timestamp": 0.0, "calibration_id": "cal-1", "clearance_m": 0.05, "speed_mps": 0.5}) + "\n"
                + json.dumps({"tick": 1, "timestamp": 0.1, "calibration_id": "cal-1", "clearance_m": 0.05, "speed_mps": 0.5}) + "\n",
                encoding="utf-8",
            )
            inc.write_text(
                json.dumps({"tick": 0, "timestamp": 0.0, "calibration_id": "cal-2", "clearance_m": 2.0, "speed_mps": 0.5}) + "\n"
                + json.dumps({"tick": 1, "timestamp": 0.1, "calibration_id": "cal-2", "clearance_m": 2.0, "speed_mps": 0.5}) + "\n",
                encoding="utf-8",
            )
            parser = _cli_mod.build_parser()
            for key, cand in (("diff_regression", reg), ("diff_incomparable", inc)):
                args = parser.parse_args(
                    ["diff", str(base), str(cand), "--fail-on", "regression-or-incomparable", "--format", "json"]
                )
                with contextlib.redirect_stdout(io.StringIO()):
                    codes[key] = int(args.func(args))

            conv_src = p / "conv_src.jsonl"
            conv_match = p / "conv_match.jsonl"
            conv_mismatch = p / "conv_mismatch.jsonl"
            conv_rules = p / "conv_rules.json"
            conv_mcap = p / "conv_mcap.mcap"
            conv_mcap_rules = p / "conv_mcap_rules.json"
            base_row = {
                "episode_index": 0,
                "frame_index": 0,
                "timestamp_ns": 1000,
                "action": [0.1],
                "observation.state": [0.2],
            }
            conv_src.write_text(json.dumps(base_row) + "\n", encoding="utf-8")
            conv_match.write_text(json.dumps(base_row) + "\n", encoding="utf-8")
            conv_mismatch.write_text(json.dumps({**base_row, "action": [9.9]}) + "\n", encoding="utf-8")
            base_rules = {
                "schemaVersion": "wf-conversion-v1",
                "delivery_id": "probe-01",
                "clock": "absolute",
                "time_atol_ns": 0,
                "action_atol": 0,
                "state_atol": 0,
            }
            conv_rules.write_text(json.dumps(base_rules), encoding="utf-8")
            conv_mcap.write_bytes(_build_mcap())
            conv_mcap_rules.write_text(
                json.dumps(
                    {
                        **base_rules,
                        "mcap_source": {
                            "episode_index": 0,
                            "state_topic": "/missing_state",
                            "action_topic": "/missing_action",
                            "joints": ["j0"],
                            "max_skew_ns": 1000000,
                        },
                    }
                ),
                encoding="utf-8",
            )
            def _py39_strict_zip(*iterables: Any, strict: bool = False) -> Any:
                if not strict:
                    return zip(*iterables)
                lists = [list(it) for it in iterables]
                if lists and len({len(x) for x in lists}) != 1:
                    raise ValueError("zip() argument lengths differ")
                return zip(*lists)

            had_zip = "zip" in _conv_mod.__dict__
            orig_zip = _conv_mod.__dict__.get("zip")
            if sys.version_info < (3, 10):
                _conv_mod.__dict__["zip"] = _py39_strict_zip
            try:
                for expected_verdict, src_p, tgt_p, rule_p in (
                    ("MATCH", conv_src, conv_match, conv_rules),
                    ("MISMATCH", conv_src, conv_mismatch, conv_rules),
                    ("INCOMPLETE", conv_mcap, conv_match, conv_mcap_rules),
                ):
                    res = _conv_mod.verify_conversion(src_p, tgt_p, rule_p)
                    if res.get("verdict") != expected_verdict:
                        raise RuntimeError(
                            f"conversion probe expected verdict {expected_verdict!r}, got {res.get('verdict')!r}"
                        )
                    codes[f"conversion_{expected_verdict}"] = int(res["exit_code"])
            finally:
                if sys.version_info < (3, 10):
                    if had_zip:
                        _conv_mod.__dict__["zip"] = orig_zip
                    else:
                        _conv_mod.__dict__.pop("zip", None)

        raw_lin_exits = getattr(_lin_mod, "EXITS", None)
        if isinstance(raw_lin_exits, dict):
            for key, val in raw_lin_exits.items():
                if isinstance(key, str) and type(val) is int:
                    codes[f"lineage_{key.upper()}"] = val
        raw_del_exits = getattr(_del_mod, "EXIT", None)
        if isinstance(raw_del_exits, dict):
            for key, val in raw_del_exits.items():
                if isinstance(key, str) and type(val) is int:
                    codes[f"accept_{key.upper()}"] = val
        from worldflux_cli import cli_errors as _cli_err_mod
        from worldflux_cli import input_contract as _ic_mod

        had_err_env = "WORLDFLUX_ERROR_EXIT_CODE" in os.environ
        orig_err_env = os.environ.pop("WORLDFLUX_ERROR_EXIT_CODE", None)
        try:
            codes["error_default"] = int(_cli_err_mod._resolve_error_exit_code())
        finally:
            if had_err_env and orig_err_env is not None:
                os.environ["WORLDFLUX_ERROR_EXIT_CODE"] = orig_err_env
        if _cli_err_mod.__file__:
            err_src = read_text(Path(_cli_err_mod.__file__))
            rng_m = re.search(r"if\s+(\d+)\s*<=\s*code\s*<=\s*(\d+)\s*:", err_src)
            if rng_m:
                codes["error_min"] = int(rng_m.group(1))
                codes["error_max"] = int(rng_m.group(2))
        raw_ic_exits = getattr(_ic_mod, "_EXIT_CODES", None)
        if isinstance(raw_ic_exits, dict):
            for key, val in raw_ic_exits.items():
                if isinstance(key, str) and type(val) is int:
                    codes[f"check_input_{key.upper()}"] = val
    finally:
        if use_pkg_src:
            sys.path[:] = orig_sys_path
            for name in list(sys.modules):
                if name == "worldflux_cli" or name.startswith("worldflux_cli."):
                    sys.modules.pop(name, None)
            sys.modules.update(saved_mods)

    required = (
        "diff_regression",
        "diff_incomparable",
        "lineage_VERIFIED",
        "lineage_RECORDED",
        "lineage_BROKEN",
        "lineage_INCOMPLETE",
        "accept_ACCEPT",
        "accept_REJECT",
        "accept_INCOMPLETE",
        "accept_REVIEW",
        "conversion_MATCH",
        "conversion_MISMATCH",
        "conversion_INCOMPLETE",
        "error_default",
        "error_min",
        "error_max",
        "check_input_PASS",
        "check_input_FAIL",
        "check_input_INDETERMINATE",
    )
    missing = [k for k in required if k not in codes]
    if missing or codes["diff_regression"] <= 0 or codes["diff_incomparable"] <= 0 or codes["error_default"] <= 0:
        raise RuntimeError(
            f"failed to extract required CLI exit codes from {pkg_root}: missing={missing}, codes={codes}"
        )
    return codes


def extract_protocol_limits(pkg_root: Path) -> dict[str, int]:
    """Extract delivery, input-contract, and lineage protocol limits directly from code."""
    src_dir = pkg_root / "src"
    use_pkg_src = (src_dir / "worldflux_cli" / "delivery.py").is_file()
    orig_sys_path = list(sys.path)
    saved_mods: dict[str, Any] = {}
    try:
        if use_pkg_src:
            for name in list(sys.modules):
                if name == "worldflux_cli" or name.startswith("worldflux_cli."):
                    saved_mods[name] = sys.modules.pop(name)
            sys.path.insert(0, str(src_dir))
        from worldflux_cli import delivery as _del_mod
        from worldflux_cli import input_contract as _ic_mod
        from worldflux_cli import lineage as _lin_mod

        del_src = read_text(Path(_del_mod.__file__)) if _del_mod.__file__ else ""
        has_2x_entries = bool(re.search(r"\b2\s*\*\s*MAX_FILES\b", del_src))
        raw = {
            "delivery_max_files": int(_del_mod.MAX_FILES),
            "delivery_max_entries": (2 * int(_del_mod.MAX_FILES)) if has_2x_entries else -1,
            "delivery_max_rows": int(_del_mod.MAX_ROWS),
            "delivery_max_line_mib": int(_del_mod.MAX_LINE) // (1024 * 1024),
            "delivery_max_batch_gib": int(_del_mod.MAX_BATCH) // (1024**3),
            "delivery_max_document_mib": int(_del_mod.MAX_DOCUMENT) // (1024 * 1024),
            "input_contract_max_mib": int(_ic_mod.MAX_INPUT_BYTES) // (1024 * 1024),
            "lineage_max_hops": int(_lin_mod.MAX_HOPS),
            "lineage_max_evidence_mib": int(_lin_mod.MAX_EVIDENCE) // (1024 * 1024),
        }
    finally:
        if use_pkg_src:
            sys.path[:] = orig_sys_path
            for name in list(sys.modules):
                if name == "worldflux_cli" or name.startswith("worldflux_cli."):
                    sys.modules.pop(name, None)
            sys.modules.update(saved_mods)

    bad = [k for k, v in raw.items() if v <= 0]
    if bad:
        raise RuntimeError(f"invalid non-positive protocol limits from {pkg_root}: {bad} ({raw})")
    return raw


def check_protocol_limits(
    label: str,
    text: str,
    proto_limits: dict[str, int],
    *,
    require_all: bool = False,
) -> list[str]:
    """Flag delivery, input-contract, and lineage protocol limit mismatches against live code."""
    if not proto_limits:
        return []
    ignore_map, _ = parse_ignore_directives(text)
    errors: list[str] = []
    seen_keys: set[str] = set()
    specs: tuple[tuple[str, str, str, re.Pattern[str]], ...] = (
        ("delivery_max_files", "delivery.py MAX_FILES", "", re.compile(r"\bLimits\s+include\s+(\d[\d,]*)\s+files\b", re.IGNORECASE)),
        ("delivery_max_entries", "delivery.py 2*MAX_FILES", " entries", re.compile(r"\b(\d[\d,]*)\s+total\s+entries\b", re.IGNORECASE)),
        ("delivery_max_batch_gib", "delivery.py MAX_BATCH", " GiB", re.compile(r"\b(\d+)\s*GiB\s+per\s+lot\b", re.IGNORECASE)),
        ("input_contract_max_mib", "input_contract.py MAX_INPUT_BYTES", " MiB", re.compile(r"\b(\d+)\s*MiB\s+limit\s+per\s+recording\b", re.IGNORECASE)),
        ("input_contract_max_mib", "input_contract.py MAX_INPUT_BYTES", " MiB", re.compile(r"\b(\d+)\s*MiB\s+input\s+limit\s+per\s+MCAP\b", re.IGNORECASE)),
        ("input_contract_max_mib", "input_contract.py MAX_INPUT_BYTES", " MiB", re.compile(r"\bGiB\s+per\s+lot,\s*(\d+)\s*MiB\s+per\s+file\b", re.IGNORECASE)),
        ("input_contract_max_mib", "input_contract.py MAX_INPUT_BYTES", " MiB", re.compile(r"\bInput\s+budgets\s+per\s+side\s+include\s+(\d+)\s*MiB\s+per\s+file\b", re.IGNORECASE)),
        ("delivery_max_rows", "delivery.py MAX_ROWS", " frames", re.compile(r"\b(\d[\d,]*)\s+trajectory\s+frames\b", re.IGNORECASE)),
        ("delivery_max_line_mib", "delivery.py MAX_LINE", " MiB", re.compile(r"\b(\d+)\s*MiB\s+per\s+JSONL\s+line\b", re.IGNORECASE)),
        ("lineage_max_hops", "lineage.py MAX_HOPS", "", re.compile(r"\bconsecutively\s+through\s+0*(\d+)\b", re.IGNORECASE)),
        ("delivery_max_document_mib", "delivery.py MAX_DOCUMENT", " MiB", re.compile(r"\b(\d+)\s*MiB\s+per\s+receipt\b", re.IGNORECASE)),
        ("lineage_max_evidence_mib", "lineage.py MAX_EVIDENCE", " MiB", re.compile(r"\b(\d+)\s*MiB\s+combined\b", re.IGNORECASE)),
    )
    for key, src_label, unit, pat in specs:
        expected = proto_limits.get(key)
        if expected is None:
            continue
        for m in pat.finditer(text):
            seen_keys.add(key)
            val = int(m.group(1).replace(",", ""))
            if val != expected:
                lineno = text[: m.start()].count("\n") + 1
                if _is_line_ignored(ignore_map, lineno, "limits"):
                    continue
                errors.append(
                    f"{label}:{lineno}: {key} claims {val}{unit}, {src_label} is {expected}{unit}"
                )
    if require_all:
        for key in (
            "delivery_max_files",
            "delivery_max_entries",
            "delivery_max_batch_gib",
            "input_contract_max_mib",
            "delivery_max_rows",
            "delivery_max_line_mib",
            "lineage_max_hops",
            "delivery_max_document_mib",
            "lineage_max_evidence_mib",
        ):
            if key in proto_limits and key not in seen_keys:
                errors.append(f"{label}: missing protocol limit claim for {key} (expected {proto_limits[key]})")
    return errors


_NON_MCP_TOOL_IDS = frozenset(
    {
        "worldflux_cli",
        "worldflux_core",
        "worldflux_interaction",
        "worldflux_sdk",
        "worldflux_test_policy",
        "worldflux_safety",
    }
)
_NON_MCP_TOOL_PREFIXES = ("worldflux_neural_", "worldflux_3d_")
_MCP_TOOL_LINE_MARKER_RE = re.compile(
    r"(?:tools/list|\bten\s+tools\b|\b\d+\s+local\s+verification\s+tools\b|\bworldflux_audit\b|\bMCP_TOOLS\b)",
    re.IGNORECASE,
)


def check_mcp_tool_names(
    label: str,
    text: str,
    expected_names: list[str],
    *,
    require_all: bool = False,
) -> list[str]:
    """Verify MCP tool names referenced in docs match mcp_server.MCP_TOOLS."""
    if not expected_names:
        return []
    errors: list[str] = []
    expected_set = set(expected_names)
    if require_all:
        for name in expected_names:
            if not re.search(rf"\b{re.escape(name)}\b", text):
                errors.append(f"{label}: missing MCP tool name {name!r} from mcp_server.MCP_TOOLS")
    for lineno, line in enumerate(text.splitlines(), start=1):
        if not _MCP_TOOL_LINE_MARKER_RE.search(line):
            continue
        for tm in re.finditer(r"\b(worldflux_[a-z0-9_]+)\b", line):
            tok = tm.group(1)
            if tok in expected_set or tok in _NON_MCP_TOOL_IDS or tok.startswith(_NON_MCP_TOOL_PREFIXES):
                continue
            errors.append(f"{label}:{lineno}: unknown MCP tool name {tok!r} not in mcp_server.MCP_TOOLS")
    return errors


def check_mcp_tool_count(label: str, text: str, mcp_tool_count: int | None) -> list[str]:
    """Flag numeric or English word-form MCP tool count mismatches."""
    if mcp_tool_count is None or mcp_tool_count <= 0:
        return []
    ignore_map, _ = parse_ignore_directives(text)
    errors: list[str] = []
    for m in _MCP_TOOL_COUNT_RE.finditer(text):
        val = int(m.group(1) or m.group(2))
        if val != mcp_tool_count:
            lineno = text[: m.start()].count("\n") + 1
            if _is_line_ignored(ignore_map, lineno, "limits"):
                continue
            errors.append(f"{label}:{lineno}: claims {val} MCP tools, code has {mcp_tool_count}")
    for wm in _MCP_TOOL_WORD_RE.finditer(text):
        word = next(g for g in wm.groups() if g is not None).lower()
        val = WORD_TO_INT.get(word)
        if val is not None and val != mcp_tool_count:
            lineno = text[: wm.start()].count("\n") + 1
            if _is_line_ignored(ignore_map, lineno, "limits"):
                continue
            errors.append(f"{label}:{lineno}: claims {word} ({val}) MCP tools, code has {mcp_tool_count}")
    return errors


def extract_cyclonedx_spec_version(pkg_root: Path) -> str:
    """Extract CycloneDX specVersion directly from cli.py SBOM emitter."""
    cli_py = pkg_root / "src/worldflux_cli/cli.py"
    text = read_text(cli_py)
    m = re.search(r'"bomFormat"\s*:\s*"CycloneDX".*?"specVersion"\s*:\s*"([^"]+)"', text, re.DOTALL)
    if not m:
        raise RuntimeError(f"failed to extract CycloneDX specVersion from {cli_py}")
    return m.group(1)


def check_cyclonedx_version(label: str, text: str, expected_spec: str) -> list[str]:
    """Flag CycloneDX X.Y mentions disagreeing with cli.py specVersion."""
    if not expected_spec:
        return []
    ignore_map, _ = parse_ignore_directives(text)
    errors: list[str] = []
    for m in re.finditer(r"\bCycloneDX\s+(\d+\.\d+)\b", text, re.IGNORECASE):
        found = m.group(1)
        if found != expected_spec:
            lineno = text[: m.start()].count("\n") + 1
            if _is_line_ignored(ignore_map, lineno, "version"):
                continue
            errors.append(f"{label}:{lineno}: CycloneDX claims {found}, cli.py emits {expected_spec}")
    return errors


def check_exit_code_claims(
    label: str,
    text: str,
    exit_codes: dict[str, int],
    *,
    require_incomparable_claim: bool = False,
    require_regression_claim: bool = False,
) -> list[str]:
    """Flag diff/lineage/accept/conversion/check-input/error exit code claims disagreeing with live code."""
    if not exit_codes:
        return []
    ignore_map, _ = parse_ignore_directives(text)
    errors: list[str] = []
    norm_text = re.sub(r"</?(?:code|strong|span|em|b|i|td|th)\b[^>]*>|\\?`|\*\*", " ", html.unescape(text), flags=re.IGNORECASE)
    diff_reg = exit_codes.get("diff_regression")
    diff_inc = exit_codes.get("diff_incomparable")
    err_def = exit_codes.get("error_default")
    err_min = exit_codes.get("error_min")
    err_max = exit_codes.get("error_max")
    saw_reg = False
    saw_inc = False

    def _skip_match(match: re.Match[str]) -> bool:
        lineno = norm_text[: match.start()].count("\n") + 1
        if _is_line_ignored(ignore_map, lineno, "exit"):
            return True
        pre_err = norm_text[max(0, match.start() - 30) : match.start()]
        if "WORLDFLUX_ERROR_EXIT_CODE" in match.group(0) or "WORLDFLUX_ERROR_EXIT_CODE" in pre_err:
            return True
        pre_cer = norm_text[max(0, match.start() - 45) : match.start()].lower()
        return "cerulion" in pre_cer

    def _emit_exit(pos: int, msg: str) -> None:
        lineno = norm_text[:pos].count("\n") + 1
        if not _is_line_ignored(ignore_map, lineno, "exit"):
            errors.append(f"{label}:{lineno}: {msg}")

    if diff_reg is not None:
        for pat in _REGRESSION_EXIT_PATTERNS:
            for m in pat.finditer(norm_text):
                if _skip_match(m):
                    continue
                code = int(m.group(1))
                if _NEGATED_EXIT_COND_RE.search(m.group(0)):
                    if code != 0:
                        _emit_exit(m.start(), f"clean/no-regression exit code claims {code}, expected 0")
                    continue
                saw_reg = True
                if code != diff_reg:
                    _emit_exit(m.start(), f"regression exit code claims {code}, CLI returns {diff_reg}")
    if diff_inc is not None:
        for pat in _INCOMPARABLE_EXIT_PATTERNS:
            for m in pat.finditer(norm_text):
                if _skip_match(m):
                    continue
                code = int(m.group(1))
                if _NEGATED_EXIT_COND_RE.search(m.group(0)):
                    if code != 0:
                        _emit_exit(m.start(), f"comparable exit code claims {code}, expected 0")
                    continue
                saw_inc = True
                if code != diff_inc:
                    _emit_exit(m.start(), f"incomparable exit code claims {code}, CLI returns {diff_inc}")
    for pm in _DIFF_PAIR_EXIT_RE.finditer(norm_text):
        r_code, i_code = int(pm.group(1)), int(pm.group(2))
        saw_reg = True
        saw_inc = True
        if diff_reg is not None and r_code != diff_reg:
            _emit_exit(pm.start(), f"3-State Diff regression exit claims {r_code}, CLI returns {diff_reg}")
        if diff_inc is not None and i_code != diff_inc:
            _emit_exit(pm.start(), f"3-State Diff incomparable exit claims {i_code}, CLI returns {diff_inc}")
    for sp_pat in (_DIFF_TRIPLE_EXIT_RE, _DIFF_SLASH_EXIT_RE, _EXIT_SLASH_EXIT_RE):
        for pm in sp_pat.finditer(norm_text):
            if _skip_match(pm):
                continue
            r_code, i_code = int(pm.group(1)), int(pm.group(2))
            saw_reg = True
            saw_inc = True
            if diff_reg is not None and r_code != diff_reg:
                _emit_exit(pm.start(), f"regression exit code claims {r_code}, CLI returns {diff_reg}")
            if diff_inc is not None and i_code != diff_inc:
                _emit_exit(pm.start(), f"incomparable exit code claims {i_code}, CLI returns {diff_inc}")
    if require_regression_claim and diff_reg is not None and not saw_reg:
        errors.append(f"{label}: missing regression exit code claim (expected {diff_reg})")
    if require_incomparable_claim and diff_inc is not None and not saw_inc:
        errors.append(f"{label}: missing INCOMPARABLE exit code claim (expected {diff_inc})")
    if err_def is not None:
        for em in _ERROR_DEFAULT_INLINE_RE.finditer(norm_text):
            code = int(em.group(1))
            if code != err_def:
                _emit_exit(em.start(), f"default error exit code claims {code}, cli_errors.py returns {err_def}")
        for etm in _ERROR_DEFAULT_TABLE_RE.finditer(norm_text):
            code = int(etm.group(1))
            if code != err_def:
                _emit_exit(etm.start(), f"default error exit code claims {code}, cli_errors.py returns {err_def}")
        for epat in _ERROR_DEFAULT_EXTRA_PATTERNS:
            for em in epat.finditer(norm_text):
                code = int(em.group(1))
                if code != err_def:
                    _emit_exit(em.start(), f"default error exit code claims {code}, cli_errors.py returns {err_def}")
    if err_min is not None and err_max is not None:
        for rm in _ERROR_RANGE_RE.finditer(norm_text):
            lo = int(rm.group(1) or rm.group(3))
            hi = int(rm.group(2) or rm.group(4))
            if (lo, hi) != (err_min, err_max):
                _emit_exit(
                    rm.start(),
                    f"WORLDFLUX_ERROR_EXIT_CODE range claims {lo}..{hi}, cli_errors.py allows {err_min}..{err_max}",
                )
    ic_pass = exit_codes.get("check_input_PASS")
    ic_fail = exit_codes.get("check_input_FAIL")
    ic_ind = exit_codes.get("check_input_INDETERMINATE")
    if ic_pass is not None and ic_fail is not None and ic_ind is not None:
        for cm in _CHECK_INPUT_EXITS_RE.finditer(norm_text):
            got = (int(cm.group(1)), int(cm.group(2)), int(cm.group(3)))
            if got != (ic_pass, ic_fail, ic_ind):
                _emit_exit(
                    cm.start(),
                    f"check-input exits claim {got}, input_contract.py returns {(ic_pass, ic_fail, ic_ind)}",
                )
    for domain, source_name, pat in (
        ("lineage", "lineage.py", _LINEAGE_TABLE_EXIT_RE),
        ("accept", "delivery.py", _ACCEPT_TABLE_EXIT_RE),
        ("conversion", "conversion.py", _CONVERSION_TABLE_EXIT_RE),
    ):
        for tm in pat.finditer(norm_text):
            verdict = tm.group(1).upper()
            code = int(tm.group(2))
            expected = exit_codes.get(f"{domain}_{verdict}")
            if expected is not None and code != expected:
                _emit_exit(tm.start(), f"{domain} {verdict} exit claims {code}, {source_name} returns {expected}")
    for im in _INCOMPLETE_TABLE_EXIT_RE.finditer(norm_text):
        code = int(im.group(2))
        domain, source_name = _resolve_incomplete_domain(norm_text, im.start())
        expected = exit_codes.get(f"{domain}_INCOMPLETE")
        if expected is not None and code != expected:
            _emit_exit(im.start(), f"{domain} INCOMPLETE exit claims {code}, {source_name} returns {expected}")
    for domain, source_name, pat in (
        ("lineage", "lineage.py", _LINEAGE_INLINE_EXIT_RE),
        ("accept", "delivery.py", _ACCEPT_INLINE_EXIT_RE),
        ("conversion", "conversion.py", _CONVERSION_INLINE_EXIT_RE),
    ):
        for lm in pat.finditer(norm_text):
            verdict = lm.group(1).upper()
            code = int(lm.group(2) or lm.group(3))
            expected = exit_codes.get(f"{domain}_{verdict}")
            if expected is not None and code != expected:
                _emit_exit(lm.start(), f"{domain} {verdict} exit claims {code}, {source_name} returns {expected}")
    for im in _INCOMPLETE_INLINE_EXIT_RE.finditer(norm_text):
        code = int(im.group(2) or im.group(3))
        domain, source_name = _resolve_incomplete_domain(norm_text, im.start())
        expected = exit_codes.get(f"{domain}_INCOMPLETE")
        if expected is not None and code != expected:
            _emit_exit(im.start(), f"{domain} INCOMPLETE exit claims {code}, {source_name} returns {expected}")
    return errors


def check_readme_numeric_and_exit_claims(
    label: str,
    text: str,
    limits: dict[str, int],
    *,
    mcp_tool_count: int | None = None,
    exit_codes: dict[str, int] | None = None,
    require_exit_claims: bool = False,
) -> list[str]:
    """Check paraphrased README frame quota, MCP tool count, and exit-code claims."""
    ignore_map, _ = parse_ignore_directives(text)
    errors: list[str] = []
    expected_frames = limits.get("frames", 0)
    for m in _FIVE_DIGIT_FRAMES_RE.finditer(text):
        raw_num = (m.group(1) or m.group(2)).lower()
        val = int(raw_num[:-1]) * 1000 if raw_num.endswith("k") else int(raw_num.replace(",", ""))
        if expected_frames > 0 and val != expected_frames:
            lineno = text[: m.start()].count("\n") + 1
            if _is_line_ignored(ignore_map, lineno, "limits"):
                continue
            errors.append(f"{label}:{lineno}: claims {m.group(0)!r} frame quota, code has {expected_frames:,}")
    errors.extend(check_mcp_tool_count(label, text, mcp_tool_count))
    errors.extend(
        check_exit_code_claims(
            label,
            text,
            exit_codes or {},
            require_incomparable_claim=require_exit_claims,
            require_regression_claim=require_exit_claims,
        )
    )
    return errors


def check_browser_limit_claims(label: str, text: str, browser_limit_mib: int) -> list[str]:
    """Flag numeric browser per-file MiB limits disagreeing with MAX_BROWSER_ROLLOUT_BYTES."""
    if browser_limit_mib <= 0:
        return []
    ignore_map, _ = parse_ignore_directives(text)
    errors: list[str] = []
    seen_hits: set[tuple[int, int]] = set()
    browser_ctx_re = re.compile(r"\b(?:browser|/audit|inspector|wasm|ram|client-side)\b", re.IGNORECASE)
    non_browser_re = re.compile(r"\b(?:cli|wflux|local|native|raw|uncompressed|delivery|conversion|lot|per\s+side|receipt|input\s+budgets?)\b", re.IGNORECASE)
    sub_sep_re = re.compile(r"[,;\n]|\b(?:while|whereas|vs\.?|versus)\b|一方|に対し", re.IGNORECASE)

    def _subclause(pos: int, end: int) -> str:
        lo = 0
        for sm in sub_sep_re.finditer(text[:pos]):
            lo = sm.end()
        hi_m = sub_sep_re.search(text[end:])
        hi = (end + hi_m.start()) if hi_m else len(text)
        return text[lo:hi]

    for m in _BROWSER_LIMIT_RE.finditer(text):
        val = int(m.group(1) or m.group(2))
        if val == browser_limit_mib:
            continue
        sub = _subclause(m.start(), m.end())
        if non_browser_re.search(sub) and not browser_ctx_re.search(sub):
            continue
        lineno = text[: m.start()].count("\n") + 1
        if _is_line_ignored(ignore_map, lineno, "limits"):
            continue
        if (lineno, val) not in seen_hits:
            seen_hits.add((lineno, val))
            errors.append(
                f"{label}:{lineno}: browser per-file limit claims {val} MiB, code has {browser_limit_mib} MiB"
            )
    for m in re.finditer(r"`?(\d+)\s*MiB`?\s+per\s+file\b", text, re.IGNORECASE):
        val = int(m.group(1))
        if val == browser_limit_mib:
            continue
        sub = _subclause(m.start(), m.end())
        if browser_ctx_re.search(sub) and not non_browser_re.search(sub):
            lineno = text[: m.start()].count("\n") + 1
            if _is_line_ignored(ignore_map, lineno, "limits"):
                continue
            if (lineno, val) not in seen_hits:
                seen_hits.add((lineno, val))
                errors.append(
                    f"{label}:{lineno}: browser per-file limit claims {val} MiB, code has {browser_limit_mib} MiB"
                )
    return errors


def check_example_script_refs(label: str, text: str, pkg_root: Path) -> list[str]:
    """Verify `python examples/*.py` references exist when pkg_root ships an examples/ script dir."""
    ex_dir = pkg_root / "examples"
    if not ex_dir.is_dir() or not any(ex_dir.glob("*.py")):
        return []
    errors: list[str] = []
    for m in re.finditer(r"\bpython3?\s+(examples/[A-Za-z0-9_./-]+\.py)\b", text):
        rel_ref = m.group(1)
        if not (pkg_root / rel_ref).is_file():
            lineno = text[: m.start()].count("\n") + 1
            errors.append(f"{label}:{lineno}: referenced example script '{rel_ref}' does not exist")
    return errors


def check_stale_cli_versions(
    label: str,
    text: str,
    current_version: str,
    *,
    allowed_min_versions: set[str] | None = None,
    strict_all_versions: bool = False,
) -> list[str]:
    """Flag stale CLI version references across all majors, with strict core-surface coverage."""
    ignore_map, _ = parse_ignore_directives(text)
    errors: list[str] = []
    seen_hits: set[tuple[int, str]] = set()
    cur_major = int(current_version.split(".", 1)[0])
    allowed = allowed_min_versions or set()

    def _record(pos: int, found: str, snippet: str, msg: str) -> None:
        lineno = text[:pos].count("\n") + 1
        if _is_line_ignored(ignore_map, lineno, "version"):
            return
        if (lineno, found) in seen_hits:
            return
        seen_hits.add((lineno, found))
        errors.append(f"{label}:{lineno}: {msg} {snippet!r} (expected {current_version})")

    for vm in _WHEEL_FILENAME_VER_RE.finditer(text):
        found = vm.group(1)
        if found == current_version:
            continue
        clause_lower = _tight_clause_bounds(text, vm.start(), vm.end()).lower()
        if found == "2.6.3" and any(tok in clause_lower for tok in _LEGACY_V2_CLAUSE_TOKENS):
            continue
        _record(vm.start(1), found, vm.group(0), "stale wheel filename version")

    for vm in STALE_CLI_V2_PAREN_RE.finditer(text):
        found = vm.group(1)
        if found != "2.6.3":
            _record(vm.start(), found, vm.group(0), "stale present-tense CLI reference")

    for vm in _HEADING_VER_RE.finditer(text):
        found = vm.group(1)
        if found != current_version:
            _record(vm.start(), found, vm.group(0), "stale heading version")

    for vm in _CURRENT_RELEASE_RE.finditer(text):
        found = vm.group(1)
        if found != current_version:
            _record(vm.start(), found, vm.group(0), "stale release claim")

    for vm in _CONTEXT_CLI_VER_RE.finditer(text):
        found = vm.group(1)
        if found == current_version:
            continue
        v_start = vm.start(1)
        v_end = vm.end(1)
        pre_op = text[max(0, v_start - 3) : v_start]
        op = "==" if "==" in pre_op else (">=" if ">=" in pre_op else ("@" if pre_op.endswith("@") else ""))
        if not _is_exempt_version_hit(text, v_start, v_end, found, op, cur_major, allowed, strict_all_versions=strict_all_versions):
            _record(v_start, found, vm.group(0), "stale CLI context version")

    for vm in _BROAD_CLI_VER_RE.finditer(text):
        op, found = vm.group(1) or "", vm.group(2)
        if found == current_version:
            continue
        v_start = vm.start(2)
        v_end = vm.end(2)
        if not _is_exempt_version_hit(
            text, v_start, v_end, found, op, cur_major, allowed, strict_all_versions=strict_all_versions
        ):
            _record(v_start, found, vm.group(0), "stale current CLI reference")

    if strict_all_versions:
        for vm in _SEMVER_ANY_RE.finditer(text):
            found = vm.group(2)
            if found == current_version:
                continue
            v_start = vm.start(1)
            v_end = vm.end(1)
            pre_op = text[max(0, v_start - 4) : v_start]
            op = "==" if "==" in pre_op else (">=" if ">=" in pre_op else ("@" if pre_op.rstrip().endswith("@") else ""))
            if not _is_exempt_version_hit(text, v_start, v_end, found, op, cur_major, allowed, strict_all_versions=True):
                _record(v_start, found, vm.group(0), "stale unclassified version reference")
    return errors


def check_cli_readme_intro_version(label: str, text: str, current_version: str) -> list[str]:
    """Ensure standalone v<major>.x.y version mentions in the top 20 lines of CLI README match current_version."""
    ignore_map, _ = parse_ignore_directives(text)
    errors: list[str] = []
    cur_major = current_version.split(".", 1)[0]
    intro_re = re.compile(rf"\bv({re.escape(cur_major)}\.\d+\.\d+)\b")
    for lineno, line in enumerate(text.splitlines()[:20], start=1):
        if _is_line_ignored(ignore_map, lineno, "version"):
            continue
        for vm in intro_re.finditer(line):
            if vm.group(1) != current_version:
                errors.append(
                    f"{label}:{lineno}: stale intro CLI version 'v{vm.group(1)}' (expected v{current_version})"
                )
    return errors


_CDR_FUTURE_PREFIX_RE = re.compile(
    r"\b(?:plan(?:s|ning|ned)?\s+to|roadmap(?:\s*[:—-])?|target(?:s|ing)?\s+(?:support\s+for\s+)?"
    r"|aim(?:s|ing)?\s+to|future|upcoming|expanding\s+to|grow(?:ing)?\s+to"
    r"|will\s+(?:add|expand\s+to|grow\s+to|soon\s+(?:add|support)))\b",
    re.IGNORECASE,
)
_UNKNOWN_SCHEMA_NEGATED_RE = re.compile(
    r"(?:\b(?:not\s+(?:decoded|supported|parsed|handled|included|evaluated|covered)"
    r"|not\s+yet\s+(?:decoded|supported|parsed)"
    r"|unsupported|unparsed|skipped|ignored|omitted|excluded|outside\s+(?:the\s+)?scope"
    r"|(?:does|do)\s+not\s+(?:(?:currently|yet|presently)\s+)?(?:decode|support|parse|handle)"
    r"|cannot\s+(?:decode|parse))\b"
    r"|(?:未対応|非対応|サポート(?:対象)?外|デコード(?:対象)?外|(?:デコード|サポート|対応)(?:されません|しません|しない|していません)))",
    re.IGNORECASE,
)
_SENTENCE_BOUNDARY_RE = re.compile(r"\n|;|\||。|(?<!\be\.g)(?<!\bi\.e)\.(?!\d)\s+")


def _same_sentence_window(text: str, start: int, end: int, radius: int = 90) -> str:
    """Return text around [start, end) clipped to the enclosing sentence or clause."""
    lo = max(0, start - radius)
    hi = min(len(text), end + radius)
    before = text[lo:start]
    last_b = None
    for bm in _SENTENCE_BOUNDARY_RE.finditer(before):
        last_b = bm
    if last_b is not None:
        lo = lo + last_b.end()
    after = text[end:hi]
    first_b = _SENTENCE_BOUNDARY_RE.search(after)
    if first_b is not None:
        hi = end + first_b.start()
    return text[lo:hi]


_CDR_HISTORICAL_CUE_RE = re.compile(
    r"(?:計測時|当時|以前|\b(?:had|originally|previously|earlier)\b|\b(?:in|at|for|as\s+of|before|prior\s+to|until|through)\s+v?[1-9]\d*\.\d+\.\d+)",
    re.IGNORECASE,
)


def check_cdr_and_limits(
    label: str,
    text: str,
    schemas: list[str],
    limits: dict[str, int],
    *,
    require_count: bool = False,
    require_all_schema_names: bool = False,
    require_limits: bool = False,
    require_raw_and_uncompressed: bool = False,
    check_unknown_schemas: bool = False,
    current_version: str | None = None,
) -> list[str]:
    ignore_map, _ = parse_ignore_directives(text)
    errors: list[str] = []
    cdr_count = len(schemas)
    saw_claim = False
    for match in CDR_COUNT_CLAIM_RE.finditer(text):
        if re.search(r"\bROS\s*$", text[max(0, match.start() - 8) : match.start()], re.IGNORECASE):
            continue
        pre_cdr = _same_sentence_window(text, match.start(), match.start(), radius=64)
        if _CDR_FUTURE_PREFIX_RE.search(pre_cdr):
            continue
        sent = _same_sentence_window(text, match.start(), match.end())
        ver_m = re.search(r"(?<![.\d/])v?([1-9]\d*\.\d+\.\d+)(?!\d|\.\d)", sent)
        cue_m = _CDR_HISTORICAL_CUE_RE.search(sent)
        strict_prior = bool(
            re.search(r"\b(?:before|prior\s+to|until)\s+v?[1-9]\d*\.\d+\.\d+", sent, re.IGNORECASE)
        )
        if ver_m and cue_m and (
            strict_prior or current_version is None or ver_m.group(1) != current_version
        ):
            continue
        saw_claim = True
        lineno = text[: match.start()].count("\n") + 1
        if _is_line_ignored(ignore_map, lineno, "cdr"):
            continue
        raw_tok = next(g for g in match.groups() if g is not None)
        claimed = int(raw_tok) if raw_tok.isdigit() else WORD_TO_INT[raw_tok.lower()]
        if claimed != cdr_count:
            errors.append(f"{label}:{lineno}: claims {claimed} ROS 2 CDR schemas, code has {cdr_count}")
    for rpat in (RAW_LIMIT_RE, _RAW_INPUT_UP_TO_RE):
        for m in rpat.finditer(text):
            val_mib = int(m.group(1)) * (1024 if m.group(2).lower() == "gib" else 1)
            if val_mib != limits["raw_mib"]:
                lineno = text[: m.start()].count("\n") + 1
                if _is_line_ignored(ignore_map, lineno, "limits"):
                    continue
                errors.append(
                    f"{label}:{lineno}: claims {m.group(1)} {m.group(2)} raw input limit, code has {limits['raw_mib']} MiB"
                )
    for m in UNCOMP_LIMIT_RE.finditer(text):
        if int(m.group(1)) != limits["uncompressed_mib"]:
            lineno = text[: m.start()].count("\n") + 1
            if _is_line_ignored(ignore_map, lineno, "limits"):
                continue
            errors.append(
                f"{label}:{lineno}: claims {m.group(1)} MiB uncompressed MCAP limit, code has {limits['uncompressed_mib']} MiB"
            )
    for m in CHUNK_LIMIT_RE.finditer(text):
        if int(m.group(1)) != limits["chunk_mib"]:
            pre = text[max(0, m.start() - 20) : m.start()]
            if _CHUNK_WRITE_PREFIX_RE.search(pre):
                continue
            lineno = text[: m.start()].count("\n") + 1
            if _is_line_ignored(ignore_map, lineno, "limits"):
                continue
            errors.append(f"{label}:{lineno}: claims {m.group(1)} MiB chunk limit, code has {limits['chunk_mib']} MiB")
    for m in FRAMES_QUOTA_RE.finditer(text):
        val = int(m.group(1).replace(",", "")) * (1000 if m.group(2) else 1)
        if val != limits["frames"]:
            lineno = text[: m.start()].count("\n") + 1
            if _is_line_ignored(ignore_map, lineno, "limits"):
                continue
            errors.append(f"{label}:{lineno}: claims {m.group(1)}{m.group(2)} frames quota, code has {limits['frames']:,}")

    if require_count and not saw_claim:
        errors.append(f"{label}: missing ROS 2 CDR schema count statement (expected {cdr_count})")
    if require_all_schema_names:
        lower = text.lower()
        for short in schema_short_names(schemas):
            if not re.search(rf"\b{re.escape(short)}\b", lower):
                errors.append(f"{label}: missing ROS 2 CDR schema name '{short}' (expected all {cdr_count})")
    if require_limits or require_raw_and_uncompressed:
        if f"{limits['raw_mib']} MiB" not in text:
            errors.append(f"{label}: missing '{limits['raw_mib']} MiB' raw input limit")
        if f"{limits['uncompressed_mib']} MiB" not in text:
            errors.append(f"{label}: missing '{limits['uncompressed_mib']} MiB' uncompressed MCAP limit")
    if require_limits:
        if f"{limits['chunk_mib']} MiB" not in text:
            errors.append(f"{label}: missing '{limits['chunk_mib']} MiB' chunk limit")
        frames_full = f"{limits['frames']:,}"
        frames_k = f"{limits['frames'] // 1000}k"
        if frames_full not in text and frames_k not in text:
            errors.append(f"{label}: missing '{frames_full}' (or '{frames_k}') frame quota")
    if check_unknown_schemas:
        known_lower = {s.lower() for s in schemas}
        for sm in re.finditer(
            r"\b(?:std_msgs|geometry_msgs|nav_msgs|sensor_msgs|control_msgs|trajectory_msgs)/msg/[A-Za-z0-9_]+\b",
            text,
        ):
            if sm.group(0).lower() not in known_lower:
                if _UNKNOWN_SCHEMA_NEGATED_RE.search(_same_sentence_window(text, sm.start(), sm.end())):
                    continue
                lineno = text[: sm.start()].count("\n") + 1
                if _is_line_ignored(ignore_map, lineno, "cdr"):
                    continue
                errors.append(f"{label}:{lineno}: unknown ROS 2 CDR schema '{sm.group(0)}' not decoded in mcap_parser.py")
    return errors


def _markdown_heading_slugs(markdown: str) -> set[str]:
    slugs: set[str] = set()
    for line in markdown.splitlines():
        m = re.match(r"^#{1,6}\s+(.+?)\s*$", line)
        if not m:
            continue
        slug = re.sub(r"`", "", m.group(1)).lower()
        slug = re.sub(r"[^\w _-]", "", slug, flags=re.UNICODE).strip().replace(" ", "-")
        if slug:
            slugs.add(slug)
    return slugs


def check_relative_links(md_path: Path, root: Path) -> list[str]:
    errors: list[str] = []
    raw_text = read_text(md_path)
    cleaned = re.sub(r"(?:```|~~~).*?(?:```|~~~)", "", raw_text, flags=re.DOTALL)
    cleaned = re.sub(r"`[^`\n]+`", "", cleaned)
    rel = md_path.relative_to(root).as_posix()
    heading_slugs = _markdown_heading_slugs(cleaned)
    for match in re.finditer(r"\[[^\]]*\]\(([^)\s]+)\)", cleaned):
        raw_target = match.group(1)
        if raw_target.startswith(("http://", "https://", "mailto:")):
            continue
        if raw_target.startswith("#"):
            anchor = raw_target[1:]
            if anchor and anchor not in heading_slugs:
                errors.append(f"{rel}: broken internal anchor link -> #{anchor}")
            continue
        target, has_hash, anchor = raw_target.partition("#")
        if target:
            resolved = (md_path.parent / target).resolve()
            if not resolved.exists():
                errors.append(f"{rel}: broken relative link -> {target}")
            elif has_hash and anchor and resolved.is_file() and resolved.suffix.lower() == ".md":
                other_cleaned = re.sub(r"(?:```|~~~).*?(?:```|~~~)", "", read_text(resolved), flags=re.DOTALL)
                if anchor not in _markdown_heading_slugs(other_cleaned):
                    errors.append(f"{rel}: broken cross-file anchor link -> {raw_target}")
    return errors


def check_honesty_and_privacy(label: str, text: str) -> list[str]:
    ignore_map, _ = parse_ignore_directives(text)
    errors: list[str] = []
    for rule_name, pat in BANNED_OVERCLAIM_PATTERNS:
        for hit in pat.finditer(text):
            lineno = text[: hit.start()].count("\n") + 1
            if _is_line_ignored(ignore_map, lineno, "overclaim"):
                continue
            if _OVERCLAIM_NEGATION_RE.search(text[max(0, hit.start() - 36) : hit.start()]):
                continue
            pre_sent = _same_sentence_window(text, hit.start(), hit.start(), radius=96)
            neg_m = None
            for nm in _OVERCLAIM_CLAUSE_NEGATION_RE.finditer(pre_sent):
                neg_m = nm
            if neg_m is not None and not _OVERCLAIM_CONTRAST_RE.search(pre_sent[neg_m.end() :]):
                continue
            errors.append(f"{label}: banned overclaim '{rule_name}': {hit.group(0)!r}")
    raw_hit = RAW_LOG_EMAIL_RE.search(text)
    if raw_hit:
        lineno = text[: raw_hit.start()].count("\n") + 1
        if not _is_line_ignored(ignore_map, lineno, "overclaim"):
            errors.append(f"{label}: raw log email contradiction: {raw_hit.group(0)!r}")
    return errors


def parse_conftest_skip_counts(conftest_path: Path) -> tuple[int, int]:
    tree = ast.parse(read_text(conftest_path), filename=str(conftest_path))
    collect_count = 0
    test_count = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "extend":
            if isinstance(node.func.value, ast.Name) and node.func.value.id == "collect_ignore":
                if node.args and isinstance(node.args[0], (ast.List, ast.Tuple, ast.Set)):
                    collect_count += len(node.args[0].elts)
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "_MONOREPO_ONLY_TESTS":
                    if isinstance(node.value, ast.Call) and node.value.args:
                        arg = node.value.args[0]
                        if isinstance(arg, (ast.Set, ast.List, ast.Tuple)):
                            test_count = len(arg.elts)
    return collect_count, test_count


def discover_markdown_files(base: Path, *, exclude_names: set[str] | None = None) -> list[Path]:
    excluded = exclude_names or set()
    out: list[Path] = []
    for p in sorted(base.rglob("*.md")):
        if not p.is_file() or p.name in excluded:
            continue
        if any(part in SKIP_DIR_PARTS for part in p.relative_to(base).parts):
            continue
        out.append(p)
    return out


def compare_dirs_exact(
    dir_a: Path,
    dir_b: Path,
    label: str,
    *,
    name_a: str = "left",
    name_b: str = "right",
) -> list[str]:
    errors: list[str] = []

    def _collect(base: Path) -> dict[str, Path]:
        out: dict[str, Path] = {}
        for p in sorted(base.rglob("*")):
            if not p.is_file():
                continue
            rel_parts = p.relative_to(base).parts
            if any(part in SKIP_DIR_PARTS or part == ".DS_Store" or part.endswith(".egg-info") for part in rel_parts):
                continue
            out[p.relative_to(base).as_posix()] = p
        return out

    files_a = _collect(dir_a)
    files_b = _collect(dir_b)
    for r in sorted(set(files_a) - set(files_b)):
        errors.append(f"sibling parity [{label}]: only in {name_a}: {r}")
    for r in sorted(set(files_b) - set(files_a)):
        errors.append(f"sibling parity [{label}]: only in {name_b}: {r}")
    for r in sorted(set(files_a) & set(files_b)):
        if sha256_file(files_a[r]) != sha256_file(files_b[r]):
            errors.append(f"sibling parity [{label}]: mismatch in {r}")
    return errors


def _load_cli_mod(pkg_root: Path) -> tuple[Any, Any]:
    src_dir = str(pkg_root / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    import worldflux_cli
    from worldflux_cli.cli import build_parser

    return worldflux_cli, build_parser


def check_prose_flag_claims(label: str, text: str, subcommands: dict[str, Any]) -> list[str]:
    """Validate single backticked CLI flags mentioned alongside a subcommand in prose."""
    ignore_map, _ = parse_ignore_directives(text)
    errors: list[str] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        if _is_line_ignored(ignore_map, lineno, "command"):
            continue
        for pat, flag_idx, cmd_idx in ((_PROSE_FLAG_PASS_RE, 1, 2), (_PROSE_FLAG_ACCEPT_RE, 2, 1)):
            for m in pat.finditer(line):
                flag, subcmd = m.group(flag_idx), m.group(cmd_idx)
                spec = subcommands.get(subcmd)
                if spec is not None and flag not in spec[0]:
                    errors.append(f"{label}:{lineno}: unknown flag '{flag}' for 'wflux {subcmd}'")
    return errors


def _check_cli_readme_core(
    pkg_root: Path,
    readme: str,
    version: str,
    change_date: str,
    schemas: list[str],
    limits: dict[str, int],
    cyclonedx_spec: str,
    pack_count: int | None,
    init_count: int,
    mcp_tool_count: int | None,
    exit_codes: dict[str, int],
    proto_limits: dict[str, int],
    siblings_parent: Path | None,
) -> list[str]:
    errors: list[str] = []
    readme_reqs = [version, "BUSL-1.1", "OSI-approved", "Apache-2.0"]
    if change_date:
        readme_reqs.append(change_date)
    for req in readme_reqs:
        if req not in readme:
            errors.append(f"README.md: missing {req!r}")
    errors.extend(check_cli_readme_intro_version("README.md", readme, version))
    errors.extend(check_current_license_positive("README.md", readme, version, mode="cli_readme"))
    if "wflux mcp" in readme and "--root" not in readme:
        errors.append("README.md: mentions 'wflux mcp' without '--root'")
    if "actions/checkout" in readme and not any(tok in readme.lower() for tok in ("base.sha", "base branch", "base commit")):
        errors.append("README.md: CI example missing base.sha / base commit isolation")
    if "http://worldflux.ai" in readme:
        errors.append("README.md: contains insecure http://worldflux.ai")
    errors.extend(
        check_cdr_and_limits(
            "README.md",
            readme,
            schemas,
            limits,
            require_count=True,
            require_all_schema_names=True,
            require_limits=True,
            check_unknown_schemas=True,
            current_version=version,
        )
    )
    errors.extend(check_cyclonedx_version("README.md", readme, cyclonedx_spec))
    if pack_count is not None:
        errors.extend(check_compliance_pack_count("README.md", readme, pack_count))

    expected_action_tag: str | None = None
    sib_act_dir = resolve_siblings_parent(pkg_root, siblings_parent) / "safety-gate-action"
    if (sib_act_dir / ".git").exists():
        try:
            tp = subprocess.run(
                ["git", "-C", str(sib_act_dir), "tag", "--list", "v[0-9]*.[0-9]*.[0-9]*", "--sort=-v:refname"],
                capture_output=True,
                text=True,
                env=clean_git_env(),
                check=False,
            )
            if tp.returncode == 0 and tp.stdout.strip():
                expected_action_tag = tp.stdout.strip().splitlines()[0].strip()
        except OSError:
            pass
    errors.extend(check_action_badge_pins("README.md", readme, expected_action_tag))
    errors.extend(
        check_readme_numeric_and_exit_claims(
            "README.md",
            readme,
            limits,
            mcp_tool_count=mcp_tool_count,
            exit_codes=exit_codes,
            require_exit_claims=True,
        )
    )
    errors.extend(check_protocol_limits("README.md", readme, proto_limits, require_all=True))
    wheel_counts = extract_wheel_target_counts(pkg_root / ".github/workflows/ci.yml")
    if wheel_counts is not None:
        errors.extend(check_wheel_os_claims("README.md", readme, *wheel_counts, require_claim=True))
    errors.extend(check_license_change_date("README.md", readme, change_date or None))
    errors.extend(check_init_command_count("README.md", readme, init_count))
    return errors


def _resolve_sibling_browser_limit_mib(
    pkg_root: Path,
    siblings_parent: Path | None,
    siblings_from_head: bool,
    sibling_branch: str | None,
) -> int:
    sib_data_dir = resolve_siblings_parent(pkg_root, siblings_parent) / "worldflux-data"
    if not sib_data_dir.is_dir():
        return 0
    wb_rel = "landing-page/app/audit/audit-workbench.tsx"
    wb_text = ""
    if siblings_from_head and (sib_data_dir / ".git").exists():
        with TemporaryDirectory() as wb_td:
            if export_git_head_subset(
                sib_data_dir,
                [wb_rel],
                Path(wb_td),
                preferred_branch=sibling_branch or current_git_branch(pkg_root),
            ):
                wb_f = Path(wb_td) / wb_rel
                if wb_f.is_file():
                    wb_text = read_text(wb_f)
    elif (sib_data_dir / wb_rel).is_file():
        wb_text = read_text(sib_data_dir / wb_rel)
    if wb_text:
        wb_m = re.search(r"MAX_BROWSER_ROLLOUT_BYTES\s*=\s*(\d+)\s*\*\s*1024\s*\*\s*1024", wb_text)
        if wb_m:
            return int(wb_m.group(1))
    return 0


def _check_cli_markdown_files(
    pkg_root: Path,
    md_files: list[Path],
    *,
    version: str,
    min_py: tuple[int, int],
    change_date: str,
    schemas: list[str],
    limits: dict[str, int],
    cyclonedx_spec: str,
    pack_count: int | None,
    init_count: int,
    mcp_tool_count: int | None,
    mcp_tool_names: list[str],
    exit_codes: dict[str, int],
    subcommands: dict[str, Any],
    browser_limit_mib: int,
) -> list[str]:
    errors: list[str] = []
    b_ctx = re.compile(r"\b(?:browser|/audit|inspector|wasm|ram|client-side)\b", re.IGNORECASE)
    nb_ctx = re.compile(r"\b(?:cli|wflux|local|native|raw|uncompressed|delivery|conversion|lot|per\s+side|receipt|input\s+budgets?)\b", re.IGNORECASE)
    for md_path in md_files:
        rel = md_path.relative_to(pkg_root).as_posix()
        text = read_text(md_path)
        ignore_map, _ = parse_ignore_directives(text)
        errors.extend(check_ignore_directives(rel, text))
        for lineno, cmd, is_block in extract_markdown_commands(text):
            if _is_line_ignored(ignore_map, lineno, "command"):
                continue
            errors.extend(validate_command_line(rel, lineno, cmd, subcommands, strict_required=is_block))
        errors.extend(check_prose_flag_claims(rel, text, subcommands))
        errors.extend(check_relative_links(md_path, pkg_root))
        errors.extend(check_example_script_refs(rel, text, pkg_root))
        errors.extend(check_honesty_and_privacy(rel, text))
        errors.extend(check_stale_cli_versions(rel, text, version, strict_all_versions=(rel == "README.md")))
        errors.extend(check_license_accuracy(rel, text))
        errors.extend(check_license_change_date(rel, text, change_date or None))
        errors.extend(check_python_version_claims(rel, text, min_py))
        errors.extend(check_mcp_tool_names(rel, text, mcp_tool_names))
        if browser_limit_mib > 0:
            errors.extend(check_browser_limit_claims(rel, text, browser_limit_mib))
        elif rel == "README.md":
            seen_bmib: list[int] = []
            for bm in _BROWSER_LIMIT_RE.finditer(text):
                bline_lo = text.rfind("\n", 0, bm.start()) + 1
                bline_hi = text.find("\n", bm.end())
                bline = text[bline_lo : (len(text) if bline_hi < 0 else bline_hi)]
                if b_ctx.search(bline) and not nb_ctx.search(bline):
                    if not _is_line_ignored(ignore_map, text[: bm.start()].count("\n") + 1, "limits"):
                        seen_bmib.append(int(bm.group(1) or bm.group(2)))
            for bm2 in re.finditer(r"`?(\d+)\s*MiB`?\s+per\s+file\b", text, re.IGNORECASE):
                bline_lo = text.rfind("\n", 0, bm2.start()) + 1
                bline_hi = text.find("\n", bm2.end())
                bline = text[bline_lo : (len(text) if bline_hi < 0 else bline_hi)]
                if b_ctx.search(bline) and not nb_ctx.search(bline):
                    if not _is_line_ignored(ignore_map, text[: bm2.start()].count("\n") + 1, "limits"):
                        seen_bmib.append(int(bm2.group(1)))
            if len(set(seen_bmib)) > 1:
                errors.append(f"{rel}: inconsistent browser per-file MiB limits in README ({sorted(set(seen_bmib))})")
        if rel != "README.md":
            errors.extend(check_cdr_and_limits(rel, text, schemas, limits, check_unknown_schemas=True, current_version=version))
            errors.extend(check_cyclonedx_version(rel, text, cyclonedx_spec))
            errors.extend(check_init_command_count(rel, text, init_count))
            errors.extend(check_exit_code_claims(rel, text, exit_codes))
            errors.extend(check_mcp_tool_count(rel, text, mcp_tool_count))
            if pack_count is not None:
                errors.extend(check_compliance_pack_count(rel, text, pack_count))
    return errors


def _check_cli_sibling_parity(
    pkg_root: Path,
    siblings_parent: Path | None,
    *,
    require_siblings: bool,
    siblings_from_head: bool,
    sibling_branch: str | None,
) -> list[str]:
    errors: list[str] = []
    parent = resolve_siblings_parent(pkg_root, siblings_parent)
    sib_repo = parent / "worldflux-data"
    mono_pkg = sib_repo / "packages" / "worldflux-cli"
    if not mono_pkg.is_dir():
        msg = f"sibling repo not found at {mono_pkg}"
        if require_siblings:
            errors.append(f"sibling parity: {msg}")
        else:
            print(f"WARNING: {msg}; skipping worldflux-data parity", file=sys.stderr)
        return errors
    parity_files = (
        "README.md",
        "LICENSE",
        "pyproject.toml",
        "examples/curation.md",
        "examples/mcap-interop.md",
        "scripts/verify_doc_truth.py",
        "tests/test_doc_truth_and_cli_contract.py",
    )
    with TemporaryDirectory() as td:
        compare_mono = mono_pkg
        if siblings_from_head and (sib_repo / ".git").exists():
            export_dir = Path(td) / "mono_head"
            export_paths = [
                "packages/worldflux-cli/src",
                "packages/worldflux-cli/rust",
                *(f"packages/worldflux-cli/{p}" for p in parity_files),
            ]
            if export_git_head_subset(
                sib_repo,
                export_paths,
                export_dir,
                preferred_branch=sibling_branch or current_git_branch(pkg_root),
            ):
                compare_mono = export_dir / "packages" / "worldflux-cli"
        errors.extend(
            compare_dirs_exact(pkg_root / "src", compare_mono / "src", "cli/src", name_a="worldflux-cli", name_b="worldflux-data")
        )
        errors.extend(
            compare_dirs_exact(pkg_root / "rust", compare_mono / "rust", "cli/rust", name_a="worldflux-cli", name_b="worldflux-data")
        )
        for rel in parity_files:
            p_here = pkg_root / rel
            p_mono = compare_mono / rel
            if not p_here.is_file() or not p_mono.is_file():
                errors.append(f"sibling parity: missing {rel} (here={p_here.is_file()}, mono={p_mono.is_file()})")
            elif sha256_file(p_here) != sha256_file(p_mono):
                errors.append(f"sibling parity: mismatch in {rel}")
    return errors


def run_checks(
    pkg_root: Path,
    *,
    check_siblings: bool = False,
    siblings_parent: Path | None = None,
    require_siblings: bool = False,
    siblings_from_head: bool = False,
    sibling_branch: str | None = None,
) -> tuple[list[str], int, int]:
    errors: list[str] = []
    worldflux_cli, build_parser = _load_cli_mod(pkg_root)

    version = parse_version(pkg_root / "pyproject.toml")
    min_py = parse_min_python(pkg_root / "pyproject.toml")
    if worldflux_cli.__version__ != version:
        errors.append(f"worldflux_cli.__version__={worldflux_cli.__version__!r} != pyproject.toml {version!r}")

    lic = read_text(pkg_root / "LICENSE")
    try:
        change_date = extract_license_change_date(lic)
    except ValueError as exc:
        errors.append(f"LICENSE: {exc}")
        change_date = ""
    lic_reqs = [f"WorldFlux CLI (worldflux-cli) v{version}", "Business Source License 1.1", "OSI-approved"]
    if change_date:
        lic_reqs.append(f"Change Date: {change_date}")
    for req in lic_reqs:
        if req not in lic:
            errors.append(f"LICENSE: missing {req!r}")

    readme = read_text(pkg_root / "README.md")
    mcap_parser = pkg_root / "src/worldflux_cli/mcap_parser.py"
    schemas = extract_cdr_schemas(mcap_parser)
    limits = extract_mcap_limits(mcap_parser)
    try:
        cyclonedx_spec = extract_cyclonedx_spec_version(pkg_root)
    except Exception as exc:
        errors.append(f"cyclonedx extraction failed: {exc}")
        cyclonedx_spec = ""
    packs_path = pkg_root / "src/worldflux_cli/compliance_packs.py"
    pack_count = extract_compliance_pack_count(packs_path) if packs_path.is_file() else None
    subcommands = extract_subcommands(build_parser())
    init_count = sum(1 for name in subcommands if name.startswith("init-"))
    mcp_tool_count: int | None = None
    mcp_tool_names: list[str] = []
    if (pkg_root / "src/worldflux_cli/mcp_server.py").is_file():
        try:
            from worldflux_cli import mcp_server as _mcp_srv

            mcp_tool_count = len(_mcp_srv.MCP_TOOLS)
            mcp_tool_names = [str(t["name"]) for t in _mcp_srv.MCP_TOOLS]
        except Exception as exc:
            errors.append(f"mcp_server: failed to import MCP_TOOLS ({exc})")
        else:
            if mcp_tool_count <= 0:
                errors.append("mcp_server: MCP_TOOLS is empty")
    try:
        exit_codes = extract_cli_exit_codes(pkg_root)
    except Exception as exc:
        errors.append(f"exit-code extraction failed: {exc}")
        exit_codes = {}
    try:
        proto_limits = extract_protocol_limits(pkg_root)
    except Exception as exc:
        errors.append(f"protocol-limit extraction failed: {exc}")
        proto_limits = {}

    errors.extend(
        _check_cli_readme_core(
            pkg_root, readme, version, change_date, schemas, limits, cyclonedx_spec,
            pack_count, init_count, mcp_tool_count, exit_codes, proto_limits, siblings_parent,
        )
    )
    browser_limit_mib = _resolve_sibling_browser_limit_mib(pkg_root, siblings_parent, siblings_from_head, sibling_branch)
    md_files = discover_markdown_files(pkg_root, exclude_names={"CHANGELOG.md"})
    errors.extend(
        _check_cli_markdown_files(
            pkg_root, md_files, version=version, min_py=min_py, change_date=change_date,
            schemas=schemas, limits=limits, cyclonedx_spec=cyclonedx_spec, pack_count=pack_count,
            init_count=init_count, mcp_tool_count=mcp_tool_count, mcp_tool_names=mcp_tool_names,
            exit_codes=exit_codes, subcommands=subcommands, browser_limit_mib=browser_limit_mib,
        )
    )

    bug_tpl = pkg_root / ".github/ISSUE_TEMPLATE/bug_report.yml"
    if bug_tpl.is_file():
        bug_text = read_text(bug_tpl)
        errors.extend(check_ignore_directives(".github/ISSUE_TEMPLATE/bug_report.yml", bug_text))
        errors.extend(check_stale_cli_versions(".github/ISSUE_TEMPLATE/bug_report.yml", bug_text, version))

    conftest_path = pkg_root / "tests/conftest.py"
    tests_readme_path = pkg_root / "tests/README.md"
    if conftest_path.is_file() and tests_readme_path.is_file():
        ign_count, fn_count = parse_conftest_skip_counts(conftest_path)
        tests_readme = read_text(tests_readme_path)
        if f"{fn_count} individual parity test functions" not in tests_readme:
            errors.append(
                f"tests/README.md: expected '{fn_count} individual parity test functions' matching tests/conftest.py"
            )
        word = INT_TO_WORD.get(ign_count)
        pat = rf"\b(?:{ign_count}|{word})\s+monorepo-only test files\b" if word else rf"\b{ign_count}\s+monorepo-only test files\b"
        if not re.search(pat, tests_readme, re.IGNORECASE):
            errors.append(
                f"tests/README.md: expected '{ign_count} monorepo-only test files' matching tests/conftest.py"
            )

    if check_siblings or require_siblings:
        errors.extend(
            _check_cli_sibling_parity(
                pkg_root, siblings_parent, require_siblings=require_siblings,
                siblings_from_head=siblings_from_head, sibling_branch=sibling_branch,
            )
        )
    return errors, len(schemas), len(md_files)


def extract_ssot_facts(pkg_root: Path) -> dict[str, Any]:
    """Export canonical code-derived truth facts as a single structured dictionary."""
    _wf_cli, build_parser = _load_cli_mod(pkg_root)
    mcap_parser = pkg_root / "src/worldflux_cli/mcap_parser.py"
    subcommands = extract_subcommands(build_parser())
    packs_path = pkg_root / "src/worldflux_cli/compliance_packs.py"
    mcp_tool_names: list[str] = []
    if (pkg_root / "src/worldflux_cli/mcp_server.py").is_file():
        from worldflux_cli import mcp_server as _mcp_srv

        mcp_tool_names = [str(t["name"]) for t in _mcp_srv.MCP_TOOLS]
    wc = extract_wheel_target_counts(pkg_root / ".github/workflows/ci.yml")
    return {
        "version": parse_version(pkg_root / "pyproject.toml"),
        "min_python": f"{parse_min_python(pkg_root / 'pyproject.toml')[0]}.{parse_min_python(pkg_root / 'pyproject.toml')[1]}",
        "license_change_date": extract_license_change_date(read_text(pkg_root / "LICENSE")),
        "cdr_schemas": extract_cdr_schemas(mcap_parser),
        "mcap_limits": extract_mcap_limits(mcap_parser),
        "protocol_limits": extract_protocol_limits(pkg_root),
        "exit_codes": extract_cli_exit_codes(pkg_root),
        "compliance_packs": extract_compliance_pack_count(packs_path) if packs_path.is_file() else None,
        "init_commands": sum(1 for name in subcommands if name.startswith("init-")),
        "mcp_tools": mcp_tool_names,
        "cyclonedx_spec": extract_cyclonedx_spec_version(pkg_root),
        "wheel_targets": {"targets": wc[0], "oses": wc[1]} if wc is not None else None,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify worldflux-cli docs against live source code.")
    parser.add_argument("--root", type=Path, default=PKG_ROOT, help="Package root directory")
    parser.add_argument("--check-siblings", action="store_true", help="Compare against sibling worldflux-data/packages/worldflux-cli")
    parser.add_argument("--siblings-parent", type=Path, default=None, help="Parent directory containing sibling repos")
    parser.add_argument("--require-siblings", action="store_true", help="Fail if sibling repo is absent")
    parser.add_argument("--siblings-from-head", action="store_true", help="Compare against sibling repo committed HEAD")
    parser.add_argument("--sibling-branch", type=str, default=None, help="Preferred sibling branch ref (for coordinated pre-push)")
    parser.add_argument("--dump-ssot", action="store_true", help="Print canonical code-derived SSOT facts JSON and exit")
    args = parser.parse_args(argv)

    if args.dump_ssot:
        print(json.dumps(extract_ssot_facts(args.root.resolve()), indent=2, sort_keys=True))
        return 0

    errors, cdr_count, md_count = run_checks(
        args.root.resolve(),
        check_siblings=args.check_siblings,
        siblings_parent=args.siblings_parent.resolve() if args.siblings_parent else None,
        require_siblings=args.require_siblings,
        siblings_from_head=args.siblings_from_head,
        sibling_branch=args.sibling_branch or None,
    )
    if errors:
        print("verify_doc_truth: FAILED", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    version = parse_version(args.root.resolve() / "pyproject.toml")
    print(f"verify_doc_truth: PASSED (v{version}, {cdr_count} CDR schemas, {md_count} markdown files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
