"""Deterministic documentation truth, scientific honesty, and CLI contract tests.

Catches version/license drift, banned overclaims, privacy contradictions,
broken CLI subcommands/flags/required positionals, and CI/MCP security
hygiene regressions offline in <0.5s on every PR.
"""

from __future__ import annotations

import argparse
import ast
import re
import shlex
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 compatibility
    tomllib = None  # type: ignore[assignment]

import worldflux_cli
from worldflux_cli.cli import build_parser

PKG_ROOT = Path(__file__).resolve().parents[1]
MONOREPO_LANDING = PKG_ROOT.parents[1] / "landing-page"

BANNED_OVERCLAIM_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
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
]

RAW_LOG_EMAIL_RE = re.compile(
    r"(?<!don't )(?<!do not )(?<!never )"
    r"(?:email|send|attach)\s+(?:us\s+)?(?:your\s+|a\s+)?raw\s+"
    r"(?:\.mcap|\.bag|\.db3|rosbag)",
    re.IGNORECASE,
)

SHELL_BREAK_TOKENS = {"|", "||", "&&", ";", ">", ">>", "<", "2>&1", "1>&2"}


def _read_version() -> str:
    raw = (PKG_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    if tomllib is None:
        m = re.search(r'^version\s*=\s*"([^"]+)"', raw, re.MULTILINE)
        assert m, "version not found in pyproject.toml"
        return m.group(1)
    return str(tomllib.loads(raw)["project"]["version"])


def _extract_subcommands(
    parser: argparse.ArgumentParser,
) -> dict[str, tuple[set[str], int]]:
    """Return {subcommand: (valid_option_strings, required_positional_count)}."""
    out: dict[str, tuple[set[str], int]] = {}
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for name, subparser in action.choices.items():
                opts: set[str] = {"-h", "--help"}
                req_pos = 0
                for sub_act in subparser._actions:
                    if sub_act.option_strings:
                        opts.update(sub_act.option_strings)
                    else:
                        if sub_act.nargs in (argparse.OPTIONAL, argparse.ZERO_OR_MORE):
                            continue
                        if sub_act.default is not None and sub_act.default is not argparse.SUPPRESS:
                            continue
                        if isinstance(sub_act.nargs, int):
                            req_pos += sub_act.nargs
                        else:
                            req_pos += 1
                out[name] = (opts, req_pos)
    return out


def _extract_wflux_invocations(markdown: str) -> list[tuple[int, str]]:
    """Extract wflux command invocations from fenced shell blocks and inline code."""
    invocations: list[tuple[int, str]] = []
    lines = markdown.splitlines()
    in_fence = False
    fence_lang = ""
    pending_cmd = ""
    pending_line = 0

    for lineno, raw in enumerate(lines, start=1):
        stripped = raw.strip()
        if stripped.startswith("```"):
            if not in_fence:
                in_fence = True
                fence_lang = stripped[3:].strip().lower().split()[0] if stripped[3:].strip() else ""
                pending_cmd = ""
            else:
                if pending_cmd:
                    invocations.append((pending_line, pending_cmd))
                    pending_cmd = ""
                in_fence = False
                fence_lang = ""
            continue

        if in_fence:
            if fence_lang not in ("", "sh", "bash", "shell", "console", "zsh"):
                continue
            if stripped.startswith("#"):
                continue
            if pending_cmd:
                chunk = stripped
                if chunk.endswith("\\"):
                    pending_cmd += " " + chunk[:-1].strip()
                else:
                    pending_cmd += " " + chunk
                    invocations.append((pending_line, pending_cmd))
                    pending_cmd = ""
                continue
            cleaned = stripped.removeprefix("$ ").strip()
            if re.search(r"(?:^|\s)wflux\s+", cleaned):
                if cleaned.endswith("\\"):
                    pending_cmd = cleaned[:-1].strip()
                    pending_line = lineno
                else:
                    invocations.append((lineno, cleaned))
        else:
            for match in re.finditer(r"`([^`\n]+)`", raw):
                snippet = match.group(1).strip()
                if re.match(r"^(?:uvx\s+.*?\s+)?wflux\s+", snippet):
                    invocations.append((lineno, snippet))
    return invocations


def _split_wflux_segments(cmd: str) -> list[list[str]]:
    """Split a shell line into individual wflux argv lists."""
    try:
        tokens = shlex.split(cmd, comments=True)
    except ValueError:
        tokens = cmd.split()
    segments: list[list[str]] = []
    i = 0
    while i < len(tokens):
        if tokens[i] == "wflux":
            seg: list[str] = []
            j = i + 1
            while j < len(tokens) and tokens[j] not in SHELL_BREAK_TOKENS:
                tok = tokens[j]
                if tok.startswith(">") or tok.startswith("2>"):
                    break
                seg.append(tok)
                j += 1
            if seg:
                segments.append(seg)
            i = j
        else:
            i += 1
    return segments


def test_version_license_and_readme_ssot_parity() -> None:
    version = _read_version()
    assert worldflux_cli.__version__ == version

    lic = (PKG_ROOT / "LICENSE").read_text(encoding="utf-8")
    assert lic.startswith("Business Source License 1.1")
    assert f"WorldFlux CLI (worldflux-cli) v{version}" in lic
    assert "Change Date: 2030-12-27" in lic
    assert "Change License: Apache-2.0" in lic
    assert "OSI-approved" in lic

    readme = (PKG_ROOT / "README.md").read_text(encoding="utf-8")
    assert version in readme, f"README.md missing current version {version}"
    assert "BUSL-1.1" in readme
    assert "OSI-approved" in readme
    assert "2030-12-27" in readme
    assert "Apache-2.0" in readme


def test_scientific_honesty_and_privacy_invariants() -> None:
    docs: list[tuple[str, str]] = [
        ("README.md", (PKG_ROOT / "README.md").read_text(encoding="utf-8")),
    ]
    for name in ("llms.txt", "llms-full.txt"):
        p = MONOREPO_LANDING / "public" / name
        if p.exists():
            docs.append((f"landing-page/public/{name}", p.read_text(encoding="utf-8")))

    for label, text in docs:
        for rule_name, pattern in BANNED_OVERCLAIM_PATTERNS:
            hit = pattern.search(text)
            assert hit is None, f"{label} violates '{rule_name}': matched {hit.group(0)!r}"
        raw_hit = RAW_LOG_EMAIL_RE.search(text)
        assert raw_hit is None, (
            f"{label} contradicts '0 bytes uploaded' by asking to send raw logs: {raw_hit.group(0)!r}"
        )

    readme = docs[0][1]
    if any(std in readme for std in ("ISO/TS 15066", "EU 2023/1230", "UL 4600")):
        assert re.search(
            r"not\s+regulatory\s+certification|non-certification|does\s+not\s+grant\s+(?:legal|certification)|not\s+legal\s+certification",
            readme,
            re.IGNORECASE,
        ), "README.md cites safety standards without an explicit non-certification disclaimer"

    if "lerobot_50_safety_audit.json" in readme or "521,290" in readme:
        assert "521,290" in readme and "973" in readme, (
            "README.md LeRobot audit citation must include exact receipt counts (521,290 rows and 973 episodes)"
        )


def test_readme_cli_commands_and_flags_match_live_parser() -> None:
    parser = build_parser()
    subcommands = _extract_subcommands(parser)
    readme = (PKG_ROOT / "README.md").read_text(encoding="utf-8")

    invocations = _extract_wflux_invocations(readme)
    assert invocations, "Expected at least one wflux invocation in README.md"

    errors: list[str] = []
    for lineno, cmd in invocations:
        for seg in _split_wflux_segments(cmd):
            head = seg[0]
            if head in ("--version", "-V", "--help", "-h"):
                continue
            if head.startswith("<") or head.startswith("$") or head == "..." or head.endswith(":") or head.isupper():
                continue
            if head not in subcommands:
                errors.append(f"L{lineno}: unknown subcommand 'wflux {head}' in {cmd!r}")
                continue
            valid_opts, req_pos = subcommands[head]
            args = seg[1:]
            if any(a in ("--help", "-h") for a in args):
                continue

            # Count flags and positional arguments
            pos_count = 0
            # Build map of option -> takes_value from the subparser
            sub_action = next(
                a for a in parser._actions if isinstance(a, argparse._SubParsersAction)
            ).choices[head]
            opt_takes_val: dict[str, bool] = {}
            for act in sub_action._actions:
                takes_val = act.nargs != 0 and not isinstance(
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
                for s in act.option_strings:
                    opt_takes_val[s] = takes_val

            idx = 0
            while idx < len(args):
                tok = args[idx]
                if tok == "...":
                    pos_count += req_pos  # ellipsis explicitly denotes omitted args
                    idx += 1
                    continue
                if tok.startswith("-") and tok != "-":
                    flag = tok.split("=", 1)[0]
                    if flag not in valid_opts:
                        errors.append(
                            f"L{lineno}: unknown flag '{flag}' for 'wflux {head}' in {cmd!r}"
                        )
                    if "=" not in tok and opt_takes_val.get(flag, False):
                        idx += 2
                        continue
                    idx += 1
                    continue
                pos_count += 1
                idx += 1

            # Only enforce required positionals when it's an actual example invocation
            # (not a bare command name mention in prose like "`wflux diff` compares...")
            if len(args) > 0 or head in ("sbom",):
                if pos_count < req_pos:
                    errors.append(
                        f"L{lineno}: 'wflux {head}' requires >= {req_pos} positional arg(s), got {pos_count} in {cmd!r}"
                    )

    assert not errors, "README.md CLI contract violations:\n  - " + "\n  - ".join(errors)


def test_readme_ci_and_mcp_security_hygiene() -> None:
    readme = (PKG_ROOT / "README.md").read_text(encoding="utf-8")

    if "wflux mcp" in readme:
        assert "--root" in readme, "README.md mentions 'wflux mcp' without '--root' security guidance"

    if "actions/checkout" in readme and ("worldflux.toml" in readme or "policy" in readme):
        lower = readme.lower()
        assert any(tok in lower for tok in ("base.sha", "base branch", "base commit")), (
            "README.md CI workflow examples must document base.sha / base-branch / base-commit isolation"
        )

    assert "http://worldflux.ai" not in readme, "Use https://worldflux.ai (never http://)"
    assert not re.search(r"\]\(https://worldflux\.ai/[^)\s]+\):", readme), (
        "Trailing ): after worldflux.ai URL in README.md"
    )


def test_python_310_stdlib_compatibility() -> None:
    """Reject unguarded top-level imports of Python 3.11+ stdlib modules/symbols."""
    py311_modules = {"tomllib", "wsgiref.types"}
    py311_from: dict[str, set[str]] = {
        "enum": {"StrEnum", "ReprEnum"},
        "typing": {"Self", "NotRequired", "Required", "LiteralString", "Never"},
        "itertools": {"batched"},
    }
    violations: list[str] = []
    for sub in ("src", "tests"):
        base = PKG_ROOT / sub
        if not base.is_dir():
            continue
        for py_file in sorted(base.rglob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            # Inspect top-level statements only; imports inside try/if guards are allowed.
            for node in tree.body:
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name in py311_modules:
                            violations.append(f"{py_file.relative_to(PKG_ROOT)}:{node.lineno}: import {alias.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    if node.module in py311_modules:
                        violations.append(f"{py_file.relative_to(PKG_ROOT)}:{node.lineno}: from {node.module} import ...")
                    banned = py311_from.get(node.module, set())
                    for alias in node.names:
                        if alias.name in banned:
                            violations.append(
                                f"{py_file.relative_to(PKG_ROOT)}:{node.lineno}: from {node.module} import {alias.name}"
                            )
    assert not violations, "Unguarded Python 3.11+ stdlib imports:\n  - " + "\n  - ".join(violations)
