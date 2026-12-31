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


def _git_init(repo: Path) -> None:
    import subprocess

    subprocess.run(["git", "-c", "core.fsmonitor=false", "init", "-q", "-b", "main"], cwd=repo, check=True)
    subprocess.run(["git", "-c", "core.fsmonitor=false", "config", "core.fsmonitor", "false"], cwd=repo, check=True)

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

_OVERCLAIM_NEGATION_RE = re.compile(
    r"\b(?:not|never|no|cannot|can't|won't|don't|doesn't|does\s+not|do\s+not|will\s+not|neither|nor)\s+(?:[a-z]+\s+){0,2}$",
    re.IGNORECASE,
)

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
    cd_m = re.search(r"Change Date:\s*(\d{4}-\d{2}-\d{2})", lic)
    assert cd_m, "Change Date missing from LICENSE"
    change_date = cd_m.group(1)
    assert lic.startswith("Business Source License 1.1")
    assert f"WorldFlux CLI (worldflux-cli) v{version}" in lic
    assert f"Change Date: {change_date}" in lic
    assert "Change License: Apache-2.0" in lic
    assert "OSI-approved" in lic

    readme = (PKG_ROOT / "README.md").read_text(encoding="utf-8")
    assert version in readme, f"README.md missing current version {version}"
    assert "BUSL-1.1" in readme
    assert "OSI-approved" in readme
    assert change_date in readme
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
            for hit in pattern.finditer(text):
                if _OVERCLAIM_NEGATION_RE.search(text[max(0, hit.start() - 36) : hit.start()]):
                    continue
                raise AssertionError(f"{label} violates '{rule_name}': matched {hit.group(0)!r}")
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


def test_cdr_schema_count_and_readme_links_match_code() -> None:
    """Ensure README CDR schema counts match mcap_parser.py and relative links exist."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("wf_verify_doc_truth", PKG_ROOT / "scripts" / "verify_doc_truth.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    mcap_parser = PKG_ROOT / "src" / "worldflux_cli" / "mcap_parser.py"
    schemas = mod.extract_cdr_schemas(mcap_parser)
    limits = mod.extract_mcap_limits(mcap_parser)
    assert len(schemas) > 0
    readme = (PKG_ROOT / "README.md").read_text(encoding="utf-8")
    errs = mod.check_cdr_and_limits(
        "README.md",
        readme,
        schemas,
        limits,
        require_count=True,
        require_all_schema_names=True,
        require_limits=True,
    )
    assert not errs, "CDR/limits violations:\n  - " + "\n  - ".join(errs)

    md_files = mod.discover_markdown_files(PKG_ROOT, exclude_names={"CHANGELOG.md"})
    link_errors: list[str] = []
    for md_path in md_files:
        link_errors.extend(mod.check_relative_links(md_path, PKG_ROOT))
    assert not link_errors, "Broken relative Markdown links:\n  - " + "\n  - ".join(link_errors)


def test_required_cli_options_and_conftest_readme_parity() -> None:
    """Ensure documented wflux commands pass required options and conftest skips match docs."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("wf_verify_doc_truth", PKG_ROOT / "scripts" / "verify_doc_truth.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    subcommands = mod.extract_subcommands(build_parser())
    readme = (PKG_ROOT / "README.md").read_text(encoding="utf-8")
    errs: list[str] = []
    for lineno, cmd, is_block in mod.extract_markdown_commands(readme):
        errs.extend(mod.validate_command_line("README.md", lineno, cmd, subcommands, strict_required=is_block))
    assert not errs, "CLI invocation errors:\n  - " + "\n  - ".join(errs)

    conftest_path = PKG_ROOT / "tests" / "conftest.py"
    tests_readme_path = PKG_ROOT / "tests" / "README.md"
    if conftest_path.is_file() and tests_readme_path.is_file():
        ign_count, fn_count = mod.parse_conftest_skip_counts(conftest_path)
        tests_readme = tests_readme_path.read_text(encoding="utf-8")
        assert f"{fn_count} individual parity test functions" in tests_readme
        word = mod.INT_TO_WORD.get(ign_count)
        pat = rf"\b(?:{ign_count}|{word})\s+monorepo-only test files\b" if word else rf"\b{ign_count}\s+monorepo-only test files\b"
        assert re.search(pat, tests_readme, re.IGNORECASE)


def test_verify_doc_truth_script_passes_and_catches_drift(tmp_path: Path) -> None:
    """Verify the stdlib harness passes on this repo and fails closed on injected drift."""
    import importlib.util
    import shutil
    import subprocess
    import sys

    script = PKG_ROOT / "scripts" / "verify_doc_truth.py"
    spec = importlib.util.spec_from_file_location("wf_verify_doc_truth_dyn", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    version = mod.parse_version(PKG_ROOT / "pyproject.toml")
    maj, min_, pat = (int(p) for p in version.split("."))
    if min_ >= 1:
        prev_ver = f"{maj}.{min_ - 1}.0"
    elif pat >= 1:
        prev_ver = f"{maj}.0.{pat - 1}"
    else:
        prev_ver = f"{maj}.0.99"
    stale_ver = f"{maj}.{max(0, min_ - 7)}.0" if min_ >= 2 else f"{maj}.99.0"
    if stale_ver in (version, prev_ver):
        stale_ver = f"{maj}.98.0"
    min_py = mod.parse_min_python(PKG_ROOT / "pyproject.toml")
    wrong_py = f"Python {min_py[0]}.{max(0, min_py[1] - 2)}+"
    mcap_parser = PKG_ROOT / "src" / "worldflux_cli" / "mcap_parser.py"
    cdr_count = len(mod.extract_cdr_schemas(mcap_parser))
    wrong_cdr = max(1, cdr_count - 2)
    limits = mod.extract_mcap_limits(mcap_parser)
    wrong_raw = limits["raw_mib"] // 2
    wrong_frames = limits["frames"] // 2

    proc = subprocess.run(
        [sys.executable, "-E", "-s", "-B", str(script)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout

    fake_root = tmp_path / "pkg"
    (fake_root / "src" / "worldflux_cli").mkdir(parents=True)
    (fake_root / "examples").mkdir(parents=True)
    (fake_root / "tests").mkdir(parents=True)
    for rel in ("pyproject.toml", "LICENSE"):
        shutil.copyfile(PKG_ROOT / rel, fake_root / rel)
    shutil.copyfile(mcap_parser, fake_root / "src" / "worldflux_cli" / "mcap_parser.py")
    bad_readme = (PKG_ROOT / "README.md").read_text(encoding="utf-8")
    bad_readme = bad_readme.replace("`DynamicJointState`, ", "")
    bad_readme = bad_readme.replace(f"{limits['raw_mib']} MiB` raw input", f"{wrong_raw} MiB` raw input")
    bad_readme = bad_readme.replace(f"{limits['frames']:,}` frames", f"{wrong_frames:,}` frames")
    bad_readme += f"\n~~~sh\nwflux diff a b --bad-tilde-flag\n~~~\nInstall `worldflux-cli=={stale_ver}`.\n"
    bad_readme += f"\nworldflux-cli is licensed under Apache-2.0. Requires {wrong_py}.\n"
    bad_readme = bad_readme.replace(f"(`v{version}`).**", f"(`v{prev_ver}`).**", 1)
    bad_readme = bad_readme.replace(
        f"Supports {cdr_count} standard ROS 2 CDR schemas",
        f"Supports {wrong_cdr} standard ROS 2\nCDR schemas",
    )
    (fake_root / ".github" / "ISSUE_TEMPLATE").mkdir(parents=True)
    (fake_root / ".github" / "ISSUE_TEMPLATE" / "bug_report.yml").write_text(
        f'placeholder: "e.g. wflux {stale_ver}, Ubuntu"\n', encoding="utf-8"
    )
    bad_readme += "\n```sh\nwflux lineage target --format json\nwflux diff a b --no-such-flag --fail-on nonsense\nworldflux bogus-subcmd\n```\n[broken](does-not-exist.md)\n"
    (fake_root / "README.md").write_text(bad_readme, encoding="utf-8")
    (fake_root / "tests" / "conftest.py").write_text(
        "collect_ignore = []\ncollect_ignore.extend(['a.py','b.py','c.py','d.py','e.py','f.py'])\n"
        "_MONOREPO_ONLY_TESTS = frozenset({'t1'})\n",
        encoding="utf-8",
    )
    (fake_root / "tests" / "README.md").write_text(
        "7 monorepo-only test files and 12 individual parity test functions\n",
        encoding="utf-8",
    )

    bad_proc = subprocess.run(
        [
            sys.executable, "-E", "-s", "-B", str(script),
            "--root", str(fake_root),
            "--require-siblings", "--siblings-parent", str(tmp_path / "no-siblings"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_proc.returncode == 1
    assert f"claims {wrong_cdr} ROS 2 CDR schemas" in bad_proc.stderr
    assert "unknown flag '--bad-tilde-flag'" in bad_proc.stderr
    assert f"stale current CLI reference 'worldflux-cli=={stale_ver}'" in bad_proc.stderr
    assert f"stale intro CLI version 'v{prev_ver}'" in bad_proc.stderr
    assert f"stale current CLI reference 'wflux {stale_ver}'" in bad_proc.stderr
    assert "unqualified Apache-2.0 claim 'worldflux-cli is licensed under Apache-2.0'" in bad_proc.stderr
    assert f"claims '{wrong_py}'" in bad_proc.stderr
    assert "missing ROS 2 CDR schema name 'dynamicjointstate'" in bad_proc.stderr
    assert f"claims {wrong_raw} MiB raw input limit" in bad_proc.stderr
    assert f"claims {wrong_frames:,} frames quota" in bad_proc.stderr
    assert "broken relative link -> does-not-exist.md" in bad_proc.stderr
    assert "missing required option '--evidence'" in bad_proc.stderr
    assert "unknown flag '--no-such-flag'" in bad_proc.stderr
    assert "invalid value 'nonsense' for '--fail-on' on 'wflux diff'" in bad_proc.stderr
    assert "unknown subcommand 'worldflux bogus-subcmd'" in bad_proc.stderr
    assert "expected '6 monorepo-only test files'" in bad_proc.stderr
    assert "sibling repo not found" in bad_proc.stderr

    # Verify --check-siblings warns explicitly when sibling repo is absent.
    warn_proc = subprocess.run(
        [
            sys.executable, "-E", "-s", "-B", str(script),
            "--check-siblings", "--siblings-parent", str(tmp_path / "no-siblings"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert warn_proc.returncode == 0
    assert "WARNING:" in warn_proc.stderr


def test_pre_commit_checks_staged_index_and_pre_push_checks_non_head_branch(tmp_path: Path) -> None:
    """Ensure pre-commit checks staged index, pre-push checks every pushed ref, and ignores dirty sibling worktrees."""
    import importlib.util
    import shutil
    import subprocess

    hook_src = PKG_ROOT / ".githooks" / "pre-commit"
    if not hook_src.is_file():
        return
    spec = importlib.util.spec_from_file_location("wf_verify_doc_truth_hook", PKG_ROOT / "scripts" / "verify_doc_truth.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cdr_count = len(mod.extract_cdr_schemas(PKG_ROOT / "src" / "worldflux_cli" / "mcap_parser.py"))
    wrong_cdr = max(1, cdr_count - 2)

    parent = tmp_path / "ws"
    repo = parent / "worldflux-cli"
    sib_data = parent / "worldflux-data"
    remote = tmp_path / "remote.git"
    shutil.copytree(PKG_ROOT, repo, ignore=shutil.ignore_patterns(".git", "__pycache__", ".pytest_cache", "target"))
    shutil.copytree(PKG_ROOT, sib_data / "packages" / "worldflux-cli", ignore=shutil.ignore_patterns(".git", "__pycache__", ".pytest_cache", "target"))
    _git_init(sib_data)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=sib_data, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=sib_data, check=True)
    subprocess.run(["git", "add", "."], cwd=sib_data, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "clean sibling"], cwd=sib_data, check=True)
    # Leave an uncommitted edit in the sibling worktree; pre-push must compare against sibling HEAD.
    (sib_data / "packages" / "worldflux-cli" / "README.md").write_text("# dirty\n", encoding="utf-8")

    _git_init(repo)
    subprocess.run(["git", "init", "--bare", "-q", str(remote)], check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    subprocess.run(["git", "config", "core.hooksPath", ".githooks"], cwd=repo, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)

    readme = repo / "README.md"
    clean_text = readme.read_text(encoding="utf-8")
    bad_text = clean_text.replace(
        f"Supports {cdr_count} standard ROS 2 CDR schemas",
        f"Supports {wrong_cdr} standard ROS 2 CDR schemas",
    )
    assert bad_text != clean_text
    readme.write_text(bad_text, encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=repo, check=True)
    readme.write_text(clean_text, encoding="utf-8")

    proc = subprocess.run([str(repo / ".githooks" / "pre-commit")], cwd=repo, capture_output=True, text=True, check=False)
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert f"claims {wrong_cdr} ROS 2 CDR schemas" in proc.stderr

    subprocess.run(["git", "checkout", "-q", "-b", "bad"], cwd=repo, check=True)
    readme.write_text(bad_text, encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "--no-verify", "-m", "bad doc"], cwd=repo, check=True)
    subprocess.run(["git", "checkout", "-q", "main"], cwd=repo, check=True)

    bad_push = subprocess.run(["git", "push", str(remote), "bad"], cwd=repo, capture_output=True, text=True, check=False)
    assert bad_push.returncode != 0, bad_push.stdout + bad_push.stderr
    assert f"claims {wrong_cdr} ROS 2 CDR schemas" in bad_push.stderr

    good_push = subprocess.run(["git", "push", str(remote), "main"], cwd=repo, capture_output=True, text=True, check=False)
    assert good_push.returncode == 0, good_push.stdout + good_push.stderr


def test_shared_core_edge_cases() -> None:
    """Verify dynamic major stale check, tightened license rules, Python >=, powershell, python -m, and CDR regex."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("wf_verify_doc_truth_r6", PKG_ROOT / "scripts" / "verify_doc_truth.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    version = mod.parse_version(PKG_ROOT / "pyproject.toml")
    next_maj = int(version.split(".", 1)[0]) + 1
    next_ver = f"{next_maj}.1.0"
    stale_next = f"{next_maj}.0.0"
    min_py = mod.parse_min_python(PKG_ROOT / "pyproject.toml")
    wrong_py_ge = f"Python >= {min_py[0]}.{max(0, min_py[1] - 1)}"
    schemas = mod.extract_cdr_schemas(PKG_ROOT / "src" / "worldflux_cli" / "mcap_parser.py")
    limits = mod.extract_mcap_limits(PKG_ROOT / "src" / "worldflux_cli" / "mcap_parser.py")
    wrong_cdr = max(1, len(schemas) - 2)
    subcommands = mod.extract_subcommands(build_parser())

    stale_errs = mod.check_stale_cli_versions(
        "doc.md",
        f"worldflux-cli v{stale_next} is current. Added in wflux {stale_next}.",
        next_ver,
    )
    assert len(stale_errs) == 1 and stale_next in stale_errs[0]
    assert len(mod.check_cli_readme_intro_version("README.md", f"# cli\nv{stale_next}\n", next_ver)) == 1

    lic_errs = mod.check_license_accuracy(
        "doc.md",
        "worldflux-cli is licensed under Apache-2.0 and is compatible with ROS 2.\n\n"
        "worldflux-cli is licensed\nunder Apache-2.0.\n\n"
        "Apache-2.0 is the license of worldflux-cli.\n\n"
        "Generated by worldflux-cli (Apache-2.0).\n",
    )
    assert len(lic_errs) == 4, lic_errs
    assert mod.check_python_version_claims("doc.md", f"Needs {wrong_py_ge}", min_py)
    assert mod.check_cdr_and_limits("doc.md", f"{wrong_cdr} ROS 2 CDR schemas", schemas, limits)

    cmds = mod.extract_markdown_commands("```powershell\nwflux diff a b --bad-pwsh\npython -m worldflux_cli diff a b\npython -m worldflux_cli.cli diff a b\nwflux diff\n```\n")
    cmd_errs = [e for ln, c, blk in cmds for e in mod.validate_command_line("doc.md", ln, c, subcommands, strict_required=blk)]
    assert any("--bad-pwsh" in e for e in cmd_errs)
    assert any("python -m worldflux_cli" in e and "is not runnable" in e for e in cmd_errs)
    assert not any(e.startswith("doc.md:4:") for e in cmd_errs), cmd_errs
    assert any("requires >= 2 positional arg(s)" in e for e in cmd_errs)

    # Round 7: uvx --from <old>, 2030 license bypass, Python badge, anchor, pack count, unknown CDR schema.
    uvx_errs = mod.check_stale_cli_versions("README.md", f"uvx --from worldflux-cli=={stale_next} wflux --help", next_ver)
    assert len(uvx_errs) == 1 and stale_next in uvx_errs[0]
    assert mod.check_license_accuracy("README.md", "In 2030, worldflux-cli is licensed under Apache-2.0.")
    assert mod.check_python_version_claims("README.md", "badge/python-3.9%20--%203.14-blue", min_py)
    packs_path = PKG_ROOT / "src" / "worldflux_cli" / "compliance_packs.py"
    if packs_path.is_file():
        pc = mod.extract_compliance_pack_count(packs_path)
        assert mod.check_compliance_pack_count("README.md", f"{pc - 1} pre-screening packs", pc)
    assert mod.check_cdr_and_limits(
        "README.md", "Supports sensor_msgs/msg/fake_sensor", schemas, limits, check_unknown_schemas=True
    )
    from tempfile import TemporaryDirectory as _TD
    with _TD() as td:
        tp = Path(td) / "a.md"
        tp.write_text("# Real Heading\nSee [x](#missing-anchor).\n", encoding="utf-8")
        assert any("#missing-anchor" in e for e in mod.check_relative_links(tp, Path(td)))

    # Round 8: present-tense 2.x drift, init-* count drift, coordinated feat/sync branch, linked worktree.
    assert mod.check_stale_cli_versions("r.md", "worldflux-cli v2.6.0 decodes frames.", version)
    assert mod.check_stale_cli_versions("r.md", "uvx --from worldflux-cli==2.4.0 wflux --help", version)
    assert mod.check_stale_cli_versions("r.md", "uvx --from worldflux-cli==2.5.0 wflux --help", version)
    assert mod.check_stale_cli_versions("r.md", "Legacy Apache-2.0 (worldflux-cli==2.6.3)", version) == []
    init_count = sum(1 for name in subcommands if name.startswith("init-"))
    assert mod.check_init_command_count("README.md", f"{init_count - 1} `init-*` commands", init_count)


def test_pre_push_coordinated_branch_and_linked_worktree(tmp_path: Path) -> None:
    """Verify coordinated feat/sync pushes succeed and linked worktrees resolve sibling repos."""
    import shutil
    import subprocess

    hook_src = PKG_ROOT / ".githooks" / "pre-push"
    if not hook_src.is_file():
        return
    parent = tmp_path / "ws"
    repo = parent / "worldflux-cli"
    sib_data = parent / "worldflux-data"
    remote = tmp_path / "remote.git"
    shutil.copytree(PKG_ROOT, repo, ignore=shutil.ignore_patterns(".git", "__pycache__", ".pytest_cache", "target"))
    shutil.copytree(PKG_ROOT, sib_data / "packages/worldflux-cli", ignore=shutil.ignore_patterns(".git", "__pycache__", ".pytest_cache", "target"))
    for d in (repo, sib_data):
        _git_init(d)
        subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=d, check=True)
        subprocess.run(["git", "config", "user.name", "T"], cwd=d, check=True)
        subprocess.run(["git", "add", "."], cwd=d, check=True)
        subprocess.run(["git", "commit", "-q", "-m", "main"], cwd=d, check=True)
    subprocess.run(["git", "config", "core.hooksPath", ".githooks"], cwd=repo, check=True)
    subprocess.run(["git", "init", "--bare", "-q", str(remote)], check=True)

    # Coordinated feat/sync branch change in both repos must pass pre-push.
    for d in (repo, sib_data):
        subprocess.run(["git", "checkout", "-q", "-b", "feat/sync"], cwd=d, check=True)
    note = "\n<!-- coordinated sync -->\n"
    (repo / "README.md").write_text((repo / "README.md").read_text(encoding="utf-8") + note, encoding="utf-8")
    (sib_data / "packages/worldflux-cli/README.md").write_text(
        (sib_data / "packages/worldflux-cli/README.md").read_text(encoding="utf-8") + note, encoding="utf-8"
    )
    subprocess.run(["git", "add", "README.md"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "--no-verify", "-m", "sync cli"], cwd=repo, check=True)
    subprocess.run(["git", "add", "packages/worldflux-cli/README.md"], cwd=sib_data, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "sync data"], cwd=sib_data, check=True)
    sync_push = subprocess.run(["git", "push", str(remote), "feat/sync"], cwd=repo, capture_output=True, text=True, check=False)
    assert sync_push.returncode == 0, sync_push.stdout + sync_push.stderr

    # Linked worktree outside parent/ must discover worldflux-data and reject parity mismatch.
    wt_dir = tmp_path / "isolated" / "wt"
    wt_dir.parent.mkdir(parents=True)
    subprocess.run(["git", "worktree", "add", "-q", "-b", "wt-bad", str(wt_dir), "main"], cwd=repo, check=True)
    (wt_dir / "README.md").write_text((wt_dir / "README.md").read_text(encoding="utf-8") + "\n<!-- wt mismatch -->\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=wt_dir, check=True)
    subprocess.run(["git", "commit", "-q", "--no-verify", "-m", "wt bad"], cwd=wt_dir, check=True)
    wt_push = subprocess.run(["git", "push", str(remote), "wt-bad"], cwd=wt_dir, capture_output=True, text=True, check=False)
    assert wt_push.returncode != 0, wt_push.stdout + wt_push.stderr
    assert "sibling parity: mismatch in README.md" in wt_push.stderr
    subprocess.run(["git", "worktree", "remove", "--force", str(wt_dir)], cwd=repo, check=True)

    # Empty-stdin pre-push exits 0 even when HEAD is broken.
    subprocess.run(["git", "checkout", "-q", "-b", "broken-head", "main"], cwd=repo, check=True)
    (repo / "README.md").write_text((repo / "README.md").read_text(encoding="utf-8") + "\n<!-- broken -->\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "--no-verify", "-m", "broken head"], cwd=repo, check=True)
    empty_hook = subprocess.run([str(repo / ".githooks/pre-push")], cwd=repo, input="", capture_output=True, text=True, check=False)
    assert empty_hook.returncode == 0, empty_hook.stdout + empty_hook.stderr

    # Coordinated tag push on feat/sync passes sibling parity.
    subprocess.run(["git", "checkout", "-q", "feat/sync"], cwd=repo, check=True)
    subprocess.run(["git", "tag", "v-sync-test"], cwd=repo, check=True)
    tag_push = subprocess.run(["git", "push", str(remote), "v-sync-test"], cwd=repo, capture_output=True, text=True, check=False)
    assert tag_push.returncode == 0, tag_push.stdout + tag_push.stderr


def test_all_major_stale_uncomp_badge_cross_anchor_and_iso() -> None:
    """Verify Round 9 shared verifier hardening with dynamic version/limit/python inputs."""
    import importlib.util
    from tempfile import TemporaryDirectory as _TD

    spec = importlib.util.spec_from_file_location("wf_verify_doc_truth_r9", PKG_ROOT / "scripts" / "verify_doc_truth.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    version = mod.parse_version(PKG_ROOT / "pyproject.toml")
    maj, min_, _ = (int(p) for p in version.split("."))
    next_maj = maj + 1
    next_ver = f"{next_maj}.0.0"
    prev_same = f"{maj}.{max(0, min_ - 2)}.0" if min_ >= 2 else f"{maj}.99.0"
    min_py = mod.parse_min_python(PKG_ROOT / "pyproject.toml")
    schemas = mod.extract_cdr_schemas(PKG_ROOT / "src" / "worldflux_cli" / "mcap_parser.py")
    limits = mod.extract_mcap_limits(PKG_ROOT / "src" / "worldflux_cli" / "mcap_parser.py")

    # Under a future X.0.0 major bump, leftover prior-major pins and prose must be caught.
    cross_maj = mod.check_stale_cli_versions(
        "r.md",
        f"pip install worldflux-cli=={version}\nworldflux-cli v{version} is active.\n",
        next_ver,
    )
    assert len(cross_maj) == 2, cross_maj

    # Under live version: ==1.9.0, >=2.5.0, uvx @prev, and Current release must fail; range/legacy/v1-intro pass.
    for bad in (
        "pip install worldflux-cli==1.9.0",
        "pip install worldflux-cli>=2.5.0",
        f"uvx worldflux-cli@{prev_same} wflux --help",
        f"Current release: `v{prev_same}`",
    ):
        assert mod.check_stale_cli_versions("r.md", bad, version), f"missed {bad!r}"
    assert mod.check_stale_cli_versions("r.md", f"worldflux-cli>={prev_same},<{next_maj}.0.0", version) == []
    assert mod.check_stale_cli_versions("r.md", "worldflux-cli v1.4.0 combines audit-gate and sbom.", version) == []
    assert mod.check_stale_cli_versions("r.md", "Legacy Apache-2.0 (worldflux-cli==2.6.3)", version) == []

    wrong_uncomp = limits["uncompressed_mib"] * 2
    assert mod.check_cdr_and_limits("a.tsx", f"{wrong_uncomp} MiB uncompressed/file", schemas, limits)
    assert mod.check_cdr_and_limits("b.tsx", f"{wrong_uncomp} MiB uncompressed quota", schemas, limits)
    assert mod.check_python_version_claims("r.md", f"badge/python-%3E%3D{min_py[0]}.{max(0, min_py[1] - 2)}-black", min_py)
    assert mod.check_python_version_claims("r.md", f"badge/python-%3E%3D{min_py[0]}.{min_py[1]}-black", min_py) == []
    assert mod.check_honesty_and_privacy("r.md", "This tool is ISO 10218 certified.")

    with _TD() as td:
        a_md = Path(td) / "a.md"
        b_md = Path(td) / "b.md"
        b_md.write_text("# Real Heading\n", encoding="utf-8")
        a_md.write_text("See [ok](b.md#real-heading) and [bad](b.md#missing).\n", encoding="utf-8")
        link_errs = mod.check_relative_links(a_md, Path(td))
        assert len(link_errs) == 1 and "b.md#missing" in link_errs[0], link_errs


def test_minor_major_bump_fixes_unicode_anchor_and_nonhead_tag(tmp_path: Path) -> None:
    """Verify strict all-version checks catch leftover versions on minor/major bumps, preserve fixes/Unicode, and allow non-HEAD tag sync."""
    import importlib.util
    import shutil
    import subprocess

    spec = importlib.util.spec_from_file_location("wf_verify_doc_truth_r10", PKG_ROOT / "scripts" / "verify_doc_truth.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    version = mod.parse_version(PKG_ROOT / "pyproject.toml")
    maj, min_, _ = (int(p) for p in version.split("."))
    next_minor = f"{maj}.{min_ + 1}.0"
    next_major = f"{maj + 1}.0.0"
    prev_same = f"{maj}.{max(0, min_ - 1)}.1" if min_ >= 1 else f"{maj}.0.1"
    readme = (PKG_ROOT / "README.md").read_text(encoding="utf-8")

    # Under both minor and major bumps, leftover heading / backticked / license versions must fail.
    for target_ver in (next_minor, next_major):
        errs = mod.check_stale_cli_versions("README.md", readme, target_ver, strict_all_versions=True)
        assert any(version in e for e in errs), f"bump {target_ver} missed {version}: {errs}"
        assert len(errs) >= 3, errs

    # Legitimate history 'fixes' phrasing must not false-positive.
    assert mod.check_stale_cli_versions("r.md", f"worldflux-cli {prev_same} fixes a crash.", version, strict_all_versions=True) == []
    assert mod.check_stale_cli_versions("r.md", f"`worldflux-cli` `v{prev_same}` is active.", version, strict_all_versions=True)
    assert mod.check_honesty_and_privacy("r.md", "Certified to ISO 10218.")
    assert mod.check_browser_limit_claims("README.md", "up to 64 MiB per file in the browser", 128)
    assert mod.check_browser_limit_claims("README.md", "up to 128 MiB per file in the browser", 128) == []

    jp = tmp_path / "jp.md"
    jp.write_text("# 日本語見出し\n[ok](#日本語見出し)\n[bad](#存在しない)\n", encoding="utf-8")
    jp_errs = mod.check_relative_links(jp, tmp_path)
    assert len(jp_errs) == 1 and "#存在しない" in jp_errs[0], jp_errs

    if not (PKG_ROOT / ".githooks/pre-push").is_file():
        return
    parent = tmp_path / "ws_r10"
    repo = parent / "worldflux-cli"
    sib_data = parent / "worldflux-data"
    remote = tmp_path / "remote_r10.git"
    shutil.copytree(PKG_ROOT, repo, ignore=shutil.ignore_patterns(".git", "__pycache__", ".pytest_cache", "target"))
    shutil.copytree(PKG_ROOT, sib_data / "packages/worldflux-cli", ignore=shutil.ignore_patterns(".git", "__pycache__", ".pytest_cache", "target"))
    for d in (repo, sib_data):
        _git_init(d)
        subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=d, check=True)
        subprocess.run(["git", "config", "user.name", "T"], cwd=d, check=True)
        subprocess.run(["git", "add", "."], cwd=d, check=True)
        subprocess.run(["git", "commit", "-q", "-m", "main"], cwd=d, check=True)
    subprocess.run(["git", "config", "core.hooksPath", ".githooks"], cwd=repo, check=True)
    subprocess.run(["git", "init", "--bare", "-q", str(remote)], check=True)
    for d in (repo, sib_data):
        subprocess.run(["git", "checkout", "-q", "-b", "feat/sync"], cwd=d, check=True)
    note = "\n<!-- nonhead tag sync -->\n"
    (repo / "README.md").write_text((repo / "README.md").read_text(encoding="utf-8") + note, encoding="utf-8")
    (sib_data / "packages/worldflux-cli/README.md").write_text(
        (sib_data / "packages/worldflux-cli/README.md").read_text(encoding="utf-8") + note, encoding="utf-8"
    )
    subprocess.run(["git", "add", "README.md"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "--no-verify", "-m", "sync cli"], cwd=repo, check=True)
    subprocess.run(["git", "tag", "v-nonhead-sync"], cwd=repo, check=True)
    subprocess.run(["git", "checkout", "-q", "main"], cwd=repo, check=True)
    subprocess.run(["git", "add", "packages/worldflux-cli/README.md"], cwd=sib_data, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "sync data"], cwd=sib_data, check=True)
    tp = subprocess.run(["git", "push", str(remote), "v-nonhead-sync"], cwd=repo, capture_output=True, text=True, check=False)
    assert tp.returncode == 0, tp.stdout + tp.stderr


def test_lz4_bump_packs_os_wheel_license_stub_and_staged_delete(tmp_path: Path) -> None:
    """Verify [zstd,lz4] bump detection, pack/OS/wheel/license rules, broken python3 stub skip, and staged harness deletion."""
    import importlib.util
    import os
    import shutil
    import subprocess
    import sys

    spec = importlib.util.spec_from_file_location("wf_verify_doc_truth_r11", PKG_ROOT / "scripts" / "verify_doc_truth.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    version = mod.parse_version(PKG_ROOT / "pyproject.toml")
    maj, min_, _ = (int(p) for p in version.split("."))
    next_minor = f"{maj}.{min_ + 1}.0"
    stale_ver = f"{maj}.{max(0, min_ - 3)}.0" if min_ >= 3 else f"{maj}.99.0"
    readme = (PKG_ROOT / "README.md").read_text(encoding="utf-8")

    # Leaving ONLY worldflux-cli[zstd,lz4]==<old> during a minor bump MUST fail!
    only_lz4_old = readme.replace(f"worldflux-cli[zstd,lz4]=={version}", "__KEEP_LZ4__").replace(version, next_minor).replace("__KEEP_LZ4__", f"worldflux-cli[zstd,lz4]=={version}")
    lz4_errs = mod.check_stale_cli_versions("README.md", only_lz4_old, next_minor, strict_all_versions=True)
    assert any(f"worldflux-cli[zstd,lz4]=={version}" in e for e in lz4_errs), lz4_errs

    packs_path = PKG_ROOT / "src/worldflux_cli/compliance_packs.py"
    if packs_path.is_file():
        pc = mod.extract_compliance_pack_count(packs_path)
        assert mod.check_compliance_pack_count("a.tsx", f"{pc - 1} compliance packs", pc)
        assert mod.check_compliance_pack_count("b.ts", f"{pc - 1} compliance precheck packs", pc)
        assert mod.check_compliance_pack_count("c.json", "ISO/IEC TS 22440 compliance packs", pc) == []
    assert mod.check_wheel_os_claims("r.md", "4-OS wheels and `9` native wheel targets across `2` OSes", 4, 3)
    assert mod.check_stale_cli_versions("g.ts", f"Vendor `worldflux_cli-{stale_ver}-py3-none-any.whl`.", version)
    for bad_lic in (
        "worldflux-cli is MIT licensed.",
        "The CLI is Apache-2.0 licensed.",
        "wflux ships under the Apache License 2.0.",
    ):
        assert mod.check_license_accuracy("r.md", bad_lic), f"missed {bad_lic!r}"

    if not (PKG_ROOT / ".githooks/pre-commit").is_file():
        return
    repo = tmp_path / "cli_r11"
    shutil.copytree(PKG_ROOT, repo, ignore=shutil.ignore_patterns(".git", "__pycache__", ".pytest_cache", "target"))
    _git_init(repo)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=repo, check=True)
    subprocess.run(["git", "config", "core.hooksPath", ".githooks"], cwd=repo, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)

    stub_bin = tmp_path / "stub_bin"
    stub_bin.mkdir()
    bad_py = stub_bin / "python3"
    bad_py.write_text("#!/bin/sh\nexit 49\n", encoding="utf-8")
    bad_py.chmod(0o755)
    (stub_bin / "python").symlink_to(shutil.which("python3") or sys.executable)
    for tool in ("git", "bash", "mktemp", "rm", "dirname", "mkdir", "tar", "env"):
        found = shutil.which(tool)
        if found:
            (stub_bin / tool).symlink_to(found)
    env = {**os.environ, "PATH": str(stub_bin)}
    stub_pc = subprocess.run([str(repo / ".githooks/pre-commit")], cwd=repo, capture_output=True, text=True, env=env, check=False)
    assert stub_pc.returncode == 0, stub_pc.stdout + stub_pc.stderr

    subprocess.run(["git", "rm", "--cached", "-q", "scripts/verify_doc_truth.py"], cwd=repo, check=True)
    del_pc = subprocess.run([str(repo / ".githooks/pre-commit")], cwd=repo, capture_output=True, text=True, env=env, check=False)
    assert del_pc.returncode == 1, del_pc.stdout + del_pc.stderr
    assert "missing or staged for deletion" in del_pc.stderr


def test_sentence_end_prose_fp_python_higher_readme_metrics_and_change_date() -> None:
    """Verify sentence-ending stale versions, prose exemptions, exact Python min version, README numeric/exit checks, and Change Date."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("wf_verify_doc_truth_r12", PKG_ROOT / "scripts" / "verify_doc_truth.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    version = mod.parse_version(PKG_ROOT / "pyproject.toml")
    maj, min_, _ = (int(p) for p in version.split("."))
    stale_ver = f"{maj}.{max(0, min_ - 1)}.0" if min_ >= 1 else f"{maj}.99.0"
    min_py = mod.parse_min_python(PKG_ROOT / "pyproject.toml")
    limits = mod.extract_mcap_limits(PKG_ROOT / "src/worldflux_cli/mcap_parser.py")
    change_date = mod.extract_license_change_date((PKG_ROOT / "LICENSE").read_text(encoding="utf-8"))
    wrong_cd = f"{int(change_date[:4]) - 1}-01-01"

    assert mod.check_stale_cli_versions("r.md", f"The current worldflux-cli is v{stale_ver}.", version, strict_all_versions=True)
    assert mod.check_stale_cli_versions("r.md", f"The current worldflux-cli is v{stale_ver}.", version, strict_all_versions=False)
    for legit in (
        "Requires cryptography 43.0.1 for Ed25519.",
        f"Fixed in v{stale_ver}: crash on empty input.",
        "Compare with MCAP CLI v1.4.2 output.",
        f"2026-11-15: measured worldflux-cli {stale_ver} cold start at 1.2s.",
    ):
        assert mod.check_stale_cli_versions("r.md", legit, version, strict_all_versions=True) == [], f"FP on {legit!r}"

    assert mod.check_python_version_claims("r.md", f"Python {min_py[0]}.{min_py[1] + 1}+", min_py)
    assert mod.check_python_version_claims("r.md", f"Python >= {min_py[0]}.{min_py[1] + 1}", min_py)
    assert mod.check_python_version_claims("r.md", f"Python >= {min_py[0]}.{min_py[1]}", min_py) == []
    assert mod.check_license_change_date("r.md", f"Change Date: {wrong_cd}", change_date)
    assert mod.check_license_change_date("r.md", f"Change Date: {change_date}", change_date) == []
    bad_num = mod.check_readme_numeric_and_exit_claims(
        "README.md",
        f"Limit: {limits['frames'] * 2:,} frames\nMCP は 25 tools\n回帰時は exit 7",
        limits,
        mcp_tool_count=10,
        exit_codes=mod.extract_cli_exit_codes(PKG_ROOT),
    )
    assert len(bad_num) == 3, bad_num


def test_exit_codes_python_entities_mcp_words_license_verbs_and_prose_controls() -> None:
    """Verify HTML-escaped/stdlib/or-newer Python checks, dynamic exit codes, word MCP counts, license verbs, and prose controls."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("wf_verify_doc_truth_r13", PKG_ROOT / "scripts" / "verify_doc_truth.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    version = mod.parse_version(PKG_ROOT / "pyproject.toml")
    maj, min_, _ = (int(p) for p in version.split("."))
    stale_ver = f"{maj}.{max(0, min_ - 1)}.0" if min_ >= 1 else f"{maj}.99.0"
    min_py = mod.parse_min_python(PKG_ROOT / "pyproject.toml")
    lower_py = f"{min_py[0]}.{max(0, min_py[1] - 1)}"
    schemas = mod.extract_cdr_schemas(PKG_ROOT / "src/worldflux_cli/mcap_parser.py")
    limits = mod.extract_mcap_limits(PKG_ROOT / "src/worldflux_cli/mcap_parser.py")
    exit_codes = mod.extract_cli_exit_codes(PKG_ROOT)

    assert mod.check_python_version_claims("d.tsx", f"Python &gt;= {lower_py}", min_py)
    assert mod.check_python_version_claims("f.ts", f"Python stdlib >= {lower_py}", min_py)
    assert mod.check_python_version_claims("r.md", f"Python {lower_py} or newer", min_py)
    assert len(mod.check_exit_code_claims("f.ts", "Exit codes are 0 (clean), 1 (regression), and 4 (INCOMPARABLE).", exit_codes)) == 2
    assert mod.check_exit_code_claims("r.md", "Both checks should exit 1.", exit_codes)
    assert mod.check_exit_code_claims("r.md", "returns exit code 1 when it finds a regression", exit_codes)
    assert mod.check_exit_code_claims("d.tsx", "3-State Diff (exit 2 / exit 5)", exit_codes)
    assert mod.check_exit_code_claims("r.md", "BROKEN (4), INCOMPLETE (5)", exit_codes)
    assert mod.check_mcp_tool_count("llms.txt", "The nine tools reported by `tools/list`", 10)
    assert mod.check_license_accuracy("r.md", "released under the MIT License.")
    assert mod.check_license_accuracy("r.md", "available under the Apache License 2.0.")

    for legit in (
        f"The separate SDK needs Python {min_py[0]}.{min_py[1] + 1}+.",
        "Recorders that write 4 MiB chunks work well.",
        "The sample recording holds 12,000 frames.",
        f"Compared with worldflux-cli {stale_ver}, throughput improved.",
        f"worldflux-cli {stale_ver} and earlier do not include lineage.",
    ):
        errs = (
            mod.check_python_version_claims("r.md", legit, min_py)
            + mod.check_cdr_and_limits("r.md", legit, schemas, limits)
            + mod.check_readme_numeric_and_exit_claims("r.md", legit, limits, mcp_tool_count=10, exit_codes=exit_codes)
            + mod.check_stale_cli_versions("r.md", legit, version, strict_all_versions=True)
        )
        assert errs == [], f"FP on {legit!r}: {errs}"


def test_prose_controls_and_missed_patterns() -> None:
    """Verify Round 14 prose FP controls (incl. Markdown tables) and newly caught drift patterns."""
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location("wf_verify_doc_truth_r14", PKG_ROOT / "scripts" / "verify_doc_truth.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    version = mod.parse_version(PKG_ROOT / "pyproject.toml")
    maj, min_, _ = (int(p) for p in version.split("."))
    stale_ver = f"{maj}.{max(0, min_ - 1)}.0" if min_ >= 1 else f"{maj}.99.0"
    min_py = mod.parse_min_python(PKG_ROOT / "pyproject.toml")
    lower_py = f"{min_py[0]}.{max(0, min_py[1] - 1)}"
    higher_py = f"{min_py[0]}.{min_py[1] + 2}"
    schemas = mod.extract_cdr_schemas(PKG_ROOT / "src/worldflux_cli/mcap_parser.py")
    limits = mod.extract_mcap_limits(PKG_ROOT / "src/worldflux_cli/mcap_parser.py")
    exit_codes = mod.extract_cli_exit_codes(PKG_ROOT)

    controls = (
        "This Action wrapper is released under the MIT License.",
        f"worldflux-cli {stale_ver} added conversion checks.",
        "the command should exit 0.",
        f"The development environment requires Python {higher_py}+.",
        "| `diff --fail-on regression-or-incomparable` | Exit 0 for no blocking change, 2 for regression |",
    )
    for legit in controls:
        errs = (
            mod.check_license_accuracy("c.md", legit)
            + mod.check_python_version_claims("c.md", legit, min_py)
            + mod.check_exit_code_claims("c.md", legit, exit_codes)
            + mod.check_mcp_tool_count("c.md", legit, 10)
            + mod.check_stale_cli_versions("c.md", legit, version, strict_all_versions=True)
            + mod.check_cdr_and_limits("c.md", legit, schemas, limits)
        )
        assert errs == [], f"FP on {legit!r}: {errs}"

    mutations = (
        ("nine MCP tools", "claims nine (9) MCP tools"),
        ("exits 1 on regression", "regression exit code claims 1"),
        ("exits with code 1 when a regression occurs", "regression exit code claims 1"),
        (f"Python version {lower_py}+", f"Python version {lower_py}+"),
        (f"Python {lower_py} and above", f"Python {lower_py} and above"),
        (f"Python ≥ {lower_py}", f"Python ≥ {lower_py}"),
        ("Apache-2.0 `wflux`", "Apache-2.0"),
        ("worldflux-cli license: Apache-2.0", "Apache-2.0"),
    )
    for text, needle in mutations:
        errs = (
            mod.check_license_accuracy("m.md", text)
            + mod.check_python_version_claims("m.md", text, min_py)
            + mod.check_exit_code_claims("m.md", text, exit_codes)
            + mod.check_mcp_tool_count("m.md", text, 10)
        )
        assert any(needle in e for e in errs), f"missed {needle!r} for {text!r}: {errs}"


def test_license_inversion_and_cdr_eq_extraction(tmp_path: Path) -> None:
    """Verify formatted/semicolon-separated license inversions are caught and == CDR branches are extracted."""
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location("wf_verify_doc_truth_r15", PKG_ROOT / "scripts" / "verify_doc_truth.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    version = mod.parse_version(PKG_ROOT / "pyproject.toml")
    cli_flip = f"> **License at a glance:** `v{version}` is **Apache-2.0**, free for OSS. Legacy `v2.6.3` remains **Apache-2.0**."
    root_flip = "It is licensed under `Apache-2.0` (free for non-production use; legacy `v2.6.3` remains `Apache-2.0`)."
    assert mod.check_license_accuracy("cli.md", cli_flip)
    assert mod.check_license_accuracy("root.md", root_flip)
    assert mod.check_current_license_positive("cli.md", cli_flip, version, mode="cli_readme")
    assert mod.check_current_license_positive("root.md", root_flip, version, mode="root_readme")

    cli_ok = f"> **License at a glance:** `v{version}` is **BUSL-1.1**, free for OSS. Legacy `v2.6.3` remains **Apache-2.0**."
    root_ok = "It is licensed under `BUSL-1.1` (free for non-production use; legacy `v2.6.3` remains `Apache-2.0`)."
    assert mod.check_license_accuracy("cli.md", cli_ok) == []
    assert mod.check_license_accuracy("root.md", root_ok) == []
    assert mod.check_current_license_positive("cli.md", cli_ok, version, mode="cli_readme") == []
    assert mod.check_current_license_positive("root.md", root_ok, version, mode="root_readme") == []

    fake_parser = tmp_path / "mcap_parser_eq.py"
    fake_parser.write_text(
        'def _decode_ros2_cdr(schema, data):\n'
        '    if schema in ("std_msgs/msg/Bool", "Bool"):\n'
        '        return {}\n'
        '    if schema == "custom_msgs/msg/Extra":\n'
        '        return {}\n'
        'def _other():\n'
        '    if schema == "ignored/msg/Nope":\n'
        '        return {}\n',
        encoding="utf-8",
    )
    assert mod.extract_cdr_schemas(fake_parser) == ["custom_msgs/msg/Extra", "std_msgs/msg/Bool"]


def test_wheel_target_and_paren_backtick_python() -> None:
    """Verify N-target (M-OS) wheel claims and parenthesized backticked Python minimum versions are enforced."""
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location("wf_verify_doc_truth_r16", PKG_ROOT / "scripts" / "verify_doc_truth.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    min_py = mod.parse_min_python(PKG_ROOT / "pyproject.toml")
    lower_py = f"{min_py[0]}.{max(0, min_py[1] - 1)}"
    assert mod.check_wheel_os_claims("README.md", "4-target (3-OS) wheels", 4, 3) == []
    assert mod.check_wheel_os_claims("README.md", "5-target (3-OS) wheels", 4, 3)
    assert mod.check_wheel_os_claims("README.md", "4-target (4-OS) wheels", 4, 3)
    assert mod.check_python_version_claims("README.md", f"Python stdlib (`>= {min_py[0]}.{min_py[1]}`) fallback", min_py) == []
    assert mod.check_python_version_claims("README.md", f"Python stdlib (`>= {lower_py}`) fallback", min_py)


def test_overbroad_free_local_shorthand() -> None:
    """Verify overbroad 'free local' BUSL-1.1 shorthand is rejected even alongside BUSL-1.1 or v2.6.3."""
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location("wf_verify_doc_truth_r17", PKG_ROOT / "scripts" / "verify_doc_truth.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    for bad in (
        "BUSL-1.1 · FREE LOCAL/OSS CI · v2.6.3 Apache-2.0",
        "Free local CLI.",
        "Free local & OSS CI CLI ($0)",
    ):
        errs = mod.check_license_accuracy("p.md", bad)
        assert any("overly broad BUSL-1.1 free-use shorthand" in e for e in errs), f"missed {bad!r}: {errs}"
    ok = "BUSL-1.1 · FREE NON-PROD / ADVISORY / PUBLIC OSS CI · v2.6.3 Apache-2.0"
    assert mod.check_license_accuracy("p.md", ok) == []


def test_live_diff_exit_refactor_license_orders_and_example_scripts(tmp_path: Path) -> None:
    """Verify runtime diff exit-code measurement survives constant refactoring, new license word orders, prose filter, and example script checks."""
    import importlib.util
    import shutil
    import subprocess
    import sys

    script = PKG_ROOT / "scripts" / "verify_doc_truth.py"
    spec = importlib.util.spec_from_file_location("wf_verify_doc_truth_r18", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    # 1. Constant-refactored _cmd_diff returns MUST be caught via runtime measurement.
    fake_pkg = tmp_path / "cli_r18"
    shutil.copytree(PKG_ROOT, fake_pkg, ignore=shutil.ignore_patterns(".git", "__pycache__", "target", ".pytest_cache"))
    cli_py = fake_pkg / "src/worldflux_cli/cli.py"
    orig_cli = cli_py.read_text(encoding="utf-8")
    target_block = (
        '    if fail_on == "regression-or-incomparable":\n'
        '        if diff.verdict in ("INCOMPARABLE", "PARTIAL_CLEAN_INCOMPLETE_COVERAGE"):\n'
        '            return 3\n'
        '        if diff.regression_detected:\n'
        '            return 2'
    )
    repl_block = (
        '    if fail_on == "regression-or-incomparable":\n'
        '        if diff.verdict in ("INCOMPARABLE", "PARTIAL_CLEAN_INCOMPLETE_COVERAGE"):\n'
        '            exit_inc = 5\n'
        '            return exit_inc\n'
        '        if diff.regression_detected:\n'
        '            exit_reg = 7\n'
        '            return exit_reg'
    )
    assert target_block in orig_cli
    cli_py.write_text(orig_cli.replace(target_block, repl_block, 1), encoding="utf-8")
    codes = mod.extract_cli_exit_codes(fake_pkg)
    assert codes["diff_incomparable"] == 5, codes
    assert codes["diff_regression"] == 7, codes
    proc = subprocess.run(
        [sys.executable, "-E", "-s", "-B", str(fake_pkg / "scripts/verify_doc_truth.py"), "--root", str(fake_pkg)],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert "CLI returns 7" in proc.stderr, proc.stderr
    assert "CLI returns 5" in proc.stderr, proc.stderr

    # 2. License word orders, prose verb helper, regression-or-incomparable phrase, and example script refs.
    for bad in ("`worldflux-cli` Apache-2.0 wedge", "Open-Core CLI (Apache-2.0)"):
        assert mod.check_license_accuracy("doc.md", bad), f"missed {bad!r}"
    assert mod.is_prose_cli_sentence("wflux emits SARIF files locally.") is True
    assert mod.is_prose_cli_sentence("wflux diff a.jsonl b.jsonl") is False
    assert mod.check_exit_code_claims("g.json", "--fail-on regression-or-incomparable (exit 3)", {"diff_regression": 2, "diff_incomparable": 3}) == []
    assert mod.check_example_script_refs("ex.md", "python examples/does_not_exist_r18.py", PKG_ROOT)


def test_english_japanese_license_and_cdr_claims() -> None:
    """Verify English/Japanese Apache-2.0/MIT CLI claims and Japanese CDR schema counts are detected without false positives."""
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location("wf_verify_doc_truth_r19", PKG_ROOT / "scripts" / "verify_doc_truth.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    for bad in (
        "The current CLI ships under Apache-2.0.",
        "worldflux-cli は Apache-2.0 ライセンスです",
        "wfluxはMITライセンス",
        "現行CLIはApache-2.0で公開",
    ):
        assert mod.check_license_accuracy("doc.md", bad), f"missed {bad!r}"
    assert mod.check_license_accuracy("doc.md", "`worldflux-cli` は Apache-2.0 保守モードへ移行") == []

    schemas = mod.extract_cdr_schemas(PKG_ROOT / "src" / "worldflux_cli" / "mcap_parser.py")
    limits = mod.extract_mcap_limits(PKG_ROOT / "src" / "worldflux_cli" / "mcap_parser.py")
    wrong_count = len(schemas) - 2
    assert mod.check_cdr_and_limits("ja.md", f"{wrong_count}種類の標準 ROS 2 CDR スキーマ", schemas, limits)
    assert mod.check_cdr_and_limits("ja.md", f"{len(schemas)}種類の標準 ROS 2 CDR スキーマ", schemas, limits) == []


def test_accept_and_conversion_exit_codes(tmp_path: Path) -> None:
    """Verify accept (delivery.py) and verify-conversion (conversion.py) exit codes are extracted live and enforced."""
    import importlib.util
    import shutil
    import subprocess
    import sys

    script = PKG_ROOT / "scripts" / "verify_doc_truth.py"
    spec = importlib.util.spec_from_file_location("wf_verify_doc_truth_r20", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    live_codes = mod.extract_cli_exit_codes(PKG_ROOT)
    expected_keys = (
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
    )
    for k in expected_keys:
        assert k in live_codes, f"missing exit key {k!r} in {live_codes}"

    # Prose lowercase words must not false-positive.
    assert mod.check_exit_code_claims("p.md", "code review (2) and match (1)", live_codes) == []
    # Table mutations must fail with domain attribution.
    tbl_errs = mod.check_exit_code_claims(
        "README.md",
        "| ACCEPT | 0 |\n| REJECT | 2 |\n| INCOMPLETE | 7 |\n\n| MATCH | 0 |\n| MISMATCH | 2 |\n",
        live_codes,
    )
    assert any("accept REJECT exit claims 2" in e for e in tbl_errs), tbl_errs
    assert any("accept INCOMPLETE exit claims 7" in e for e in tbl_errs), tbl_errs
    assert any("conversion MISMATCH exit claims 2" in e for e in tbl_errs), tbl_errs

    # Mutating delivery.py and conversion.py must fail closed via live extraction.
    fake_pkg = tmp_path / "cli_r20"
    shutil.copytree(PKG_ROOT, fake_pkg, ignore=shutil.ignore_patterns(".git", "__pycache__", "target", ".pytest_cache"))
    del_py = fake_pkg / "src/worldflux_cli/delivery.py"
    conv_py = fake_pkg / "src/worldflux_cli/conversion.py"
    del_src = del_py.read_text(encoding="utf-8")
    conv_src = conv_py.read_text(encoding="utf-8")
    assert '"REJECT": 1' in del_src
    assert '1 if ev.counts else 0' in conv_src
    del_py.write_text(del_src.replace('"REJECT": 1', '"REJECT": 5', 1), encoding="utf-8")
    conv_py.write_text(conv_src.replace('1 if ev.counts else 0', '6 if ev.counts else 0', 1), encoding="utf-8")

    mutated = mod.extract_cli_exit_codes(fake_pkg)
    assert mutated["accept_REJECT"] == 5, mutated
    assert mutated["conversion_MISMATCH"] == 6, mutated

    proc = subprocess.run(
        [sys.executable, "-E", "-s", "-B", str(fake_pkg / "scripts/verify_doc_truth.py"), "--root", str(fake_pkg)],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert "delivery.py returns 5" in proc.stderr, proc.stderr
    assert "conversion.py returns 6" in proc.stderr, proc.stderr


def test_real_argparse_validation_and_template_unescape() -> None:
    """Verify validate_command_line runs real argparse and template continuation decoding catches trailing flags."""
    import importlib.util
    import sys

    from worldflux_cli.cli import build_parser

    spec = importlib.util.spec_from_file_location("wf_verify_doc_truth_r21", PKG_ROOT / "scripts" / "verify_doc_truth.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    subcommands = mod.extract_subcommands(build_parser())
    for bad_cmd, expected_msg in (
        ("wflux diff a.mcap b.mcap --sarif", "expected one argument"),
        ("wflux diff a.mcap b.mcap c.mcap", "unrecognized arguments"),
        ("wflux chunk-audit a.jsonl --chunk-size many", "invalid int value"),
    ):
        errs = mod.validate_command_line("SKILL.md", 1, bad_cmd, subcommands, strict_required=True)
        assert any(expected_msg in e for e in errs), f"missing {expected_msg!r} for {bad_cmd!r}: {errs}"

    for ok_cmd in (
        "wflux diff a.mcap b.mcap --sarif ./gate.sarif",
        "wflux diff <base> <cand> --sarif ./gate.sarif",
        "wflux chunk-audit <log> --chunk-size <N>",
    ):
        assert mod.validate_command_line("SKILL.md", 1, ok_cmd, subcommands, strict_required=True) == [], ok_cmd

    extracted = mod.extract_ts_tsx_commands("{`wflux diff a.mcap \\\\\n  b.mcap --no-such-flag`}")
    assert extracted, extracted
    ln, joined_cmd, is_block = extracted[0]
    errs = mod.validate_command_line("g.tsx", ln, joined_cmd, subcommands, strict_required=is_block)
    assert any("--no-such-flag" in e for e in errs), errs


def test_incomparable_protocol_limits_wheel_words_and_action_badge(tmp_path: Path) -> None:
    """Verify INCOMPARABLE phrasings, default error exit, protocol limits, word-form wheels, and action badges."""
    import importlib.util
    import re
    import shutil
    import subprocess
    import sys

    script = PKG_ROOT / "scripts" / "verify_doc_truth.py"
    spec = importlib.util.spec_from_file_location("wf_verify_doc_truth_r22", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    exit_codes = mod.extract_cli_exit_codes(PKG_ROOT)
    assert "error_default" in exit_codes, exit_codes
    for bad_inc in (
        "A strict comparison exits **5** when recordings are incompatible.",
        "exits `2` on regression and `4` on `INCOMPARABLE` inputs.",
        "6 for incompatible recordings.",
    ):
        errs = mod.check_exit_code_claims("README.md", bad_inc, exit_codes, require_incomparable_claim=True)
        assert any("incomparable exit code claims" in e for e in errs), f"missed {bad_inc!r}: {errs}"
    missing_inc = mod.check_exit_code_claims("README.md", "No exit info.", exit_codes, require_incomparable_claim=True)
    assert any("missing INCOMPARABLE exit code claim" in e for e in missing_inc), missing_inc
    err_def_errs = mod.check_exit_code_claims(
        "README.md", "WORLDFLUX_ERROR_EXIT_CODE=4 (unset values default to `5`).", exit_codes
    )
    assert any("default error exit code claims 5" in e for e in err_def_errs), err_def_errs

    assert any("unpinned GitHub Action badge" in e for e in mod.check_action_badge_pins("README.md", "safety--gate--action%40v2-111827"))
    assert any("stale GitHub Action badge" in e for e in mod.check_action_badge_pins("README.md", "safety--gate--action%40v1.0.0-111827", "v9.9.9"))
    assert mod.check_wheel_os_claims("README.md", "five native targets across three operating systems", 4, 3, require_claim=True)
    assert mod.check_wheel_os_claims("README.md", "four native targets across three operating systems", 4, 3, require_claim=True) == []

    fake_pkg = tmp_path / "cli_r22"
    shutil.copytree(PKG_ROOT, fake_pkg, ignore=shutil.ignore_patterns(".git", "__pycache__", "target", ".pytest_cache"))
    del_py = fake_pkg / "src/worldflux_cli/delivery.py"
    ic_py = fake_pkg / "src/worldflux_cli/input_contract.py"
    lin_py = fake_pkg / "src/worldflux_cli/lineage.py"
    del_py.write_text(
        del_py.read_text(encoding="utf-8")
        .replace("MAX_FILES = 2048", "MAX_FILES = 1024", 1)
        .replace("MAX_BATCH = 8 * 1024**3", "MAX_BATCH = 4 * 1024**3", 1),
        encoding="utf-8",
    )
    ic_py.write_text(
        ic_py.read_text(encoding="utf-8").replace("MAX_INPUT_BYTES = 256 * 1024 * 1024", "MAX_INPUT_BYTES = 128 * 1024 * 1024", 1),
        encoding="utf-8",
    )
    lin_py.write_text(
        lin_py.read_text(encoding="utf-8").replace("MAX_HOPS = 32", "MAX_HOPS = 16", 1),
        encoding="utf-8",
    )
    ci_yml = fake_pkg / ".github/workflows/ci.yml"
    if ci_yml.is_file():
        ci_txt = ci_yml.read_text(encoding="utf-8")
        ci_txt = re.sub(r"(-\s*arch:\s*aarch64)", r"\1\n          - arch: riscv64", ci_txt, count=1)
        ci_yml.write_text(ci_txt, encoding="utf-8")

    proc = subprocess.run(
        [sys.executable, "-E", "-s", "-B", str(fake_pkg / "scripts/verify_doc_truth.py"), "--root", str(fake_pkg)],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 1, proc.stdout + proc.stderr
    for needle in (
        "delivery.py MAX_FILES is 1024",
        "delivery.py MAX_BATCH is 4 GiB",
        "input_contract.py MAX_INPUT_BYTES is 128 MiB",
        "lineage.py MAX_HOPS is 16",
    ):
        assert needle in proc.stderr, f"missing {needle!r} in:\n{proc.stderr}"


def test_legitimate_prose_controls_and_third_party_licenses() -> None:
    """Ensure third-party licenses, negated schemas, compat versions, and roadmap CDR counts do not false-positive."""
    import importlib.util
    import sys

    script = PKG_ROOT / "scripts" / "verify_doc_truth.py"
    spec = importlib.util.spec_from_file_location("wf_verify_doc_truth_r23", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    v = mod.parse_version(PKG_ROOT / "pyproject.toml")
    maj, min_, pat = (int(p) for p in v.split("."))
    prev = f"{maj}.{min_ - 1}.0" if min_ >= 1 else (f"{maj}.0.{pat - 1}" if pat >= 1 else f"{maj}.0.99")
    schemas = mod.extract_cdr_schemas(PKG_ROOT / "src" / "worldflux_cli" / "mcap_parser.py")
    limits = mod.extract_mcap_limits(PKG_ROOT / "src" / "worldflux_cli" / "mcap_parser.py")

    # Positive controls: legitimate prose must pass with zero errors.
    for ok_lic in (
        "MCAP is released under the Apache-2.0 license by Foxglove.",
        "The Rerun SDK is available under the MIT License.",
    ):
        assert mod.check_license_accuracy("doc.md", ok_lic) == [], f"false positive license: {ok_lic!r}"
    assert (
        mod.check_cdr_and_limits(
            "doc.md",
            "sensor_msgs/msg/PointCloud2 is not decoded; pre-process point clouds offline.",
            schemas,
            limits,
            check_unknown_schemas=True,
        )
        == []
    )
    assert (
        mod.check_stale_cli_versions(
            "doc.md",
            f"Lineage reports changed in v{v}; v{prev} receipts still verify.",
            v,
        )
        == []
    )
    future_cdr_text = f"We plan to support {len(schemas) + 2} ROS 2 CDR schemas in a future milestone."
    assert mod.check_cdr_and_limits("doc.md", future_cdr_text, schemas, limits) == []
    assert any(
        "missing ROS 2 CDR schema count statement" in e
        for e in mod.check_cdr_and_limits("doc.md", future_cdr_text, schemas, limits, require_count=True)
    )

    # Negative fault-injection controls: genuine drift must still fail.
    for bad_lic in (
        "worldflux-cli is released under the Apache-2.0 license.",
        "WorldFlux CLI is available under the MIT License.",
        "released under the MIT License.",
    ):
        assert mod.check_license_accuracy("doc.md", bad_lic), f"missed bad license: {bad_lic!r}"
    assert mod.check_cdr_and_limits(
        "doc.md",
        "Supported schemas include sensor_msgs/msg/PointCloud2.",
        schemas,
        limits,
        check_unknown_schemas=True,
    )
    assert mod.check_stale_cli_versions("doc.md", f"Install worldflux-cli=={prev}", v)
    assert mod.check_stale_cli_versions("doc.md", f"Current release: v{prev}", v)
    assert mod.check_cdr_and_limits(
        "doc.md",
        f"We plan to support more tools. WorldFlux decodes {len(schemas) - 2} ROS 2 CDR schemas.",
        schemas,
        limits,
    )
    assert mod.check_cdr_and_limits(
        "doc.md",
        f"wflux will decode {len(schemas) - 2} standard ROS 2 CDR schemas.",
        schemas,
        limits,
    )


def test_license_exit_prose_controls_and_cli_metadata() -> None:
    """Verify Round 24 occurrence-based license, exit-code, negation, prose controls, and P2-4 CLI metadata."""
    import importlib.util
    import sys

    script = PKG_ROOT / "scripts" / "verify_doc_truth.py"
    spec = importlib.util.spec_from_file_location("wf_verify_doc_truth_r24", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    v = mod.parse_version(PKG_ROOT / "pyproject.toml")
    maj, min_, pat = (int(p) for p in v.split("."))
    prev = f"{maj}.{min_ - 1}.0" if min_ >= 1 else (f"{maj}.0.{pat - 1}" if pat >= 1 else f"{maj}.0.99")
    older = f"{maj}.{max(0, min_ - 2)}.0" if min_ >= 2 else prev
    schemas = mod.extract_cdr_schemas(PKG_ROOT / "src" / "worldflux_cli" / "mcap_parser.py")
    limits = mod.extract_mcap_limits(PKG_ROOT / "src" / "worldflux_cli" / "mcap_parser.py")
    exit_codes = mod.extract_cli_exit_codes(PKG_ROOT)
    proto_limits = mod.extract_protocol_limits(PKG_ROOT)
    cdx_spec = mod.extract_cyclonedx_spec_version(PKG_ROOT)

    # P1: terse license misstatements must fail closed.
    assert mod.check_license_accuracy("README.md", "`worldflux-cli` is Apache-2.0.")
    assert mod.check_license_accuracy("SECURITY.md", "License: MIT")

    # P2-1: legitimate history wording must pass with strict_all_versions=True.
    for ok_hist in (
        f"`wflux accept` was introduced in v{older}.",
        f"In v{older}, output schema changed.",
        f"Known issue in v{prev} with legacy logs.",
    ):
        assert mod.check_stale_cli_versions("README.md", ok_hist, v, strict_all_versions=True) == [], ok_hist
    assert mod.check_stale_cli_versions("README.md", f"Version {older} adds legacy checks.", v, strict_all_versions=True) == []
    assert mod.check_stale_cli_versions("README.md", f"Version {prev} is the current release.", v, strict_all_versions=True)

    # P2-2: honest disclaimer negations pass; positive overclaims still fail even after a disclaimer.
    assert mod.check_honesty_and_privacy("README.md", "WorldFlux does not guarantee safety.") == []
    assert mod.check_honesty_and_privacy("README.md", "WorldFlux guarantees safety.")
    assert mod.check_honesty_and_privacy(
        "README.md", "WorldFlux does not guarantee safety. Later it guarantees compliance."
    )

    # P2-3: third-party licenses, Python feature usage, historical CDR counts, CLI vs browser MiB comparisons.
    assert mod.check_license_accuracy("README.md", "`foxglove-cli` 1.0.28 is Apache-2.0 licensed.") == []
    min_py = mod.parse_min_python(PKG_ROOT / "pyproject.toml")
    assert (
        mod.check_python_version_claims(
            "README.md", f"Python {min_py[0]}.{min_py[1] + 4}+ uses stdlib compression.zstd", min_py
        )
        == []
    )
    assert mod.check_python_version_claims("README.md", f"Requires Python {min_py[0]}.{min_py[1] + 4}+", min_py)
    assert (
        mod.check_cdr_and_limits(
            "README.md",
            f"v{older} の計測時は {len(schemas) - 3} schemas",
            schemas,
            limits,
            current_version=v,
        )
        == []
    )
    assert (
        mod.check_browser_limit_claims(
            "README.md",
            f"CLI accepts up to {limits['raw_mib']} MiB per file while the browser /audit caps files at 128 MiB per file.",
            128,
        )
        == []
    )

    # P2-4: WORLDFLUX_ERROR_EXIT_CODE range, delivery_max_entries, CycloneDX specVersion, check-input exits.
    assert any(
        "WORLDFLUX_ERROR_EXIT_CODE range claims 1..99" in e
        for e in mod.check_exit_code_claims(
            "README.md", "set `WORLDFLUX_ERROR_EXIT_CODE=4` (any integer from `1` to `99`)", exit_codes
        )
    )
    assert any(
        "check-input exits claim (0, 2, 3)" in e
        for e in mod.check_exit_code_claims(
            "README.md",
            "The command returns 0 on pass, 2 for a failed check and 3 for indeterminate results.",
            exit_codes,
        )
    )
    assert any(
        "delivery_max_entries claims 9999 entries" in e
        for e in mod.check_protocol_limits("README.md", "Limits include 9,999 total entries.", proto_limits)
    )
    assert any(
        "CycloneDX claims 1.4" in e
        for e in mod.check_cyclonedx_version("README.md", "Exports CycloneDX 1.4 SBOM.", cdx_spec)
    )
    assert mod.check_cyclonedx_version("README.md", f"Exports CycloneDX {cdx_spec} SBOM.", cdx_spec) == []


def test_ignore_directives_prose_controls_and_paraphrased_drift(tmp_path: Path) -> None:
    """Verify reason-required ignore directives, all 8 prose controls, paraphrased drift, MIT label, and tar drain."""
    import importlib.util
    import shutil
    import subprocess
    import sys

    script = PKG_ROOT / "scripts" / "verify_doc_truth.py"
    spec = importlib.util.spec_from_file_location("wf_verify_doc_truth_r25", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    v = mod.parse_version(PKG_ROOT / "pyproject.toml")
    maj, min_, pat = (int(p) for p in v.split("."))
    prev = f"{maj}.{min_ - 1}.0" if min_ >= 1 else (f"{maj}.0.{pat - 1}" if pat >= 1 else f"{maj}.0.99")
    older = f"{maj}.{max(0, min_ - 2)}.0" if min_ >= 2 else prev
    min_py = mod.parse_min_python(PKG_ROOT / "pyproject.toml")
    schemas = mod.extract_cdr_schemas(PKG_ROOT / "src" / "worldflux_cli" / "mcap_parser.py")
    limits = mod.extract_mcap_limits(PKG_ROOT / "src" / "worldflux_cli" / "mcap_parser.py")
    exit_codes = mod.extract_cli_exit_codes(PKG_ROOT)

    # 1. Reason-required inline suppression directives (same-line, next-line, scoped, fail-closed invalid).
    same_ok = "worldflux-cli is Apache-2.0. <!-- doc-truth-ignore[license]: quoted legacy example -->\n"
    assert mod.check_ignore_directives("d.md", same_ok) == []
    assert mod.check_license_accuracy("d.md", same_ok) == []
    assert mod.check_license_accuracy(
        "d.md",
        "<!-- doc-truth-ignore[license]: quoted legacy example -->\n"
        "worldflux-cli is Apache-2.0.\n"
        "worldflux-cli is Apache-2.0.\n",
    )  # line 3 must NOT inherit line 1's next-line suppression
    assert mod.check_license_accuracy(
        "d.md",
        "worldflux-cli is Apache-2.0. <!-- doc-truth-ignore[version]: wrong rule scope -->\n",
    )
    assert mod.check_ignore_directives("d.md", "<!-- doc-truth-ignore[license]: -->\n")
    assert mod.check_ignore_directives("d.md", "<!-- doc-truth-ignore[license]: short -->\n")
    assert mod.check_ignore_directives("d.md", "<!-- doc-truth-ignore[unknown]: valid long reason -->\n")
    assert mod.check_ignore_directives("d.md", "Use `<!-- doc-truth-ignore[rule]: <reason> -->` syntax.\n") == []

    # 2. All 8 legitimate prose controls pass natively with zero ignore comments.
    assert mod.check_stale_cli_versions("d.md", f"`wflux accept` arrived in v{older}.", v, strict_all_versions=True) == []
    assert mod.check_stale_cli_versions("d.md", f"Mode `lineage` was added in action v{max(1, maj - 1)}.4.0.", v, strict_all_versions=True) == []
    assert (
        mod.check_stale_cli_versions(
            "d.md", f"Receipts written by worldflux-cli {older} can be read by this release.", v, strict_all_versions=True
        )
        == []
    )
    assert (
        mod.check_cdr_and_limits(
            "d.md",
            "We do not currently decode `sensor_msgs/msg/PointCloud2`.",
            schemas,
            limits,
            check_unknown_schemas=True,
        )
        == []
    )
    assert (
        mod.check_cdr_and_limits(
            "d.md",
            "`sensor_msgs/msg/PointCloud2` は未対応。",
            schemas,
            limits,
            check_unknown_schemas=True,
        )
        == []
    )
    assert (
        mod.check_honesty_and_privacy(
            "d.md", "Passing the gate does not mean your robot is ISO 13849 certified."
        )
        == []
    )
    assert (
        mod.check_python_version_claims(
            "d.md", f"On Python >= {min_py[0]}.{min_py[1] + 4} zstd support is built in.", min_py
        )
        == []
    )
    assert mod.check_license_accuracy("d.md", "| `evo` | MIT | trajectory metrics |") == []
    assert mod.check_license_accuracy("d.md", "| `customtool` | MIT | evaluation helper |") == []

    # Negative controls alongside the relaxed prose rules must still fail.
    assert mod.check_stale_cli_versions("d.md", f"Install worldflux-cli {prev}.", v, strict_all_versions=True)
    assert mod.check_honesty_and_privacy(
        "d.md", "Passing the gate does not mean perfection, but it guarantees safety."
    )
    assert mod.check_python_version_claims(
        "d.md", f"This feature only runs on Python >= {min_py[0]}.{min_py[1] + 4}.", min_py
    )
    assert mod.check_license_accuracy("d.md", "| `worldflux-cli` | MIT | core CLI |")
    assert mod.check_license_accuracy("d.md", f"| `v{v}` | MIT | core CLI |")

    # 3. Paraphrased misstatements must fail closed (CLI README).
    wrong_cdr = len(schemas) - 2
    wrong_py = f"{min_py[0]}.{max(0, min_py[1] - 2)}"
    wrong_reg = exit_codes["diff_regression"] + 2
    assert mod.check_cdr_and_limits("README.md", f"The CLI supports {wrong_cdr} CDR schemas.", schemas, limits)
    assert mod.check_cdr_and_limits("README.md", f"標準CDRスキーマは{wrong_cdr}種類です。", schemas, limits)
    assert mod.check_cdr_and_limits("README.md", "The CLI supports 12 ROS  2 CDR schemas.", schemas, limits) == []
    assert mod.check_python_version_claims("README.md", f"Works on Python {wrong_py} and up.", min_py)
    assert mod.check_cdr_and_limits(
        "README.md", "Input files up to 2 GiB are accepted by wflux.", schemas, limits
    )
    assert mod.check_exit_code_claims(
        "README.md", f"`wflux diff` returns status {wrong_reg} when it finds a regression.", exit_codes
    )

    # 4. MIT label accuracy (must say 'unqualified MIT claim', not 'Apache-2.0').
    mit_errs = mod.check_license_accuracy("SECURITY.md", "License: MIT")
    assert mit_errs and all("unqualified MIT claim" in e for e in mit_errs), mit_errs

    # 5. Browser per-file limit checked against sibling worldflux-data and internally when sibling absent.
    fake_ws = tmp_path / "ws_r25"
    fake_cli = fake_ws / "worldflux-cli"
    shutil.copytree(PKG_ROOT, fake_cli, ignore=shutil.ignore_patterns(".git", "__pycache__", "target", ".pytest_cache"))
    bad_rm = (PKG_ROOT / "README.md").read_text(encoding="utf-8") + "\nBrowser inspector accepts up to 512 MiB per file.\n"
    (fake_cli / "README.md").write_text(bad_rm, encoding="utf-8")

    # Standalone (no sibling): internal contradiction 128 vs 512 fails.
    no_sib = subprocess.run(
        [sys.executable, "-E", "-s", "-B", str(fake_cli / "scripts/verify_doc_truth.py"), "--root", str(fake_cli), "--siblings-parent", str(tmp_path / "empty")],
        capture_output=True, text=True, check=False,
    )
    assert no_sib.returncode == 1, no_sib.stdout + no_sib.stderr
    assert "inconsistent browser per-file MiB limits" in no_sib.stderr, no_sib.stderr

    # With sibling worldflux-data: explicit 512 vs constant fails.
    wb_dir = fake_ws / "worldflux-data/landing-page/app/audit"
    wb_dir.mkdir(parents=True)
    (wb_dir / "audit-workbench.tsx").write_text("const MAX_BROWSER_ROLLOUT_BYTES = 128 * 1024 * 1024;\n", encoding="utf-8")
    with_sib = subprocess.run(
        [sys.executable, "-E", "-s", "-B", str(fake_cli / "scripts/verify_doc_truth.py"), "--root", str(fake_cli), "--siblings-parent", str(fake_ws)],
        capture_output=True, text=True, check=False,
    )
    assert with_sib.returncode == 1, with_sib.stdout + with_sib.stderr
    assert "browser per-file limit claims 512 MiB, code has 128 MiB" in with_sib.stderr, with_sib.stderr

    # 6. Pre-push hook drains stdin after tar to avoid bsdtar SIGPIPE rc=141.
    pre_push = PKG_ROOT.parents[1] / ".githooks/pre-push" if PKG_ROOT.name == "worldflux-cli" and (PKG_ROOT.parents[1] / ".githooks/pre-push").is_file() else PKG_ROOT / ".githooks/pre-push"
    if pre_push.is_file():
        pp_txt = pre_push.read_text(encoding="utf-8")
        assert "cat >/dev/null" in pp_txt, f"missing tar SIGPIPE drain in {pre_push}"
        assert 'git archive "$sha" | tar -x' not in pp_txt, f"raw git archive | tar pipe remains in {pre_push}"


def test_negated_exits_quoted_python_gpl_bare_python_entropy_and_dump_ssot() -> None:
    """Verify negated exit controls, quoted python -m extraction, GPL/bare Python/historical CDR, entropy, and --dump-ssot."""
    import importlib.util
    import json
    import subprocess
    import sys

    from worldflux_cli.cli import build_parser

    script = PKG_ROOT / "scripts" / "verify_doc_truth.py"
    spec = importlib.util.spec_from_file_location("wf_verify_doc_truth_ssot", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    v = mod.parse_version(PKG_ROOT / "pyproject.toml")
    min_py = mod.parse_min_python(PKG_ROOT / "pyproject.toml")
    schemas = mod.extract_cdr_schemas(PKG_ROOT / "src" / "worldflux_cli" / "mcap_parser.py")
    limits = mod.extract_mcap_limits(PKG_ROOT / "src" / "worldflux_cli" / "mcap_parser.py")
    exit_codes = mod.extract_cli_exit_codes(PKG_ROOT)
    proto_limits = mod.extract_protocol_limits(PKG_ROOT)
    subcommands = mod.extract_subcommands(build_parser())

    # Negated exit phrasing (P2-5) and status phrasing (P3).
    assert mod.check_exit_code_claims("d.md", "`wflux diff` exits 0 when no regression is found.", exit_codes) == []
    assert mod.check_exit_code_claims("d.md", "`wflux diff` exits 5 when no regression is found.", exit_codes)
    assert mod.check_exit_code_claims("d.md", "A regression exits with status 1.", exit_codes)
    assert mod.check_exit_code_claims("d.md", "Exit 1 / Exit 4", exit_codes)
    assert mod.check_exit_code_claims("d.md", "| Completed comparison with regression | 5 |", exit_codes)
    assert mod.check_exit_code_claims("d.md", "| Missing input | 5 |", exit_codes)
    assert mod.check_exit_code_claims("d.md", "fails closed with exit code 5.", exit_codes)

    # Quoted path-prefixed python -m worldflux_cli.cli extraction (P2-2).
    cmds = mod.extract_code_block_commands('"$VENV/bin/python" -m worldflux_cli.cli audit x.mcap --reprot out.html', 1)
    assert len(cmds) == 1, cmds
    errs = mod.validate_command_line("wf.yml", 1, cmds[0][1], subcommands, strict_required=True)
    assert any("--reprot" in e for e in errs), errs

    # Bare Requires Python, GPL-3.0 vs ISO 25119 AgPL, historical CDR before vX.Y.Z, protocol limit, low-entropy ignore.
    assert mod.check_python_version_claims("d.md", f"Requires Python {min_py[0]}.{max(0, min_py[1] - 1)}.", min_py)
    assert mod.check_python_version_claims("d.md", f"Requires Python {min_py[0]}.{min_py[1]}.", min_py) == []
    gpl_errs = mod.check_license_accuracy("d.md", "worldflux-cli is licensed under GPL-3.0.")
    assert gpl_errs and any("unqualified GPL-3.0 claim" in e for e in gpl_errs), gpl_errs
    assert mod.check_license_accuracy("d.md", "Enforce ISO 25119 AgPL-d/AgPL-e controls.") == []
    assert (
        mod.check_cdr_and_limits(
            "d.md", f"Before v{v}, the parser supported {len(schemas) - 5} CDR schemas.", schemas, limits, current_version=v
        )
        == []
    )
    assert mod.check_protocol_limits("README.md", "128 MiB input limit per MCAP.", proto_limits)
    assert mod.check_ignore_directives("d.md", "<!-- doc-truth-ignore[license]: aaaaaaaa -->")
    assert mod.check_ignore_directives("d.md", "<!-- doc-truth-ignore[license]: legacy v2.6 quote -->") == []

    # --dump-ssot emits valid JSON with live ground-truth keys.
    dump = subprocess.run(
        [sys.executable, "-E", "-s", "-B", str(script), "--root", str(PKG_ROOT), "--dump-ssot"],
        capture_output=True, text=True, check=False,
    )
    assert dump.returncode == 0, dump.stderr
    facts = json.loads(dump.stdout)
    assert facts["version"] == v
    assert len(facts["cdr_schemas"]) == len(schemas)
    assert facts["exit_codes"]["diff_regression"] == exit_codes["diff_regression"]


def test_overbroad_free_tier_shorthand_and_concatenated_tsx_commands() -> None:
    import importlib.util
    import sys

    script = PKG_ROOT / "scripts" / "verify_doc_truth.py"
    spec = importlib.util.spec_from_file_location("wf_verify_doc_truth_free_concat", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    bad_phrases = (
        "WorldFlux (free BUSL-1.1 PR safety gate)",
        "WorldFlux adds a free, zero-upload BUSL-1.1 PR safety gate.",
        "WorldFlux (free, 0-upload CI gate)",
        "WorldFlux (free, 0-upload CLI)",
        "BUSL-1.1 wflux (free for local, advisory & public OSI-approved OSS CI)",
        "BUSL-1.1 (free for local/non-production use, advisory CI)",
    )
    for phrase in bad_phrases:
        errs = mod.check_license_accuracy("doc.md", phrase)
        assert errs, f"expected overbroad free-tier error for {phrase!r}"

    good_phrases = (
        "BUSL-1.1 wflux (free for non-production, advisory & public OSI-approved OSS CI)",
        "BUSL-1.1 wflux is free for local evaluation and research.",
        "BUSL-1.1 with free CI gating grant for public OSI-approved OSS repositories.",
        "WorldFlux (0-upload BUSL-1.1 CI gate)",
    )
    for phrase in good_phrases:
        errs = mod.check_license_accuracy("doc.md", phrase)
        assert errs == [], f"unexpected error for {phrase!r}: {errs}"

    tsx = (
        "const cli = installed ? 'wflux' : 'uvx --from worldflux-cli wflux';\n"
        "const stem = slower ? 'glare-slower' : 'glare';\n"
        "const command = [\n"
        "  cli + ' sample --preset hardened-vla --out glare.jsonl',\n"
        "  cli +\n"
        "    ' audit ' +\n"
        "    stem +\n"
        "    '.jsonl --profile hospital-sidewalk --format text --fail-on any-failure',\n"
        "].join('\\n');\n"
    )
    cmds = mod.extract_ts_tsx_commands(tsx, filename="first-check.tsx")
    assert len(cmds) == 2, cmds
    subcommands = mod.extract_subcommands(build_parser())
    for ln, cmd, is_block in cmds:
        assert is_block is True
        assert mod.validate_command_line("first-check.tsx", ln, cmd, subcommands, strict_required=True) == []
    bad_tsx = tsx.replace("hardened-vla", "nosuchpreset")
    bad_cmds = mod.extract_ts_tsx_commands(bad_tsx, filename="first-check.tsx")
    bad_errs = [
        e
        for ln, cmd, is_block in bad_cmds
        for e in mod.validate_command_line("first-check.tsx", ln, cmd, subcommands, strict_required=is_block)
    ]
    assert any("nosuchpreset" in e for e in bad_errs), bad_errs


def test_contradictory_free_claims_prose_controls_and_single_flag_checks() -> None:
    import importlib.util
    import sys

    script = PKG_ROOT / "scripts" / "verify_doc_truth.py"
    spec = importlib.util.spec_from_file_location("wf_verify_doc_truth_free_prod_prose", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    v = mod.parse_version(PKG_ROOT / "pyproject.toml")
    maj, min_, _ = (int(x) for x in v.split("."))
    stale = f"{maj}.{max(0, min_ - 2)}.0" if min_ >= 2 else f"{max(1, maj - 1)}.0.0"

    # Contradictory BUSL-1.1 free-use claims must fail.
    for bad in (
        "worldflux-cli is free for private production CI.",
        "free for commercial production CI gating",
        "may be used at no cost in private production merge gates",
        "free for all CI pipelines",
        "The browser auditor is MIT licensed.",
        "Our CLI is GPL-3.0.",
    ):
        assert mod.check_license_accuracy("doc.md", bad), f"expected failure for {bad!r}"

    # Negated / scoped / third-party prose must pass.
    for good in (
        "worldflux-cli is not free for private production CI.",
        "BUSL-1.1 wflux is free for non-production, advisory & public OSI-approved OSS CI.",
        "Our Blender add-on is GPL-3.0.",
        "Our vendored fonts are distributed under Apache-2.0.",
    ):
        assert mod.check_license_accuracy("doc.md", good) == [], f"unexpected failure for {good!r}"

    # Upgrade/contrast/Japanese historical version prose must pass, while == pins still fail.
    for good_ver in (
        f"Teams still on worldflux-cli {stale} can upgrade in place.",
        f"Users on worldflux-cli {stale} should upgrade.",
        f"In contrast to v{stale}, startup is faster.",
        f"If you use v{stale}, upgrade to get lineage.",
        f"監査時点の CLI は worldflux-cli v{stale} でした。",
    ):
        assert mod.check_stale_cli_versions("doc.md", good_ver, v) == [], f"unexpected version FP for {good_ver!r}"
    assert mod.check_stale_cli_versions("doc.md", f"Upgrade via pip install worldflux-cli=={stale}", v)

    # Single prose flag validation.
    subcommands = mod.extract_subcommands(build_parser())
    assert mod.check_prose_flag_claims("README.md", "Pass `--no-such-flag` to `wflux diff`.", subcommands)
    assert mod.check_prose_flag_claims("README.md", "Pass `--fail-on` to `wflux diff`.", subcommands) == []
