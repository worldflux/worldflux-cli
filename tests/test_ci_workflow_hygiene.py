"""Meta-CI workflow hygiene gate preventing silent slowdowns, leaks, and regressions.

Validates all `.github/workflows/*.yml` files in the current repository
(standalone `worldflux-cli` or `worldflux-data` monorepo) offline in <0.2s.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
import yaml

PKG_ROOT = Path(__file__).resolve().parents[1]


def _repo_root() -> Path:
    if len(PKG_ROOT.parents) >= 2 and (PKG_ROOT.parents[1] / ".github" / "workflows").is_dir():
        return PKG_ROOT.parents[1]
    return PKG_ROOT


REPO_ROOT = _repo_root()
WF_DIR = REPO_ROOT / ".github" / "workflows"


def _wf_files() -> list[Path]:
    return sorted(WF_DIR.glob("*.yml"))


def _triggers(doc: dict) -> dict | list | str:
    # PyYAML parses bare `on:` as boolean True.
    return doc.get(True) if True in doc else doc.get("on", {})


def _is_legacy_aws_gated_workflow(path: Path, doc: dict, raw: str) -> bool:
    on = _triggers(doc)
    has_pr = isinstance(on, dict) and "pull_request" in on
    if has_pr:
        return False
    return (path.name == "ci.yml" or path.name.startswith("ci-") or "codebuild-" in raw) and (
        "DATAFACTORY_AWS_CI_ENABLED" in raw or "confirm_aws_cost" in raw
    )


def test_all_workflows_valid_yaml_permissions_concurrency_and_timeouts() -> None:
    files = _wf_files()
    assert files, f"No workflow files found under {WF_DIR}"

    errors: list[str] = []
    for path in files:
        raw = path.read_text(encoding="utf-8")
        doc = yaml.safe_load(raw)
        if not isinstance(doc, dict):
            errors.append(f"{path.name}: failed to parse as YAML mapping")
            continue
        on = _triggers(doc)
        has_pr = (isinstance(on, dict) and "pull_request" in on) or (
            isinstance(on, list) and "pull_request" in on
        )
        if has_pr:
            if "permissions" not in doc:
                errors.append(f"{path.name}: PR workflow missing top-level permissions")
            conc = doc.get("concurrency")
            if not isinstance(conc, dict) or "cancel-in-progress" not in conc:
                errors.append(
                    f"{path.name}: PR workflow missing concurrency with cancel-in-progress"
                )
        if not _is_legacy_aws_gated_workflow(path, doc, raw):
            for jname, jdef in (doc.get("jobs") or {}).items():
                if not isinstance(jdef, dict) or "uses" in jdef:
                    continue
                tmo = jdef.get("timeout-minutes")
                if not isinstance(tmo, int) or tmo <= 0 or tmo > 45:
                    errors.append(
                        f"{path.name}:{jname}: timeout-minutes must be integer 1..45, got {tmo!r}"
                    )
    assert not errors, "Workflow hygiene errors:\n  - " + "\n  - ".join(errors)


def test_no_broken_warm_node_modules_symlinks() -> None:
    bad: list[str] = []
    for path in _wf_files():
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if "ln -sfn" in line and "node_modules" in line:
                bad.append(f"{path.name}:{lineno}: {line.strip()}")
    assert not bad, (
        "Use APFS clonefile (cp -cR) instead of ln -sfn for node_modules:\n  - "
        + "\n  - ".join(bad)
    )


def test_aws_codebuild_workflows_strictly_gated() -> None:
    errors: list[str] = []
    for path in _wf_files():
        raw = path.read_text(encoding="utf-8")
        if "codebuild-" not in raw:
            continue
        doc = yaml.safe_load(raw) or {}
        on = _triggers(doc)
        if isinstance(on, dict) and "pull_request" in on:
            errors.append(f"{path.name}: codebuild workflow must NOT trigger on pull_request")
        if "DATAFACTORY_AWS_CI_ENABLED" not in raw and "confirm_aws_cost" not in raw:
            errors.append(
                f"{path.name}: codebuild workflow missing DATAFACTORY_AWS_CI_ENABLED/confirm_aws_cost gate"
            )
    assert not errors, "AWS Cost Guard violations:\n  - " + "\n  - ".join(errors)


def test_data_checks_filter_skips_unrelated_workflows_and_docs(tmp_path: Path) -> None:
    dc_path = WF_DIR / "data-checks.yml"
    if not dc_path.exists():
        pytest.skip("standalone worldflux-cli repo (no data-checks.yml)")

    raw = dc_path.read_text(encoding="utf-8")
    assert "publish-worldflux-cli-pypi|cli-and-web-ci|worldflux-safety-gate" not in raw, (
        "data-checks.yml must not hardcode a 3-workflow allowlist regex"
    )
    doc = yaml.safe_load(raw)
    filter_script = next(
        s["run"]
        for s in doc["jobs"]["changes"]["steps"]
        if s.get("id") == "filter"
    )
    # Extract the case/grep classification logic cleanly using bash on synthetic changed-file sets.
    start_marker = "run_python=false"
    end_marker = 'echo "run_python=$run_python"'
    s_idx = filter_script.index(start_marker)
    e_idx = filter_script.index(end_marker)
    logic = filter_script[s_idx:e_idx]

    cases = [
        ([".github/workflows/brand-new-sentinel.yml"], "false", "false"),
        (
            ["landing-page/app/page.tsx", "packages/worldflux-cli/README.md"],
            "false",
            "true",
        ),
        (["docs/guide.md", "README.md"], "false", "false"),
        (["src/worldflux/engine.py"], "true", "false"),
    ]
    for changed_files, exp_py, exp_bridge in cases:
        payload = "\n".join(changed_files)
        script = f'set -euo pipefail\nchanged={payload!r}\n{logic}\nprintf "%s,%s" "$run_python" "$run_cli_bridge"\n'
        # Use proper bash quoting via stdin heredoc for exact multiline safety.
        script = (
            "set -euo pipefail\n"
            "changed=$(cat <<'__WF_FILES__'\n"
            f"{payload}\n"
            "__WF_FILES__\n"
            ")\n"
            f"{logic}\n"
            'printf "%s,%s" "$run_python" "$run_cli_bridge"\n'
        )
        res = subprocess.run(["bash", "-c", script], text=True, capture_output=True, check=True)
        assert res.stdout == f"{exp_py},{exp_bridge}", (
            f"data-checks filter mismatch for {changed_files}: got {res.stdout}, expected {exp_py},{exp_bridge}"
        )


def test_warm_m2_headroom_and_truth_gate_wiring() -> None:
    pypi_path = WF_DIR / "publish-worldflux-cli-pypi.yml"
    web_path = WF_DIR / "cli-and-web-ci.yml"
    if not pypi_path.exists() or not web_path.exists():
        pytest.skip("standalone worldflux-cli repo (monorepo workflows absent)")

    pypi_txt = pypi_path.read_text(encoding="utf-8")
    pypi_doc = yaml.safe_load(pypi_txt)
    warm_step = "\n".join(
        s.get("run", "") for s in pypi_doc["jobs"]["fast-ci-warm"]["steps"]
    )
    assert "-n 6" not in warm_step, "fast-ci-warm should leave CPU headroom for Runner.Listener"
    assert "cp -cR" in warm_step and "landing-page/node_modules" in warm_step, (
        "fast-ci-warm must clone landing-page/node_modules via APFS cp -cR for TS parity tests"
    )

    web_doc = yaml.safe_load(web_path.read_text(encoding="utf-8"))
    warm_web = "\n".join(
        s.get("run", "") for s in web_doc["jobs"]["warm-cli-web-checks"]["steps"]
    )
    full_web = "\n".join(
        s.get("run", "") for s in web_doc["jobs"]["landing-page-checks"]["steps"]
    )
    for required_test in ("test:truth", "test:buyer", "test:seo", "test:cloudflare", "test:audit"):
        assert required_test in warm_web, f"warm-cli-web-checks missing {required_test}"
        assert required_test in full_web, f"landing-page-checks missing {required_test}"
