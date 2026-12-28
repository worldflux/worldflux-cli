"""Execute the website's generated gate steps using the checked-out CLI, offline."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[3]
WEB = ROOT / "landing-page"
if not (WEB / "app" / "docs" / "ci-workflow-templates.ts").is_file():
    pytest.skip("Monorepo-only test: landing-page not present", allow_module_level=True)
BASH = (
    Path(os.environ["ProgramFiles"]) / "Git/bin/bash.exe"
    if sys.platform == "win32"
    else shutil.which("bash")
)


@pytest.fixture(scope="module")
def workflows():
    result = subprocess.run(
        [
            "node",
            "--experimental-strip-types",
            "--input-type=module",
            "-e",
            """
            import {buildWorldFluxCiYaml} from './app/docs/ci-workflow-templates.ts';
            import {CI_MODE_REGISTRY} from './app/docs/ci-mode-registry.ts';
            const docs = {};
            for (const platform of ['github', 'gitlab']) {
              docs[platform] = {};
              for (const {id:mode} of CI_MODE_REGISTRY) {
                docs[platform][mode] = buildWorldFluxCiYaml({
                  platform, mode, profile:'hospital-sidewalk',
                  candidatePath:'staged logs/candidate.jsonl',
                  allowNonKinematic: mode !== 'audit',
                  publishArtifacts: true,
                });
              }
            }
            console.log(JSON.stringify(docs));
            """,
        ],
        cwd=WEB,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=45,
    )
    return json.loads(result.stdout)


def _gate_steps(platform, template):
    config = yaml.safe_load(template)
    if platform == "github":
        steps = config["jobs"]["worldflux-safety"]["steps"]
        return [s["run"] for s in steps if s.get("working-directory") == "candidate"]
    return config["worldflux_p01_p12"]["script"][1:]


@pytest.mark.parametrize("platform", ["github", "gitlab"])
def test_all_workflows_parse_as_yaml_and_have_executable_steps(workflows, platform):
    for mode, template in workflows[platform].items():
        steps = _gate_steps(platform, template)
        assert steps and all(isinstance(s, str) for s in steps), mode
        assert "wflux " in "\n".join(steps), mode


@pytest.mark.parametrize("platform", ["github", "gitlab"])
@pytest.mark.parametrize(
    "sample, expected",
    [
        ("glare.jsonl", 2),
        ("glare-slower.jsonl", 0),
        (None, 2),
    ],
)
def test_generated_gate_step_distinguishes_findings_and_missing_logs(
    workflows, platform, sample, expected, tmp_path
):
    if sample:
        dest = tmp_path / "staged logs/candidate.jsonl"
        dest.parent.mkdir()
        shutil.copyfile(WEB / "public/samples" / sample, dest)
    script = "set -eu\n" + "\n".join(_gate_steps(platform, workflows[platform]["audit"]))
    env = {k: v for k, v in os.environ.items() if not k.startswith("GITHUB_")}
    env["PATH"] = os.pathsep.join((str(Path(sys.executable).parent), env["PATH"]))
    env["PYTHONPATH"] = str(ROOT / "packages/worldflux-cli/src")
    result = subprocess.run(
        [BASH, "--noprofile", "--norc", "-c", script],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        timeout=30,
    )
    assert result.returncode == expected, result.stderr
    report = tmp_path / "worldflux-out/audit.json"
    html = report.with_suffix(".html")
    if sample:
        assert json.loads(report.read_bytes())["passed"] == (expected == 0)
        assert "P09" in html.read_text(encoding="utf-8")
    else:
        assert not report.exists()
        assert not html.exists()
