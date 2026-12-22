"""Run the generated first-use commands against fresh temporary workspaces."""

from __future__ import annotations

import json
from pathlib import Path
import re
import shlex
import shutil

import pytest
import yaml

from worldflux_cli import __version__
from worldflux_cli.cli import run_cli

# ONNX helper.make_model with one float32 Identity node, no runtime required.
IDENTITY = bytes.fromhex(
    "080e3a430a100a017812017922084964656e746974791205636865636b"
    "5a130a0178120e0a0c080112080a0208010a02080162130a0179120e0a"
    "0c080112080a0208010a02080142040a001012"
)
WORKFLOW = ".github/workflows/worldflux-safety.yml"
DEMO = "rollouts/demo_warehouse_shift.jsonl"


@pytest.fixture(autouse=True)
def clean_project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for key in ("GITHUB_OUTPUT", "GITHUB_STEP_SUMMARY", "WORLDFLUX_DEBUG"):
        monkeypatch.delenv(key, raising=False)


def _project(capsys, *args):
    assert run_cli(["quickstart", "--format", "json", *args]) == 0
    return json.loads(capsys.readouterr().out)


def _workflow(path=WORKFLOW, publish=False):
    workflow = yaml.load(Path(path).read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
    assert workflow["on"] == ["pull_request"]
    expected = {"contents": "read"}
    if publish:
        expected["security-events"] = "write"
    assert workflow["permissions"] == expected
    steps = workflow["jobs"]["worldflux-safety"]["steps"]
    for step in steps:
        if "uses" in step:
            assert re.fullmatch(r"[^@]+@[0-9a-f]{40}", step["uses"])
        if step.get("uses", "").startswith("actions/checkout@"):
            assert step["with"]["persist-credentials"] == "false"
    assert any("upload-sarif" in step.get("uses", "") for step in steps) == publish
    assert any(f"worldflux-cli=={__version__}" in step.get("run", "") for step in steps)
    return steps


def test_empty_project_gives_a_real_next_step(capsys):
    project = _project(capsys, "--dir", "empty project", "--no-ci")
    assert project["status"] == "NO_INPUT" and project["selected_file"] is None
    assert project["created_files"] == ["worldflux.toml"]
    assert run_cli(shlex.split(project["next_command"])[1:]) == 0
    assert Path("empty project", DEMO).is_file()
    assert not Path("empty project", WORKFLOW).exists()


def test_demo_target_and_coverage_survive_unrelated_files(capsys):
    root = Path("demo project")
    root.mkdir()
    (root / "first.csv").write_text("time,jerk_mps3\n0,0.2\n", encoding="utf-8")
    for _ in range(2):
        project = _project(capsys, "--dir", str(root), "--demo")
        assert project["selected_file"] == DEMO
        assert project["detected_min_evaluated"] == 12
        assert "--ignore-non-kinematic" not in project["next_command"]
        assert run_cli(shlex.split(project["next_command"])[1:]) == 0
        capsys.readouterr()
    assert project["created_files"] == []
    assert "--min-evaluated 12" in _workflow(root / WORKFLOW)[-1]["run"]


def test_preserve_existing_project_and_read_the_active_policy(capsys):
    policy = '[policy]\nname="Reviewed"\nmin_clearance_m=2.01\n'
    Path("worldflux.toml").write_text(policy, encoding="utf-8")
    Path(WORKFLOW).parent.mkdir(parents=True)
    Path(WORKFLOW).write_text("keep my workflow", encoding="utf-8")
    result = _project(capsys, "--demo", "--ignore-non-kinematic")
    assert result["profile"] == "Reviewed" and not result["inspected"][0]["passed"]
    assert "--ignore-non-kinematic" in result["next_command"]
    assert Path(WORKFLOW).read_text(encoding="utf-8") == "keep my workflow"
    assert Path("worldflux.toml").read_text(encoding="utf-8") == policy
    assert run_cli(shlex.split(result["next_command"])[1:]) == 2


def test_mcp_only_skips_discovery_and_preserves_existing_configuration(capsys):
    Path("existing.jsonl").write_bytes(b'{"action":[1]}\n')
    args = ["--write-mcp-config", ".mcp.json"]
    result = _project(capsys, *args)
    assert result["created_files"] == [".mcp.json"]
    assert result["next_command"] == "wflux mcp"
    assert result["discovered_count"] == 0
    assert not Path(WORKFLOW).exists() and not Path("worldflux.toml").exists()
    config = Path(".mcp.json")
    config.write_bytes(b'{"local":"keep"}')
    assert run_cli(["quickstart", *args]) == 2
    assert config.read_bytes() == b'{"local":"keep"}'
    assert _project(capsys, *args, "--force")["created_files"] == [".mcp.json"]
    assert "worldflux" in json.loads(config.read_bytes())["mcpServers"]


@pytest.mark.parametrize("model", [False, True])
def test_quickstart_dispatch_in_clean_runner(model, capsys, tmp_path, monkeypatch):
    source = "small model #1.onnx" if model else DEMO
    if model:
        Path(source).write_bytes(IDENTITY)
        project = _project(capsys)
        assert not Path("worldflux.toml").exists()
    else:
        project = _project(capsys, "--demo")
    assert run_cli(shlex.split(project["next_command"])[1:]) == 0
    capsys.readouterr()
    steps = _workflow()
    if not model:
        assert steps[0]["with"]["ref"] == "${{ github.event.pull_request.base.sha }}"
        assert steps[0]["with"]["path"] == "reviewed"
    assert steps[0 if model else 1]["with"]["path"] == "candidate"
    step = steps[-1]
    assert step["env"]["WF_INPUT"] == f"./candidate/{source}"
    assert source not in step["run"]
    assert ("--sarif" in step["run"]) == (not model)
    assert ("--github-summary" in step["run"]) == (not model)
    args = shlex.split(step["run"])
    assert args[0] == "wflux"
    args[args.index("$WF_INPUT")] = step["env"]["WF_INPUT"]

    runner = tmp_path / "runner"
    target = runner / "candidate" / source
    target.parent.mkdir(parents=True)
    if not model:
        (runner / "reviewed").mkdir()
        shutil.copyfile("worldflux.toml", runner / "reviewed/worldflux.toml")
    monkeypatch.chdir(runner)
    assert run_cli(args[1:]) == 2
    assert "not found" in capsys.readouterr().err.lower()
    assert not Path("worldflux-out").exists()
    shutil.copyfile(tmp_path / source, target)
    assert run_cli(args[1:]) == 0
    receipt = json.loads(Path(args[args.index("--json") + 1]).read_bytes())
    if model:
        assert receipt["numeric_coverage"] == "COMPLETE"
    else:
        assert receipt["verdict"] == "RELEASE_APPROVED"
        assert Path("worldflux-out/worldflux.sarif").is_file()


@pytest.mark.parametrize("advisory", [False, True])
def test_action_inputs_and_diff_dispatch(advisory, capsys):
    options = ["--fail-on", "none", "--publish-sarif"] if advisory else []
    args = ["init-action", "--baseline", "old shift.jsonl", "--candidate", "new.jsonl", *options]
    assert run_cli(args) == 0
    steps = _workflow(publish=advisory)
    assert steps[0]["with"]["ref"] == "${{ github.event.pull_request.base.sha }}"
    assert steps[0]["with"]["path"] == "reviewed"
    assert steps[1]["with"]["path"] == "candidate" and "ref" not in steps[1]["with"]
    action = next(s for s in steps if s.get("uses", "").startswith("worldflux/"))
    assert action["env"]["PIP_CONSTRAINT"] == "${{ runner.temp }}/worldflux-constraints.txt"
    config = action["with"]
    assert config["mode"] == "diff" and config["profile"] == "iso15066"
    assert config["fail-on"] == ("none" if advisory else "regression-or-incomparable")
    if advisory:
        assert "head.repo.full_name == github.repository" in steps[-1]["if"]
        assert "hashFiles(" in steps[-1]["if"]
    assert config["baseline"] == "./reviewed/old shift.jsonl"
    assert config["candidate"] == "./candidate/new.jsonl"
    for key in ("baseline", "candidate"):
        Path(config[key]).parent.mkdir()
    argv = [
        config["mode"], config["baseline"], config["candidate"],
        "--profile", config["profile"], "--fail-on", config["fail-on"],
    ]
    assert run_cli(["sample", "--preset", "hardened-vla", "--out", config["baseline"]]) == 0
    assert run_cli(argv) == 2
    assert "not found" in capsys.readouterr().err.lower()
    shutil.copyfile(config["baseline"], config["candidate"])
    assert run_cli(argv) == 0
    assert run_cli(["sample", "--preset", "sunset-glare", "--out", config["candidate"]]) == 0
    assert run_cli(argv) == (0 if advisory else 2)
    for key in ("baseline", "candidate"):
        item = {"scenario_id": key, "clearance_m": 2}
        Path(config[key]).write_text(json.dumps(item) + "\n", encoding="utf-8")
    assert run_cli(argv) == (0 if advisory else 3)
    Path(WORKFLOW).write_bytes(b"keep")
    assert run_cli(args) == 2 and Path(WORKFLOW).read_bytes() == b"keep"
    assert run_cli([*args, "--force"]) == 0
    assert _workflow(publish=advisory) == steps


@pytest.mark.parametrize("name", [
    "../escape.jsonl", "/absolute.csv", "C:\\outside.mcap", "wrong.onnx",
    "./x\ninjected.yml", "${{ github.repository }}.bag",
])
def test_workflow_rejects_inappropriate_targets(name):
    assert run_cli(["init-action", "--candidate", name]) == 2
    assert not Path(WORKFLOW).exists()
