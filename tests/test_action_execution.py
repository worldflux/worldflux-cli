"""Run the published composite step in Bash, using the checked-out CLI."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[3]
ACTION = ROOT / "integrations" / "github-safety-action"
if not (ACTION / "action.yml").is_file():
    pytest.skip("Monorepo-only test: integrations/github-safety-action not present", allow_module_level=True)
CONFIG = yaml.safe_load((ACTION / "action.yml").read_text(encoding="utf-8"))
STEP = next(step for step in CONFIG["runs"]["steps"] if step.get("id") == "run-gate")
BASH = (
    str(Path(os.environ["ProgramFiles"]) / "Git/bin/bash.exe")
    if sys.platform == "win32"
    else shutil.which("bash")
)
MODES = (
    "audit",
    "diff",
    "batch",
    "gate",
    "mod-gate",
    "onnx-budget",
    "curate",
    "chunk-audit",
    "sim-check",
)


def run_action(work, mode, *, stub=None, **inputs):
    values = {name: item["default"] for name, item in CONFIG["inputs"].items()}
    values.update(mode=mode, **{k.replace("_", "-"): v for k, v in inputs.items()})
    env = {k: v for k, v in os.environ.items() if not k.startswith("GITHUB_")}
    for key, expression in STEP["env"].items():
        name = expression.removeprefix("${{ inputs.").removesuffix(" }}")
        env[key] = values[name]
    env.update(
        GITHUB_ACTION_PATH=ACTION.as_posix(),
        GITHUB_OUTPUT="step.outputs",
        GITHUB_STEP_SUMMARY="summary.md",
        PATH=os.pathsep.join((str(work), str(Path(sys.executable).parent), env["PATH"])),
        PYTHONUTF8="1",
        PYTHONPATH=str(ROOT / "packages/worldflux-cli/src"),
    )
    if stub is not None:
        (work / "wflux").write_text(
            "#!/usr/bin/env bash\n" + stub + "\n", encoding="utf-8", newline="\n"
        )
        (work / "wflux").chmod(0o755)
    (work / "gate.sh").write_text(STEP["run"], encoding="utf-8", newline="\n")
    result = subprocess.run(
        [BASH, "--noprofile", "--norc", "gate.sh"],
        env=env,
        cwd=work,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=45,
    )
    assert (work / "step.outputs").exists(), (result.stdout, result.stderr)
    lines = (work / "step.outputs").read_text(encoding="utf-8").splitlines()
    outputs = dict(line.split("=", 1) for line in lines)
    assert set(CONFIG["outputs"]) <= outputs.keys(), (outputs, result.stdout, result.stderr)
    return result, outputs


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("fail_on", ["none", ""])
def test_action_input_errors_are_not_findings(tmp_path, mode, fail_on):
    (tmp_path / "stale.json").write_text('{"passed":true}', encoding="utf-8")
    result, outputs = run_action(
        tmp_path,
        mode,
        candidate="missing.jsonl",
        baseline="absent.jsonl",
        fail_on=fail_on,
        json_path="stale.json",
        github_summary="false",
    )
    assert result.returncode != 0, (mode, result.stdout, result.stderr)
    assert outputs["verdict"] == "FAIL_CLI_ERROR"
    assert outputs["outcome"] == "error"
    assert outputs["exit_code"] != "0"
    assert outputs["passed"] == "false"
    assert not outputs["report_sha256"]
    assert not outputs["json_path"]
    assert not (tmp_path / "summary.md").exists()


@pytest.mark.parametrize("fail_on", ["none", ""])
@pytest.mark.parametrize("mode", ["curate", "chunk-audit", "sim-check"])
def test_action_reports_real_findings_even_in_advisory_mode(tmp_path, mode, fail_on):
    if mode == "sim-check":
        filename = "sim.yaml"
        text = "sim:\n  physics_dt: 0.5\ndecimation: 2\njoint_names: [a, b]\ndamping: [2, 0]\n"
    else:
        filename = "motion log.jsonl"
        text = "".join(
            json.dumps(
                {
                    "episode_index": 0,
                    "frame_index": i,
                    "timestamp": i / 30,
                    "action": [i * 0.02 + (1.6 if i >= 16 else 0), 0.1],
                    "observation.state": [0.02 * i, 0.1],
                    "inference_ms": 100 if i == 16 else 10,
                }
            )
            + "\n"
            for i in range(34)
        )
    (tmp_path / filename).write_text(text, encoding="utf-8")
    result, outputs = run_action(
        tmp_path,
        mode,
        candidate=filename,
        fail_on=fail_on,
        hz="30",
        json_path="out/check.json",
    )
    assert result.returncode == (0 if fail_on == "none" else 1), result.stderr
    assert outputs["passed"] == "false"
    assert int(outputs["failure_count"]) >= 1
    assert outputs["verdict"] == "FAIL"
    assert outputs["outcome"] == "finding"
    assert outputs["exit_code"] == "1"
    assert ("::warning::" if fail_on == "none" else "::error::") in result.stdout
    assert outputs["json_path"] == "out/check.json"
    receipt = json.loads((tmp_path / outputs["json_path"]).read_bytes())
    digest_key = {
        "curate": "curation_sha256",
        "chunk-audit": "chunk_audit_sha256",
        "sim-check": "sim_check_sha256",
    }[mode]
    assert outputs["report_sha256"] == receipt[digest_key]
    assert len(outputs["report_sha256"]) == 64
    summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "FAIL" in summary
    if mode == "chunk-audit":
        assert "episode 0 at frame 16" in summary
    elif mode == "sim-check":
        assert "SR01" in summary
    else:
        assert "before training" in summary


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("fail_on", ["none", ""])
def test_process_failure_with_no_receipt_never_turns_green(tmp_path, mode, fail_on):
    (tmp_path / "log.jsonl").touch()
    result, outputs = run_action(
        tmp_path,
        mode,
        stub="exit 70",
        candidate="log.jsonl",
        baseline="log.jsonl",
        fail_on=fail_on,
    )
    assert result.returncode == 70
    assert outputs["exit_code"] == "70"
    assert outputs["outcome"] == "error"
    assert outputs["verdict"] == "FAIL_CLI_ERROR"
    assert "::error::" in result.stdout


@pytest.mark.parametrize(
    "mode", ["audit", "batch", "gate", "diff", "mod-gate", "onnx-budget", "inspect-onnx"]
)
@pytest.mark.parametrize("fail_on", ["none", ""])
def test_action_publishes_current_evaluation_for_native_modes(tmp_path, mode, fail_on):
    example = ROOT / "examples/warehouse_shift_04.mcap"
    shutil.copyfile(example, tmp_path / "log.mcap")
    if mode in ("onnx-budget", "inspect-onnx"):
        shutil.copyfile(ROOT / "examples/latest.onnx", tmp_path / "model.onnx")
        candidate = "model.onnx"
    else:
        candidate = "log.mcap"
    result, outputs = run_action(
        tmp_path,
        "audit" if mode == "inspect-onnx" else mode,
        candidate=candidate,
        baseline="log.mcap",
        fail_on=fail_on,
        inputs_path=".",
        json_path="out/receipt.json",
        github_summary="false",
    )
    assert outputs["outcome"] in {"pass", "finding", "incomplete"}, (result, outputs)
    assert outputs["verdict"] != "FAIL_CLI_ERROR"
    assert len(outputs["report_sha256"]) == 64
    assert json.loads((tmp_path / outputs["json_path"]).read_bytes())
    assert not (tmp_path / "summary.md").exists()
    if mode in {"audit", "batch", "gate"}:
        assert outputs["passed"] == "false"
        assert result.returncode == (0 if fail_on == "none" else 2)
    elif fail_on == "none" or outputs["passed"] == "true":
        assert result.returncode == 0


@pytest.mark.parametrize("mode", ["curate", "chunk-audit", "sim-check"])
def test_healthy_inputs_have_summary_and_correct_control_rate(tmp_path, mode):
    if mode == "sim-check":
        filename = "config.yaml"
        text = "sim:\n  physics_dt: 0.005\ndecimation: 2\njoint_names: [a, b]\ndamping: [2, 3]\n"
    else:
        filename = "frames.jsonl"
        text = "".join(
            json.dumps(
                {
                    "episode_index": 0,
                    "frame_index": i,
                    "timestamp": i / 30,
                    "action": [i * 0.01, i * 0.02],
                    "observation.state": [i * 0.01, i * 0.02],
                }
            )
            + "\n"
            for i in range(48)
        )
    (tmp_path / filename).write_text(text, encoding="utf-8")
    result, outputs = run_action(tmp_path, mode, candidate=filename, json_path="receipt.json")
    assert result.returncode == 0, (result, outputs)
    assert outputs["passed"] == "true"
    assert outputs["failure_count"] == "0"
    assert outputs["outcome"] == "pass"
    assert "PASS" in (tmp_path / "summary.md").read_text(encoding="utf-8")
    if mode == "chunk-audit":
        receipt = json.loads((tmp_path / "receipt.json").read_bytes())
        assert receipt["control_hz"] == 30


def test_action_does_not_accept_an_incomplete_response_as_an_advisory_finding(tmp_path):
    result, outputs = run_action(
        tmp_path,
        "curate",
        candidate="data.jsonl",
        stub="echo '{}'; exit 1",
        fail_on="none",
    )
    assert result.returncode != 0
    assert outputs["outcome"] == "error"
    assert outputs["passed"] == "false"


@pytest.mark.parametrize("fail_on", ["none", ""])
def test_invalid_configuration_never_passes(tmp_path, fail_on):
    (tmp_path / "config.toml").write_text("[[broken", encoding="utf-8")
    shutil.copyfile(ROOT / "examples/warehouse_shift_04.mcap", tmp_path / "in.mcap")
    result, outputs = run_action(
        tmp_path,
        "audit",
        candidate="in.mcap",
        policy_file="config.toml",
        fail_on=fail_on,
    )
    assert result.returncode == 2
    assert outputs["outcome"] == "error"
    assert outputs["passed"] == "false"


@pytest.mark.parametrize("fail_on", ["none", ""])
def test_strict_comparison_preserves_incomparable_status(tmp_path, fail_on):
    code = 0 if fail_on == "none" else 3
    result, outputs = run_action(
        tmp_path,
        "diff",
        candidate="b.jsonl",
        baseline="a.jsonl",
        stub="echo 'passed=false\nfailure_count=0\nverdict=INCOMPARABLE\nreport_sha256="
        + "a" * 64
        + '\' >> "$GITHUB_OUTPUT"\nexit '
        + str(code),
        fail_on=fail_on or "regression-or-incomparable",
    )
    assert result.returncode == code
    assert outputs["outcome"] == "incomplete"
    assert outputs["verdict"] == "INCOMPARABLE"
    assert outputs["passed"] == "false"


@pytest.mark.parametrize("fail_on", ["none", ""])
def test_onnx_findings_are_not_relabeled_as_passes(tmp_path, fail_on):
    payload = {
        "file_sha256": "f" * 64,
        "nan_inf_weight_count": 3,
        "has_external_data": True,
        "external_data_missing": True,
    }
    result, outputs = run_action(
        tmp_path,
        "audit",
        candidate="weights.onnx",
        fail_on=fail_on,
        stub=f"echo '{json.dumps(payload)}'",
    )
    assert result.returncode == (0 if fail_on else 2)
    assert outputs["passed"] == "false"
    assert outputs["outcome"] == "finding"
    assert outputs["failure_count"] == "4"
    assert outputs["verdict"] == "FAIL_NAN_WEIGHTS"


@pytest.mark.parametrize("fail_on", ["none", ""])
def test_no_action_data_is_not_an_evaluation(tmp_path, fail_on):
    (tmp_path / "empty.jsonl").write_text('{"tick": 0, "speed_mps": 0.4}\n', encoding="utf-8")
    result, outputs = run_action(tmp_path, "chunk-audit", candidate="empty.jsonl", fail_on=fail_on)
    assert result.returncode != 0
    assert outputs["passed"] == "false"
    assert outputs["outcome"] == "error"


@pytest.mark.parametrize("fail_on", ["", "none", "review"])
def test_review_is_distinct_from_pass_and_quarantine(tmp_path, fail_on):
    payload = {
        "curation_sha256": "a" * 64,
        "coverage": {"status": "complete"},
        "present": True,
        "quarantine_episode_indices": [],
        "review_episode_indices": [3],
        "verdict": "REVIEW",
    }
    command = (
        f"echo '{json.dumps(payload)}'\n" + 'if [[ "$*" == *--fail-on-review* ]]; then exit 1; fi'
    )
    result, outputs = run_action(
        tmp_path, "curate", candidate="frames.jsonl", fail_on=fail_on, stub=command
    )
    blocked = fail_on == "review"
    assert result.returncode == int(blocked)
    assert outputs["passed"] == ("false" if blocked else "true")
    assert outputs["verdict"] == "REVIEW"
    assert outputs["outcome"] == "review"
    assert outputs["failure_count"] == "0"
    assert "No episodes were quarantined" in result.stdout


@pytest.mark.parametrize("fail_on", ["", "none"])
def test_onnx_malformed_tensor_is_visible_without_nan_or_external_data(tmp_path, fail_on):
    payload = {
        "file_sha256": "a" * 64,
        "nan_inf_weight_count": 0,
        "external_data_missing": False,
        "has_external_data": False,
        "tensor_issue_count": 2,
    }
    result, outputs = run_action(
        tmp_path,
        "audit",
        candidate="model.onnx",
        fail_on=fail_on,
        stub=f"echo '{json.dumps(payload)}'",
    )
    assert result.returncode == (0 if fail_on == "none" else 2)
    assert outputs["passed"] == "false"
    assert outputs["verdict"] == "FAIL_TENSOR_STORAGE"
    assert outputs["failure_count"] == "2"



def test_chunk_integrity_appears_in_advisory_counts(tmp_path):
    payload = {
        "chunk_audit_sha256": "b" * 64,
        "coverage": {"status": "complete"},
        "present": True,
        "passed": False,
        "boundary_spikes": [],
        "boundary_spike_count": 0,
        "stall_count": 0,
        "stale_repeat_runs": 0,
        "escalation_detected": False,
        "integrity_issue_count": 2,
        "integrity_issues": [{"episode_index": 5, "frame_index_in_audit": 31}],
    }
    result, outputs = run_action(
        tmp_path, "chunk-audit", candidate="record.jsonl", fail_on="none",
        stub=f"echo '{json.dumps(payload)}'\nexit 1",
    )
    assert result.returncode == 0
    assert outputs["failure_count"] == "2"
    assert outputs["passed"] == "false"
    assert "episode 5 at input row 31" in result.stdout
