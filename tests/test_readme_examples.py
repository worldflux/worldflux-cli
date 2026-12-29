"""Exercise copyable package README commands without network access or external data."""

from __future__ import annotations

import json
from pathlib import Path
import re
import shlex
import subprocess
import sys

import pytest

from worldflux_cli import __version__
from worldflux_cli.cli import build_parser, run_cli


README = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
DEMO, OWN_FILES = README.split("## Work with your own files", 1)
DEMO, rest = DEMO.split("## Verify a conversion", 1)
CONVERSION, history = rest.split("## Verify data lineage", 1)
LINEAGE, remaining = history.split("## Read the results", 1)
DEMO += remaining
CREATE_EXAMPLE = r"""
import json
from pathlib import Path
rows = [json.loads(line) for line in Path('baseline.jsonl').read_text().splitlines()]
assert rows[1]['tick'] == 1
rows[1]['navigation']['ego_speed_mps'] = 1.08
Path('trial').mkdir()
with open('trial/candidate.jsonl', 'x', newline='\n') as out:
    for row in rows:
        print(json.dumps(row), file=out)
"""
ARCHIVE_EXAMPLE = "from shutil import copytree; copytree('trial', 'blocked')"


def _commands(markdown):
    for block in re.findall(r"```sh\n(.*?)\n```", markdown, flags=re.S):
        lines = [block] if block.startswith('python -c "') else block.splitlines()
        for line in lines:
            if line == "python -m pip install worldflux-cli":
                continue  # Use the package under test, never a network install.
            program, *args = shlex.split(line)
            if program == "python":
                assert args in (["-c", CREATE_EXAMPLE], ["-c", ARCHIVE_EXAMPLE])
            else:
                assert program == "wflux"
            yield args


def test_readme_first_run(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    for key in ("GITHUB_OUTPUT", "GITHUB_STEP_SUMMARY", "WORLDFLUX_DEBUG"):
        monkeypatch.delenv(key, raising=False)
    contract, = re.findall(r"```json\n(.*?)\n```", DEMO, flags=re.S)
    correction_commands = []
    original = None
    blocked = None
    fixed = False
    for args in _commands(DEMO):
        if args == ["--version"]:
            with pytest.raises(SystemExit) as status:
                run_cli(args)
            assert status.value.code == 0
            assert capsys.readouterr().out.strip() == f"wflux {__version__}"
            continue
        if args[0] == "-c":
            # Run only reviewed commands, never arbitrary code from Markdown.
            script = CREATE_EXAMPLE if args[1] == CREATE_EXAMPLE else ARCHIVE_EXAMPLE
            subprocess.run([sys.executable, "-I", "-c", script], check=True)
            if script == ARCHIVE_EXAMPLE:
                blocked = {p.name: p.read_bytes() for p in Path("blocked").iterdir()}
                assert set(blocked) == {"candidate.jsonl", "finding.json", "change.json", "change.html"}
                assert blocked == {p.name: p.read_bytes() for p in Path("trial").iterdir()}
                candidate = Path("trial/candidate.jsonl")
                rows = candidate.read_bytes().splitlines(keepends=True)
                assert json.loads(rows[1])["navigation"]["ego_speed_mps"] == 1.08
                rows[1] = rows[1].replace(b"1.08", b"0.98")
                candidate.write_bytes(b"".join(rows))
                fixed = True
            continue
        if args[0] == "check-input":
            Path("demo-input-contract.json").write_text(contract, encoding="utf-8")
        code = run_cli(args)
        output = capsys.readouterr()
        if args[0] == "diff" and args[2] == "mixed.jsonl":
            assert code == 2
            assert "CONDITIONAL" in output.out and output.out.count("REGRESSED") == 5
            continue
        if args[0] in ("inspect", "diff") and "trial/candidate.jsonl" in args:
            correction_commands.append(args)
            assert code == (0 if fixed else 2)
            expected_failures = [] if fixed else ["P09"]
            if args[0] == "inspect":
                finding = json.loads(Path("trial/finding.json").read_bytes())
                assert finding["failed_axioms"] == expected_failures
                assert finding["evaluated_count"] == 12
                assert finding["passed_count"] == (12 if fixed else 11)
                if not fixed:
                    assert "worst tick 1: 1.08 m/s (glare=true) vs <= 1.00 m/s" in output.out
            else:
                change = json.loads(Path("trial/change.json").read_bytes())
                assert change["verdict"] == ("CLEAN" if fixed else "REGRESSION_DETECTED")
                assert change["regressed_axioms"] == expected_failures
                assert change["comparability"]["status"] == "COMPARABLE"
                assert len(change["comparability"]["common_gates"]) == 12
                assert change["coverage_lost_axioms"] == []
            continue
        assert code == 0, (args, output)
        if args[0] == "inspect":
            assert "PASS 12/12" in output.out and "1.8800 m" in output.out
            original = Path("baseline.jsonl").read_bytes()
        elif args[0] == "gate":
            assert "RELEASE_APPROVED" in output.out
        elif args[0] == "sanitize":
            receipt = json.loads(output.out)
            assert receipt["output_written"] and receipt["coverage_status"] == "COMPLETE"
            if "--strict-allowlist" in args:
                assert receipt["input_file"] is None and receipt["output_file"] is None
                assert receipt["mode"] == "telemetry_only"
        elif args[0] == "check-input":
            result = json.loads(output.out)
            assert result["status"] == "PASS"
            channel = result["required"][0]["channels"][0]
            assert channel["decoded_message_count"] == 5 and channel["clock"]["mean_rate_hz"] == 10
    assert len(correction_commands) == 4 and correction_commands[:2] == correction_commands[2:]
    assert original == Path("baseline.jsonl").read_bytes()
    assert blocked == {p.name: p.read_bytes() for p in Path("blocked").iterdir()}
    assert blocked["change.html"] != Path("trial/change.html").read_bytes()
    assert original.replace(b"0.68", b"1.08", 1) == blocked["candidate.jsonl"]
    assert original.replace(b"0.68", b"0.98", 1) == Path("trial/candidate.jsonl").read_bytes()
    for name in (
        "baseline.jsonl", "audit.html", "trial/change.html", "mixed.html", "worldflux-pr.yml",
        "telemetry.jsonl", "filtered.jsonl", "demo/worldflux.toml", "warehouse.mcap",
    ):
        assert Path(name).stat().st_size > 0
    assert not Path(".github").exists() and not Path("demo/.github").exists()


def test_missing_input_and_completed_failure_use_different_evidence(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    for key in ("GITHUB_OUTPUT", "GITHUB_STEP_SUMMARY", "WORLDFLUX_DEBUG"):
        monkeypatch.delenv(key, raising=False)
    check = ["inspect", "trial/candidate.jsonl", "--fail-on", "any-failure"]
    assert run_cli(check) == 2
    missing = capsys.readouterr()
    assert not missing.out and "Input file not found" in missing.err
    assert run_cli(["sample", "--preset", "hardened-vla", "--out", "baseline.jsonl"]) == 0
    subprocess.run([sys.executable, "-I", "-c", CREATE_EXAMPLE], check=True)
    capsys.readouterr()
    assert run_cli(check) == 2
    failure = capsys.readouterr()
    assert not failure.err and json.loads(failure.out)["failed_axioms"] == ["P09"]


def test_bring_your_own_input_examples_use_supported_arguments():
    parser = build_parser()
    commands = set()
    for args in _commands(OWN_FILES):
        assert callable(parser.parse_args(args).func)
        commands.add(args[0])
    assert {"inspect-onnx", "curate", "runtime-audit", "chunk-audit", "sim-check"} <= commands

def test_readme_conversion(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for key in ("GITHUB_OUTPUT", "GITHUB_STEP_SUMMARY"):
        monkeypatch.delenv(key, raising=False)
    commands, = re.findall(r"```bash\n(.*?)\n```", CONVERSION, flags=re.S)
    rules, = re.findall(r"```json\n(.*?)\n```", CONVERSION, flags=re.S)
    setup, *checks = commands.splitlines()
    assert setup == "python examples/conversion_cases.py trial-conversion"
    generator = Path(__file__).resolve().parents[1] / "examples/conversion_cases.py"
    subprocess.run([sys.executable, "-I", str(generator), "trial-conversion"], check=True)
    assert json.loads(rules) == json.loads(Path("trial-conversion/rules.json").read_bytes())
    for command, code in zip(checks, [0, 0, 1], strict=True):
        exe, *args = shlex.split(command)
        assert exe == "wflux" and args[0] == "verify-conversion"
        assert run_cli(args) == code
    assert json.loads(Path("conversion.json").read_bytes())["counts"] == {"ACTION_DRIFT": 1}
    assert Path("conversion.html").is_file()


def test_readme_lineage(tmp_path, monkeypatch):
    import runpy

    monkeypatch.chdir(tmp_path)
    for key in ("GITHUB_OUTPUT", "GITHUB_STEP_SUMMARY"):
        monkeypatch.delenv(key, raising=False)
    create, verify = re.findall(r"```bash\n(.*?)\n```", LINEAGE, flags=re.S)
    setup, record = create.splitlines()
    assert setup == "python examples/lineage_cases.py trial-lineage"
    example = Path(__file__).resolve().parents[1] / "examples/lineage_cases.py"
    runpy.run_path(str(example))["build"](Path("trial-lineage"))
    exe, *args = shlex.split(record)
    assert exe == "wflux" and args[0] == "lineage"
    assert run_cli(args) == 0
    candidate = json.loads(Path("candidate.json").read_bytes())
    assert candidate["verdict"] == "RECORDED"
    exe, *args = shlex.split(verify)
    assert exe == "wflux" and args[0] == "lineage"
    args[args.index("$APPROVED_LINEAGE")] = candidate["lineage_sha256"]
    assert run_cli(args) == 0
    assert json.loads(Path("verified.json").read_bytes())["verdict"] == "VERIFIED"
    assert Path("history.html").is_file() and Path("verified.html").is_file()
