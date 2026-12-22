"""Exercise documented local prechecks and file generators using synthetic inputs.

Run from this repository with worldflux-cli installed. No generated file is run.
The check covers CLI outputs only, not conformity, network isolation or a deployment.
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
import hashlib
from importlib.metadata import version
from io import StringIO
import json
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from typing import Any

from worldflux_cli.cli import run_cli

SITE = Path(__file__).resolve().parents[3] / "landing-page"
DATA = SITE / "app" / "security"
SAMPLES = SITE / "public" / "samples"
EVIDENCE = DATA / "command-evidence.json"
FIXTURES = ("glare.jsonl", "glare-slower.jsonl")
PROFILE = "hospital-sidewalk"


def _local_only(event: str, _args: tuple[Any, ...]) -> None:
    if event in {"socket.connect", "socket.getaddrinfo", "subprocess.Popen"}:
        raise RuntimeError(f"Unexpected external operation: {event}")


def _exercise(command: str, sample: str | None) -> dict[str, Any]:
    cwd = Path.cwd()
    stdout, stderr = StringIO(), StringIO()
    with TemporaryDirectory() as folder:
        try:
            os.chdir(folder)
            args = [command]
            if sample is not None:
                Path(sample).write_bytes((SAMPLES / sample).read_bytes())
                args += [sample, "--profile", PROFILE, "--format", "json"]
            with redirect_stdout(stdout), redirect_stderr(stderr):
                code = run_cli(args)
            result = json.loads(stdout.getvalue())
            if stderr.getvalue():
                raise ValueError(f"{command}: unexpected standard error")
            if sample is None:
                files = [p for p in Path(".").rglob("*") if p.is_file()]
                created = Path(result["created"])
                if (code != 0 or result["status"] != "ready" or files != [created]
                        or created.is_symlink() or not created.stat().st_size):
                    raise ValueError(f"{command}: expected one generated file")
                return {"created": created.as_posix(), "exit": code, "profile": result["profile"]}
            score = result.get("p01_p12_score", f"{result.get('passed_count')}/12")
            field = next(k for k in result if k.endswith(("verdict", "status")))
            observed = result[field], score, code, result["policy"]
            expected = (
                ("TELEMETRY_PRECHECK_FAIL", "11/12", 2, PROFILE)
                if sample == FIXTURES[0]
                else ("TELEMETRY_PRECHECK_PASS", "12/12", 0, PROFILE)
            )
            if observed != expected:
                raise ValueError(f"{command} {sample}: {observed!r} != {expected!r}")
            return {"verdict_field": field, "verdict": result[field], "score": score, "exit": code}
        finally:
            os.chdir(cwd)


def collect() -> dict[str, Any]:
    topics = json.loads((DATA / "review-topics.json").read_bytes())
    templates, reports = {}, {}
    for topic in topics:
        name = topic["command"]
        if not re.fullmatch(r"[a-z][a-z0-9-]+", name) or name in templates or name in reports:
            raise ValueError(f"Invalid or repeated command: {name}")
        if name.startswith("init-"):
            templates[name] = _exercise(name, None)
        else:
            reports[name] = [_exercise(name, sample) for sample in FIXTURES]
    return {
        "schema": "worldflux.questionnaire.exercise.v1",
        "cli": version("worldflux-cli"),
        "profile": PROFILE,
        "inputs": [
            {"name": name, "sha256": hashlib.sha256((SAMPLES / name).read_bytes()).hexdigest()}
            for name in FIXTURES
        ],
        "scope": "Synthetic telemetry checks and file creation only. No deployment or certification.",
        "reports": reports,
        "templates": templates,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="refresh the recorded CLI exercise")
    args = parser.parse_args()
    sys.addaudithook(_local_only)
    result = collect()
    if args.write:
        EVIDENCE.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    elif result != json.loads(EVIDENCE.read_bytes()):
        raise ValueError("The observed command results differ from the questionnaire evidence")
    print(f"worldflux-cli {result['cli']}: {len(result['reports'])} paired reports, "
          f"{len(result['templates'])} generated files, no generated files executed")


if __name__ == "__main__":
    main()
