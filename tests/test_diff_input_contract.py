"""Integration coverage for an opt-in, two-recording MCAP contract."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import runpy
import struct
import xml.etree.ElementTree as ET

import pytest

from worldflux_cli.cli import run_cli

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
GEN = runpy.run_path(str(EXAMPLES / "input_contract_cases.py"))
CONTRACT = EXAMPLES / "paired-input-contract.json"


def inputs(tmp_path, base="base", cand="base"):
    paths = [tmp_path / "baseline.mcap", tmp_path / "candidate.mcap"]
    for path, case in zip(paths, [base, cand]):
        path.write_bytes(GEN["build"](case))
    return ["diff", *map(str, paths)]


def contract(tmp_path, update):
    doc = json.loads(CONTRACT.read_bytes())
    update(doc)
    target = tmp_path / "contract.json"
    target.write_text(json.dumps(doc), encoding="utf-8")
    return str(target)


@pytest.mark.parametrize("case", GEN["CASES"])
def test_paired_diff_cli(tmp_path, capsys, monkeypatch, case):
    expected, matched = GEN["CASES"][case]
    args = inputs(tmp_path, cand=case)
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "outputs"))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary"))
    files = {
        "json": "diff.json",
        "report": "diff.html",
        "sarif": "diff.sarif",
        "junit": "diff.xml",
        "export-repro": "repro.json",
    }
    args += ["--input-contract", str(CONTRACT), "--github-summary"]
    for flag, name in files.items():
        args.extend(["--" + flag, str(tmp_path / name)])
    assert run_cli(args) == expected
    data = json.loads(capsys.readouterr().out)
    assert data == json.loads((tmp_path / "diff.json").read_bytes())
    check = data["input_readiness"]
    assert check["contract_sha256"] == hashlib.sha256(CONTRACT.read_bytes()).hexdigest()
    assert check["baseline"]["status"] == "PASS"
    status = "FAIL" if expected == 3 else "PASS"
    assert check["candidate"]["status"] == status
    pair = check["candidate"]["pairs"][0]
    assert pair["matched"] == matched
    if case == "entire_period":
        assert pair["first_unmatched_ns"] == 10_000_000_000
    assert data["verdict"] == {0: "CLEAN", 2: "REGRESSION_DETECTED", 3: "INCOMPARABLE"}[expected]
    assert data["regression_detected"] == (expected == 2)
    gh = dict(
        line.split("=", 1)
        for line in (tmp_path / "outputs").read_text(encoding="utf-8").splitlines()
    )
    assert gh["candidate_input_status"] == status
    assert gh["passed"] == ("true" if not expected else "false")
    assert gh["verdict"] == data["verdict"]
    summary = (tmp_path / "summary").read_text(encoding="utf-8")
    html = (tmp_path / "diff.html").read_text(encoding="utf-8")
    for report in (summary, html):
        assert f"Candidate input: {status}" in report
    suite = ET.parse(tmp_path / "diff.xml").find(".//testsuite[@name='MCAP input contract']")
    assert suite.attrib["failures"] == ("1" if expected == 3 else "0")
    if expected == 3:
        assert data["localization"] is None and not data["regressed_axioms"]
        assert data["clearance_delta_m"] is None and not data["axiom_diffs"]
        assert "candidate_input_fail" in data["comparability"]["blockers"]
        sarif = json.loads((tmp_path / "diff.sarif").read_bytes())
        (finding,) = sarif["runs"][0]["results"]
        assert finding["properties"]["ci_exit_code"] == 3
        repro = json.loads((tmp_path / "repro.json").read_bytes())
        assert not repro["candidate_samples"] and not repro["baseline_samples"]
    if case == "both":
        obs = check["observations"]
        assert {x["code"] for x in obs} == {"P01", "P02", "P11"}
        assert obs[0]["worst_timestamp_s"] == pytest.approx(12.27)
        for report in (summary, html):
            assert "Observation only (candidate)" in report and "0.12 m" in report


@pytest.mark.parametrize(
    "base,cand", [("blackout", "base"), ("blackout", "blackout"), ("base", "blackout")]
)
def test_v1_contract_on_both_inputs(tmp_path, capsys, base, cand):
    def v1(d):
        d["schemaVersion"] = "wf-mcap-input-contract-v1"
        del d["pairs"]

    args = inputs(tmp_path, base, cand) + [
        "--input-contract",
        contract(tmp_path, v1),
        "--assume-comparable",
    ]
    assert run_cli(args) == 3
    report = json.loads(capsys.readouterr().out)
    for side, case in (("baseline", base), ("candidate", cand)):
        check = report["input_readiness"][side]
        assert check["status"] == ("PASS" if case == "base" else "FAIL")
        if case == "blackout":
            assert "GAP_ABOVE_MAXIMUM" in json.dumps(check)
            assert check["required"][1]["channels"][0]["clock"]["max_gap_ms"] == 1050
    assert run_cli(args + ["--fail-on", "none"]) == 0
    assert json.loads(capsys.readouterr().out)["verdict"] == "INCOMPARABLE"


def test_contract_absent_keeps_legacy_and_v1_does_not_infer_sync(tmp_path, capsys):
    args = inputs(tmp_path, cand="both")
    assert run_cli(args) == 0
    data = json.loads(capsys.readouterr().out)
    assert "input_readiness" not in data and data["regression_detected"]

    def v1(d):
        d.pop("pairs")
        d["schemaVersion"] = "wf-mcap-input-contract-v1"

    assert run_cli(args + ["--input-contract", contract(tmp_path, v1)]) == 2
    assert json.loads(capsys.readouterr().out)["regression_detected"]


@pytest.mark.parametrize(
    "bad",
    ["contract", "baseline", "candidate", "alias", "string", "bool", "mixed", "unknown", "empty"],
)
def test_invalid_contract_or_unreadable_input_is_error(tmp_path, monkeypatch, bad):
    monkeypatch.delenv("WORLDFLUX_ERROR_EXIT_CODE", raising=False)
    args = inputs(tmp_path)

    def damage(d):
        if bad == "contract":
            d.clear()
        if bad == "string":
            d["pairs"][0]["max_skew_ns"] = "20"
        if bad == "bool":
            d["pairs"][0]["max_skew_ns"] = True
        if bad == "mixed":
            d["required"]["/scan"]["clock"] = "publish_time"
        if bad == "unknown":
            d["pairs"][0]["target"] = "/missing"
        if bad == "empty":
            d["pairs"] = []

    rules = Path(contract(tmp_path, damage))
    original = rules.read_bytes()
    if bad in ("baseline", "candidate"):
        (tmp_path / (bad + ".mcap")).write_bytes(b"not an MCAP")
    dst = rules if bad == "alias" else tmp_path / "diff.json"
    assert (
        run_cli(args + ["--input-contract", str(rules), "--json", str(dst), "--fail-on", "none"])
        == 2
    )
    assert rules.read_bytes() == original and not (tmp_path / "diff.json").exists()


def test_indeterminate_cannot_pass(tmp_path, capsys):
    args = inputs(tmp_path)
    # Equal publish/log timestamps cannot establish a separate publication clock.
    raw = GEN["build"]("base")
    for offset in (0, 5):
        for i in range(100):
            t = 10_000_000_000 + (50 * i + offset) * 1_000_000
            raw = raw.replace(struct.pack("<QQ", t, t - 1_000_000), struct.pack("<QQ", t, t))
    Path(args[2]).write_bytes(raw)

    def use_publish(d):
        for item in d["required"].values():
            item["clock"] = "publish_time"

    assert run_cli(args + ["--input-contract", contract(tmp_path, use_publish)]) == 3
    data = json.loads(capsys.readouterr().out)
    assert data["input_readiness"]["candidate"]["status"] == "INDETERMINATE"
    assert "PAIR_CLOCK_UNAVAILABLE" in json.dumps(data)
