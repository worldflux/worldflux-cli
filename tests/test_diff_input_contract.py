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
        message = finding["message"]["text"]
        assert check["contract_sha256"] in message and pair["code"] in message
        assert "Baseline input: PASS" not in message
        repro = json.loads((tmp_path / "repro.json").read_bytes())
        assert not repro["candidate_samples"] and not repro["baseline_samples"]
    if case == "both":
        diagnostic = suite.find("testcase[@name='candidate']/failure").text
        assert "0.12 m" in diagnostic and check["contract_sha256"] in diagnostic
        assert "100 reference, 100 target" in diagnostic and "PASS" not in diagnostic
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
    pair = data["input_readiness"]["candidate"]["pairs"][0]
    assert pair["code"] == "PAIR_CLOCK_UNAVAILABLE"
    assert pair["matched"] is None and pair["status"] == "INDETERMINATE"


@pytest.mark.parametrize("mode", ["none", "regression", "regression-or-incomparable"])
@pytest.mark.parametrize("case", ["both", "edge_11", "regression"])
def test_explicit_policy_preserves_findings(tmp_path, capsys, case, mode):
    args = inputs(tmp_path, cand=case)
    blocked = case != "regression"
    expected = (
        (3 if mode == "regression-or-incomparable" else 0)
        if blocked
        else (0 if mode == "none" else 2)
    )
    assert run_cli(args + ["--input-contract", str(CONTRACT), "--fail-on", mode]) == expected
    got = json.loads(capsys.readouterr().out)
    assert got["verdict"] == ("INCOMPARABLE" if blocked else "REGRESSION_DETECTED")


def test_pair_integrity_and_boundaries():
    from array import array
    from worldflux_cli.input_contract import _check_clock, _pair_check
    from worldflux_cli.mcap_parser import McapChannelTiming

    epoch = 1_700_000_000_000_000_000

    def channel(count, delay):
        times = array("Q", [epoch + 50_000_000 * i + delay for i in range(count)])
        return McapChannelTiming("/raw", count, times, array("Q", (t - 1 for t in times)))

    pair = {"reference": "a", "target": "b", "max_skew_ns": 10_000_000}
    a = channel(100, 0)
    b = channel(101, 10_000_000)
    rows = {"a": [(1, a)], "b": [(2, b)]}
    unavailable = _pair_check(pair, rows, "publish_time", {2})
    assert unavailable["code"] == "PAIR_CLOCK_UNAVAILABLE"
    assert unavailable["matched"] is None and unavailable["status"] == "INDETERMINATE"
    check = _pair_check(pair, rows, "publish_time", set())
    assert check["status"] == "FAIL" and check["matched"] == 100
    assert check["first_unmatched_ns"] == b.publish_time_ns[-1]
    assert check["first_unmatched_side"] == "target"
    assert check["reference_count"] == 100 and check["target_count"] == 101
    rows["b"] = [(2, channel(100, 10_000_001))]
    assert _pair_check(pair, rows, "publish_time", set())["matched"] == 0
    rows["b"].append((3, b))
    assert _pair_check(pair, rows, "log_time", set())["code"] == "PAIR_CHANNEL_NOT_UNIQUE"
    assert _pair_check(pair, {}, "log_time", set())["code"] == "PAIR_CHANNEL_MISSING"
    a.log_time_ns.pop()
    assert _check_clock(a, {"clock": "publish_time"})[1][0]["code"] == "CLOCK_COVERAGE_INCOMPLETE"
    b.total_messages -= 1
    assert _check_clock(b, {"clock": "log_time"})[1][0]["code"] == "CLOCK_COVERAGE_INCOMPLETE"


def test_v2_read_error_and_duplicate_pair(tmp_path, capsys):
    cmd = ["check-input", str(tmp_path / "missing.mcap"), "--contract"]
    assert run_cli(cmd + [str(CONTRACT), "--json"]) == 2
    data = json.loads(capsys.readouterr().out)
    assert data["schemaVersion"] == "wf-mcap-input-readiness-v2" and data["pairs"] == []
    assert data["errors"][0]["code"] == "MCAP_UNREADABLE"

    def reversed_pair(d):
        d["pairs"].append({"reference": "/scan", "target": "/cmd_vel", "max_skew_ns": 1})

    assert run_cli(cmd + [contract(tmp_path, reversed_pair), "--json"]) == 2
    assert "Duplicate time pair" in capsys.readouterr().out


def test_publish_clock_and_optional_topics(tmp_path, capsys):
    args = inputs(tmp_path)

    def publish(d):
        for v in d["required"].values():
            v["clock"] = "publish_time"
        d["optional"]["/extra"] = dict(d["required"]["/scan"])

    assert run_cli(args + ["--input-contract", contract(tmp_path, publish)]) == 0
    data = json.loads(capsys.readouterr().out)["input_readiness"]["candidate"]
    assert data["pairs"][0]["matched"] == 100 and data["optional"][0]["status"] == "ABSENT_OPTIONAL"

    def optional(d):
        del d["pairs"]
        d["schemaVersion"] = "wf-mcap-input-contract-v1"
        d["optional"]["/scan"] = d["required"].pop("/scan")

    assert (
        run_cli(
            inputs(tmp_path, cand="blackout") + ["--input-contract", contract(tmp_path, optional)]
        )
        == 3
    )
    assert (
        json.loads(capsys.readouterr().out)["input_readiness"]["candidate"]["optional"][0]["status"]
        == "FAIL"
    )


@pytest.mark.parametrize("mode", ["none", "regression"])
def test_junit_advisory_keeps_reasons_without_blocking(tmp_path, capsys, mode):
    args = inputs(tmp_path, cand="edge_11")
    path = tmp_path / "advisory.xml"
    assert run_cli(args + ["--input-contract", str(CONTRACT), "--fail-on", mode, "--junit", str(path)]) == 0
    root = ET.parse(path).getroot()
    assert int(root.attrib["skipped"]) == len(root.findall(".//skipped"))
    suite = root.find(".//testsuite[@name='MCAP input contract']")
    assert suite.attrib["failures"] == "0" and suite.attrib["skipped"] == "1"
    assert "PAIR_UNMATCHED" in suite.find("testcase[@name='candidate']/skipped").text
    assert "INCOMPARABLE" in capsys.readouterr().out


@pytest.mark.parametrize("side", ["baseline", "candidate", "contract"])
def test_error_context(tmp_path, capsys, side):
    args = inputs(tmp_path)
    rules = tmp_path / "rules.json"
    if side == "contract":
        rules.write_text("[" * 4000 + "]" * 4000, encoding="utf-8")
    else:
        rules.write_bytes(CONTRACT.read_bytes())
        (tmp_path / (side + ".mcap")).unlink()
    assert run_cli(args + ["--input-contract", str(rules)]) == 2
    assert side in capsys.readouterr().err.lower()


@pytest.mark.parametrize("kind", ["directory", "oversize"])
def test_contract_read_bounds(tmp_path, capsys, kind):
    from worldflux_cli.input_contract import MAX_CONTRACT_BYTES

    rules = tmp_path / "bad.json"
    if kind == "directory":
        rules.mkdir()
    else:
        rules.write_bytes(b" " * (MAX_CONTRACT_BYTES + 1))
    assert run_cli(inputs(tmp_path) + ["--input-contract", str(rules)]) == 2
    assert "Input contract bad.json" in capsys.readouterr().err


def test_rate_failure_preserves_matches_and_junit_totals(tmp_path, capsys):
    args = inputs(tmp_path)

    def higher_rate(d):
        d["required"]["/scan"]["min_rate_hz"] = 21

    assert run_cli(args + ["--input-contract", contract(tmp_path, higher_rate)]) == 3
    data = json.loads(capsys.readouterr().out)["input_readiness"]["candidate"]
    assert data["status"] == "FAIL" and "RATE_BELOW_MINIMUM" in json.dumps(data)
    assert data["pairs"][0]["status"] == "PASS" and data["pairs"][0]["matched"] == 100
    path = tmp_path / "legacy.xml"
    assert run_cli(args + ["--junit", str(path)]) == 0
    root = ET.parse(path).getroot()
    assert int(root.attrib["skipped"]) == len(root.findall(".//skipped")) > 0
