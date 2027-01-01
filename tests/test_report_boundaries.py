"""Regression tests for user-controlled report destinations, labels and measurements."""

from dataclasses import replace
import json
import os
from pathlib import Path
import stat
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import pytest

from worldflux_cli import POLICY_PROFILES, audit_bytes, evaluate_substantial_modification
from worldflux_cli import cli_errors, command_response, input_contract, mod_gate, mutation_bench
from worldflux_cli import reporter, runtime_alignment, runtime_audit, screening, sim_check
from worldflux_cli.cli import run_cli
from worldflux_cli.report_io import _atomic_write_text
from worldflux_cli.samples import PRESETS
from worldflux_cli.standalone import publish_reports

POLICY = POLICY_PROFILES["iso15066"]
RAW = PRESETS["hardened-vla"][1].encode()


@pytest.mark.parametrize("fmt", ["markdown", "json"])
def test_compliance_reports_protect_inputs_and_publish_atomically(tmp_path, monkeypatch, fmt):
    src = tmp_path / "run.jsonl"
    src.write_bytes(RAW)
    alias = tmp_path / "alias"
    alias.hardlink_to(src)
    out = tmp_path / "pack"
    args = ["iso10218-check", str(src), "--format", fmt, "--out"]
    for path in (src, alias):
        assert run_cli([*args, str(path)]) == 2
        assert src.read_bytes() == RAW
    out.write_text("prior")
    assert run_cli([*args, str(out)]) == 0
    content = out.read_text()
    assert "ISO 10218" in content
    out.write_text("prior")

    def fail(*_):
        raise OSError("publish failed")

    monkeypatch.setattr(os, "replace", fail)
    assert run_cli([*args, str(out)]) == 2
    assert out.read_text() == "prior"
    assert not list(tmp_path.glob(".*.tmp"))


@pytest.mark.skipif(os.name != "posix", reason="POSIX permission bits")
@pytest.mark.parametrize("command", ["export-csv", "iso10218-check"])
def test_report_permissions_follow_umask_and_preserve_existing_mode(tmp_path, command):
    src, out = tmp_path / "run.jsonl", tmp_path / "report"
    src.write_bytes(RAW)
    args = [command, str(src), "--out", str(out)]
    previous = os.umask(0o022)
    try:
        assert run_cli(args) == 0
        assert stat.S_IMODE(out.stat().st_mode) == 0o644
        out.chmod(0o664)
        os.umask(0o077)
        assert run_cli(args) == 0
        assert stat.S_IMODE(out.stat().st_mode) == 0o664
    finally:
        os.umask(previous)


@pytest.mark.skipif(os.name != "posix", reason="POSIX permission bits")
def test_staged_report_pair_keeps_individual_permissions(tmp_path):
    html, receipt = tmp_path / "report.html", tmp_path / "out.json"
    html.touch()
    html.chmod(0o664)
    previous = os.umask(0o077)
    try:
        publish_reports(html, receipt, "markup", "{}", _atomic_write_text)
    finally:
        os.umask(previous)
    assert stat.S_IMODE(html.stat().st_mode) == 0o664
    assert stat.S_IMODE(receipt.stat().st_mode) == 0o600


@pytest.mark.parametrize("command", ["export-csv", "iso10218-check"])
def test_report_refuses_symlink_without_replacing_it_or_its_target(tmp_path, command):
    src, out, other = tmp_path / "run.jsonl", tmp_path / "link", tmp_path / "prior"
    src.write_bytes(RAW)
    other.write_text("previous")
    for target in (src, other, tmp_path / "missing"):
        out.symlink_to(target)
        assert run_cli([command, str(src), "--out", str(out)]) == 2
        assert out.is_symlink() and out.readlink() == target
        assert src.read_bytes() == RAW and other.read_text() == "previous"
        assert not (tmp_path / "missing").exists()
        out.unlink()


@pytest.mark.skipif(os.name != "posix", reason="POSIX stream destinations")
@pytest.mark.parametrize("command,marker", [("export-csv", "file_name,file_format"), ("iso10218-check", "ISO 10218")])
def test_reports_support_standard_streams_and_null(tmp_path, capfd, command, marker):
    src = tmp_path / "run.jsonl"
    src.write_bytes(RAW)
    args = [command, str(src), "--out"]
    assert run_cli([*args, "/dev/stdout"]) == 0
    assert marker in capfd.readouterr().out
    assert run_cli([*args, "/dev/stderr"]) == 0
    assert marker in capfd.readouterr().err
    assert run_cli([*args, os.devnull]) == 0


@pytest.mark.skipif(os.name != "posix", reason="POSIX stream destinations")
def test_redirected_standard_stream_cannot_overwrite_input(tmp_path, monkeypatch):
    from worldflux_cli import report_io

    src = tmp_path / "run.jsonl"
    src.write_bytes(RAW)
    with src.open("r+b") as redirected:
        monkeypatch.setitem(report_io._STANDARD_STREAMS, Path("/dev/stdout"), redirected.fileno())
        assert run_cli(["export-csv", str(src), "--out", "/dev/stdout"]) == 2
    assert src.read_bytes() == RAW


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="requires a FIFO")
def test_export_csv_writes_through_named_pipe(tmp_path):
    src, out = tmp_path / "run.jsonl", tmp_path / "stream"
    src.write_bytes(RAW)
    os.mkfifo(out)
    with os.fdopen(os.open(out, os.O_RDONLY | os.O_NONBLOCK), "rb") as reader:
        assert run_cli(["export-csv", str(src), "--out", str(out)]) == 0
        assert reader.read().startswith(b"file_name,file_format")
    assert out.is_fifo()


def test_compliance_replay_quotes_filename_and_omits_home_path(tmp_path, capsys):
    src = tmp_path / "-arm`v2.jsonl"
    src.write_bytes(RAW)
    policy = tmp_path / "rules.toml"
    policy.write_text("[policy]\nname='local'\nmin_clearance_m=0.8\n")
    assert run_cli(["iso10218-check", str(src), "--policy", str(policy)]) == 0
    out = capsys.readouterr().out
    assert "Reproduce offline: ``worldflux verify './-arm`v2.jsonl'" in out
    assert "--policy rules.toml``" in out and str(tmp_path) not in out


def test_mod_gate_protects_inputs_and_all_outputs_before_first_write(tmp_path):
    src, report = tmp_path / "log.jsonl", tmp_path / "report.html"
    src.write_bytes(RAW)
    for dest in (src, report):
        assert run_cli(["mod-gate", str(src), str(src), "--html", str(report), "--out", str(dest)]) == 2
        assert not report.exists() and src.read_bytes() == RAW


def test_client_bundle_rejects_symlink_before_publication_and_escapes_label(tmp_path):
    src, target = tmp_path / "log.jsonl", tmp_path / "out"
    src.write_bytes(RAW)
    target.mkdir()
    manifest = target / "05_DELIVERABLE_MANIFEST.json"
    previous = tmp_path / "old"
    previous.write_text("prior")
    manifest.symlink_to(previous)
    args = ["client-deliverable", str(src), "--out-dir", str(target), "--company", "<b>[lab](x)"]
    assert run_cli(args) == 2
    assert previous.read_text() == "prior" and list(target.iterdir()) == [manifest]
    manifest.unlink()
    assert run_cli(args) == 0
    md = (target / "01_EXECUTIVE_SUMMARY.md").read_text()
    assert "<b>" not in md and "[lab](x)" not in md


def test_receipt_nonfinite_cannot_stand_in_for_zero_and_large_integer_is_invalid():
    report = evaluate_substantial_modification(RAW, RAW, "base", "next", POLICY)
    payload = report.to_dict()
    assert payload["physical_deltas"]["speed_delta_mps"] == 0
    assert mod_gate.verify_mod_gate_receipt(payload)["verified"]
    for value in (float("nan"), float("inf"), 10**400):
        payload["physical_deltas"]["speed_delta_mps"] = value
        assert not mod_gate.verify_mod_gate_receipt(payload)["verified"]
        with pytest.raises(ValueError, match="mass"):
            evaluate_substantial_modification(RAW, RAW, "base", "next", POLICY, robot_mass_kg=value)
    with pytest.raises(ValueError, match="range"):
        mod_gate.compute_iso15066_biomechanics(speed_mps=1e308, mass_kg=10)


def test_diagnostic_output_and_last_format_selection(capsys):
    for flags in (["--format=json", "--format", "text"], ["--format=text", "--", "--format=json"]):
        cli_errors._emit_shielded_error(
            TypeError("password=DEMO_VALUE\x1b[2J\nwarning"), argv=["summary", "data", *flags],
            supports_force=False,
        )
        out = capsys.readouterr()
        assert not out.out and "DEMO_VALUE" not in out.err and "\x1b" not in out.err
        assert len(out.err.splitlines()) == 1


def test_malformed_export_characters_cannot_break_xml_or_markdown():
    report = replace(audit_bytes("log.jsonl", RAW), file_name="label\udcff\uffff")
    ET.fromstring(reporter.render_junit_xml([report]))
    ET.fromstring(reporter.render_safety_badge_svg(report, label=report.file_name))
    axiom = replace(report.axioms[0], metric="a|b")
    md = reporter.render_github_markdown(replace(report, axioms=[axiom]))
    assert "a|b" not in md
    assert reporter._csv_safe_cell("\u2060=1").startswith("'")


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1, 0])
def test_invalid_scales_are_rejected_before_analysis(bad, capsys):
    assert run_cli(["mod-gate", "a", "b", "--mass-kg", str(bad)]) == 2
    assert "positive finite" in capsys.readouterr().err
    with pytest.raises(ValueError, match="scale"):
        command_response.scan_responses(
            [], [0], bad, 0, peak_at=0, peak_dim=None, after_hold=False
        )
    if bad != 0:
        with pytest.raises(ValueError, match="tolerance"):
            runtime_alignment.ordered_pairs([(1, 0)], [(2, 0)], bad)


def test_empty_response_work_and_integer_episode_identity():
    summary, _, _ = command_response.scan_responses(
        [], [0, 1], 1, 0, peak_at=0, peak_dim=None, after_hold=False
    )
    assert summary["examined_pairs"] == 0
    assert runtime_audit._extract_episode({"episode_index": 2**53 + 1}) == 2**53 + 1
    assert not runtime_audit._parse_strict_bool(float("nan"))
    with pytest.raises(ValueError, match="clocks"):
        runtime_alignment.ordered_pairs([(float("nan"), 0)], [(2, 0)])


def test_invalid_measurements_cannot_be_scored_as_zero():
    report = audit_bytes("log.jsonl", RAW)
    for speed in (float("nan"), float("inf"), 1e308):
        with pytest.raises(ValueError):
            screening.regime_severity(replace(report, max_speed_mps=speed), POLICY)
    simple = SimpleNamespace(min_clearance_m=0, max_speed_mps=0, unsafe_collision_count=0,
                             not_evaluated_axioms=[])
    assert mutation_bench._naive_threshold_verdict(simple, simple) == "REGRESSION_DETECTED"
    simple.not_evaluated_axioms = ["P01"]
    assert mutation_bench._naive_threshold_verdict(simple, simple) == "CLEAN"


def test_invalid_deployment_rate_still_produces_a_failure_receipt():
    cfg = sim_check.parse_sim_artifact('{"control_hz":20}', file_name="sim.json")
    report = sim_check.check_sim_to_real_configs(cfg, deploy_hz=10**400)
    assert not report["passed"] and report["evidence"]["deployHzBinary64"] is None
    json.dumps(report, allow_nan=False)


def test_in_memory_input_contract_enforces_same_read_limit(monkeypatch):
    monkeypatch.setattr(input_contract, "MAX_INPUT_BYTES", 4)
    with pytest.raises(ValueError, match="byte limit"):
        input_contract.check_mcap_bytes(bytes(5), {})


def test_pack_text_uses_the_same_warning_verdict_as_json(tmp_path, capsys):
    src = tmp_path / "run.jsonl"
    rows = [json.loads(row) for row in RAW.splitlines() if row.strip()]
    rows[0]["operator_id"] = "synthetic"
    src.write_text("\n".join(map(json.dumps, rows)))
    args = ["jis-b-8445", str(src), "--fail-on-warn", "--format"]
    assert run_cli([*args, "json"]) == 2
    verdict = json.loads(capsys.readouterr().out)["conformance_verdict"]
    assert verdict == "TELEMETRY_PRECHECK_FAIL"
    assert run_cli([*args, "text"]) == 2
    assert verdict in capsys.readouterr().out
