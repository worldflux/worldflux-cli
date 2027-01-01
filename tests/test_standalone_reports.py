"""Machine and human receipts must agree on observed data, coverage and identity."""

from __future__ import annotations

import csv
from dataclasses import replace
from html.parser import HTMLParser
import io
import json
import xml.etree.ElementTree as ET

import pytest

from worldflux_cli.cli import run_cli
from worldflux_cli.evaluator import (
    SafetyPolicy,
    audit_batch_files,
    audit_bytes,
    audit_with_counterfactuals,
    diff_reports,
)
from worldflux_cli.reporter import (
    render_batch_csv,
    render_batch_html_report,
    render_batch_terminal_report,
    render_diff_html_report,
    render_github_markdown,
    render_html_report,
    render_junit_xml,
    render_safety_badge_svg,
    render_sarif_report,
    render_terminal_report,
)
from worldflux_cli.standalone import trace_indices


def test_missing_measurements_are_distinct_from_measured_zero(tmp_path):
    for missing in (True, False):
        row = {"jerk_mps3": 1} if missing else {"clearance_m": 0, "speed_mps": 0, "collision": False}
        path = tmp_path / "movement.jsonl"
        path.write_text(json.dumps(row))
        batch = audit_batch_files([path])
        rep = batch.reports[0]
        payload = batch.to_dict()
        assert payload["worst_clearance_m"] == (None if missing else 0)
        assert payload["total_collisions"] == (None if missing else 1)
        assert payload["reports"][0]["min_clearance_m"] == (None if missing else 0)
        assert payload["reports"][0]["max_speed_mps"] == (None if missing else 0)
        assert payload["reports"][0]["unsafe_collision_count"] == (None if missing else 1)
        for content in (
            render_batch_terminal_report(batch),
            render_batch_html_report(batch),
            render_terminal_report(rep),
            render_html_report(rep),
            render_github_markdown(rep),
        ):
            assert ("not measured" in content) == missing
        csv_data = list(csv.reader(io.StringIO(render_batch_csv(batch))))[1]
        assert csv_data[5:7] == (["", ""] if missing else ["0.0000", "1"])
        badge = render_safety_badge_svg(rep)
        assert ("no clearance" in badge) == missing
        assert ("0.00m" in badge) != missing
    cf = audit_with_counterfactuals("arm.jsonl", b'{"jerk_mps3":1}', ["wet-floor"]).to_dict()
    assert cf["nominal_baseline"]["min_clearance_m"] is None
    assert cf["counterfactual_delta"]["clearance_delta_m"] is None


def test_corruption_and_failed_checks_are_both_reported():
    rep = audit_bytes("test.jsonl", b'{"clearance_m":0,"speed_mps":0.2}\n{invalid\n')
    assert not rep.passed and rep.failure_count > 0 and rep.corrupt_line_count == 1
    page = render_html_report(rep)
    assert "Incomplete evidence" in page and "1 invalid record" in page
    root = ET.fromstring(render_junit_xml([rep]))
    assert int(root.get("failures")) == rep.failure_count + 1
    assert len(root.findall(".//failure")) == rep.failure_count + 1
    assert root.find(".//failure[@type='SafetyGateViolation']") is not None
    assert root.find(".//failure[@type='DecodeIntegrityFailure']") is not None
    sarif = render_sarif_report([rep])
    failures = {record["ruleId"] for record in sarif["runs"][0]["results"]}
    assert {"WF-P01", "WF-DECODE-INTEGRITY"} <= failures


class Document(HTMLParser):
    def __init__(self, text):
        super().__init__()
        self.tags = []
        self.feed(text)
        self.close()

    def handle_starttag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))


def test_offline_document_structure_and_untrusted_text(tmp_path):
    marker = 'A & "B" <em data-sentinel>sample</em>'
    source = tmp_path / "a.jsonl"
    source.write_bytes(b'{"clearance_m":2,"speed_mps":0.2,"rgb_glare_active":false,"note":"PRIVATE"}\n' * 3)
    policy = SafetyPolicy(name=marker, min_clearance_m=0.80621)
    batch = audit_batch_files([source], policy=policy)
    report = replace(batch.reports[0], file_name=marker)
    batch = replace(batch, reports=[report])
    first = render_html_report(report)
    assert first == render_html_report(report)
    assert "Applied policy" in first and ".80621" in first and "0.81 m" not in first
    assert first.count("NO EXPOSURE") == 2
    assert all(a.exposure_count == 0 for a in report.axioms if a.code in {"P03", "P09"})
    for html in (
        first,
        render_batch_html_report(batch),
        render_diff_html_report(diff_reports(report, report)),
    ):
        doc = Document(html)
        assert "PRIVATE" not in html and "&lt;em data-sentinel&gt;" in html
        assert not any(name in {"script", "iframe", "em", "form", "img", "object"} for name, _ in doc.tags)
        assert any(name == "caption" for name, _ in doc.tags)
        assert any(attrs.get("scope") == "row" for _, attrs in doc.tags)
        assert any(attrs.get("scope") == "col" for _, attrs in doc.tags)
        assert any(attrs.get("role") == "region" and attrs.get("tabindex") == "0" for _, attrs in doc.tags)
        policy = next(
            attrs["content"]
            for name, attrs in doc.tags
            if attrs.get("http-equiv") == "Content-Security-Policy"
        )
        assert "default-src 'none'" in policy and "base-uri 'none'" in policy
    ET.fromstring(render_safety_badge_svg(report, "\x00" + marker))


def test_long_static_plot_keeps_boundary_samples_and_one_frame_extremes():
    rep = audit_bytes("demo.jsonl", b'{"clearance_m":2,"speed_mps":0.2}')
    samples = rep.timeline * 100_000
    for i, value in ((17777, 4.0), (17778, 0.1), (99998, 0.2)):
        samples[i] = replace(samples[i], clearance_m=value)
    shown = list(trace_indices(samples))
    assert shown == sorted(set(shown)) and len(shown) <= 4 * 768
    assert {0, 17777, 17778, 99998, 99999} <= set(shown)
    rendered = render_html_report(replace(rep, timeline=samples, frame_count=len(samples)))
    assert len(rendered.encode()) < 200_000
    assert "highest clearance per frame group" in rendered
    samples[501] = replace(samples[501], clearance_measured=False)
    assert "Chart omitted" in render_html_report(replace(rep, timeline=samples, frame_count=len(samples)))


@pytest.mark.parametrize("leading", ["=", "\n=", "\u00a0+", "\ufeff@", "\u200b-"])
def test_csv_names_are_text_even_after_leading_whitespace(tmp_path, leading):
    source = tmp_path / "a.jsonl"
    source.write_bytes(b'{"speed_mps":0.25,"clearance_m":2}')
    batch = audit_batch_files([source])
    rep = replace(batch.reports[0], file_name=leading + "SYNTHETIC")
    rows = list(csv.reader(io.StringIO(render_batch_csv(replace(batch, reports=[rep])))))
    assert rows[1][0] == "'" + rep.file_name


def test_audit_and_batch_exports_protect_input_and_policy(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    log = tmp_path / "test.jsonl"
    policy = tmp_path / "worldflux.toml"
    log.write_bytes(b'{"speed_mps":0.25,"clearance_m":2}')
    policy.write_text("[policy]\nmin_clearance_m=0.8")
    link = tmp_path / "alias.html"
    link.hardlink_to(log)
    before = {src: src.read_bytes() for src in [log, policy]}
    for args in (
        ["audit", str(log), "--report", str(link)],
        ["audit", str(log), "--json", str(policy)],
        ["batch", str(tmp_path), "--csv", str(log)],
        ["batch", str(log), "--report", str(policy)],
    ):
        assert run_cli(args) == 2
        assert "different files" in capsys.readouterr().err
        assert all(src.read_bytes() == original for src, original in before.items())


def test_model_card_uses_custom_policy_path_and_preserves_backticks(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    policy = tmp_path / "worldflux.toml"
    policy.write_text("[policy]\nname = 'Lab: \"West\"'\nmin_clearance_m=0.8027")
    src = tmp_path / "arm`sample.jsonl"
    src.write_bytes(b'{"jerk_mps3":0.1}')
    for flags in ([], ["--policy", str(policy)]):
        assert run_cli(["cert-card", str(src), *flags]) == 0
        card = capsys.readouterr().out
        assert "min_clearance_m: null" in card
        assert "not measured" in card
        assert "--policy worldflux.toml" in card and str(tmp_path) not in card
        assert "``worldflux verify 'arm`sample.jsonl'" in card
        assert json.loads(card.split("policy_profile: ", 1)[1].splitlines()[0]) == 'Lab: "West"'


def test_dense_irregular_clocks_keep_short_reversals_and_never_bridge_a_missing_measurement():
    rep = audit_bytes("dense.jsonl", b'{"clearance_m":1.5,"speed_mps":0.2}')
    points = [
        replace(
            rep.timeline[0],
            tick=i,
            stamp=i * 0.003 + (i % 3) * 0.0001 + (0.5 if i >= 9000 else 0),
            clearance_m=1.1 if i % 2 else 1.5,
        )
        for i in range(20_001)
    ]
    step = (len(points) + 767) // 768
    first, second = step * 180, step * 400
    for offset, value in ((first + 3, 0.07), (first + 4, 4.0), (second + 5, 5.0), (second + 6, 0.02)):
        points[offset] = replace(points[offset], clearance_m=value)
    selected = list(trace_indices(points))
    assert selected == sorted(set(selected))
    for start in range(0, len(points), step):
        end = min(start + step, len(points))
        group = range(start, end)
        keep = [index for index in selected if start <= index < end]
        assert keep[0] == start and keep[-1] == end - 1
        assert min(points[i].clearance_m for i in group) == min(points[i].clearance_m for i in keep)
        assert max(points[i].clearance_m for i in group) == max(points[i].clearance_m for i in keep)
    assert selected.index(first + 3) < selected.index(first + 4)
    assert selected.index(second + 5) < selected.index(second + 6)
    points[first + 7] = replace(points[first + 7], clearance_measured=False)
    page = render_html_report(replace(rep, timeline=points, frame_count=len(points)))
    assert "Chart omitted" in page and "<svg" not in page


def test_export_csv_rejects_source_alias_and_preserves_prior_output(tmp_path, monkeypatch):
    import errno
    import os

    source = tmp_path / "source.jsonl"
    source.write_bytes(b'{"speed_mps":0.25,"clearance_m":2}')
    dest = tmp_path / "report.csv"
    dest.hardlink_to(source)
    args = ["export-csv", str(source), "--out", str(dest)]
    assert run_cli(args) == 2
    assert source.read_bytes() == b'{"speed_mps":0.25,"clearance_m":2}'
    dest.unlink()
    dest.write_bytes(b"prior")

    def fail(*args):
        raise OSError(errno.EXDEV, "cross-device link")

    monkeypatch.setattr(os, "replace", fail)
    assert run_cli(args) == 2
    assert dest.read_bytes() == b"prior" and set(tmp_path.iterdir()) == {source, dest}
