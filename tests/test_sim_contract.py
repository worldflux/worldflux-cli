"""Config evidence, invalid declarations and MuJoCo unit semantics."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import runpy

import pytest

from worldflux_cli.cli import run_cli
from worldflux_cli.sim_check import check_sim_to_real_configs, parse_sim_artifact


def _check(text, target=None, deploy_hz=None):
    return check_sim_to_real_configs(
        parse_sim_artifact(text, file_name="sim.yaml"),
        target_cfg=parse_sim_artifact(target, file_name="target.yaml") if target is not None else None,
        deploy_hz=deploy_hz,
    )


def test_structured_controls_and_property_substitutions():
    example = Path(__file__).parents[1] / "examples" / "verify_sim_contract.py"
    vectors = runpy.run_path(str(example))["verify"]()
    assert len(vectors) == 194 and sum(row["expected"] for row in vectors) == 34
    assert sum(row["result"] is None for row in vectors) == 3
    for row in vectors:
        report = row["result"]
        if report is not None:
            assert report["passed"] is row["expected"]
            assert bool(report["error_count"]) is not row["expected"]
            assert report["error_count"] == len(report["findings"])


@pytest.mark.parametrize(("source", "target", "expected_code"), [
    ("unknown: 123", None, "SR00"),
    ("{}", "{}", "SR00"),
    ("control_hz: 40", "joint_names: [x]", "SR00"),
    ("control_hz: 0", "control_hz: 0", "SR01"),
    ("control_hz: -2", "control_hz: -8", "SR01"),
    ("physics_dt: 1e-310", None, "SR01"),
    ("control_hz: 50", "dt: -0.05", "SR01"),
    ("control_hz: true", None, "SR01"),
    ("physics_dt: 0.01\ndecimation: 0", None, "SR01"),
    ("physics_dt: 0.01\ndecimation: 0.1", None, "SR01"),
    ("physics_dt: 0.01\ndecimation: 2\ncontrol_hz: 90", None, "SR01"),
    ("joint_names: [a, '  ']", None, "SR02"),
    ("joint_names: [a, a]", None, "SR02"),
    ("joint_names: [a, b]\nkp: [2]", None, "SR03"),
    ("joint_names: [a, b]\nkp: 2\nkd: [1, 0]", None, "SR03"),
    ("joint_names: [a, b]\nkp: {a: 3, z: 4}", None, "SR03"),
    ("joint_names: [a]\nkp: [1]\nkd: [.nan]", None, "SR03"),
    ('{"joint_names":["a"], "joint_limits":{"a":{"lower":"2","upper":3}}}', None, "SR03"),
    ("joint_names: [a]\naction_units: rad", "joint_names: [a]\naction_units: deg", "SR04"),
    ("obs_dim: 1.5", None, "SR05"),
    ("action_dim: -1", None, "SR05"),
])
def test_invalid_contracts_are_located(source, target, expected_code):
    report = _check(source, target)
    assert not report["passed"] and report["verdict"] == "FAIL"
    assert any(item["code"] == expected_code and item["detail"] for item in report["findings"])
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("bad_rate", [0, -1, float("inf"), float("nan"), True])
def test_unusable_deployment_override_never_masks_invalid_value(bad_rate):
    report = _check("dt: 0.02", "control_hz: 50", deploy_hz=bad_rate)
    assert not report["passed"] and any("deploy_hz" in f["detail"] for f in report["findings"])
    json.dumps(report, allow_nan=False)


def test_named_gains_align_by_declared_joint_not_dict_iteration():
    sim = "joint_names:\n- a\n- b\nkp: {a: 0, b: 5}\nkd: {b: 1, a: 0}"
    assert _check(sim)["passed"]
    result = _check(sim.replace("b: 1, a: 0", "b: 0, a: 1"))
    assert not result["passed"] and "[1]" in result["findings"][0]["detail"]


def test_urdf_direct_actuated_joints_only_and_invalid_limits():
    text = (
        '<robot><joint name="a" type="revolute"><limit lower="-1" upper="1"/></joint>'
        '<joint name="m" type="revolute"><mimic joint="a"/></joint>'
        '<transmission><joint name="a"/></transmission><joint name="x" type="fixed"/></robot>'
    )
    assert _check("joint_names: [a]", text)["passed"]
    for bad in ("NaN", "inf", "bad"):
        result = _check("joint_names: [a]", text.replace("-1", bad))
        assert not result["passed"] and result["findings"][0]["code"] == "SR03"


def test_mjcf_inherited_ranges_and_angular_conversion():
    model = (
        '<mujoco><default><joint range="-90 180"/><default class="arm"><joint range="-20 30"/>'
        '</default></default><worldbody><body childclass="arm">'
        '<joint name="a"/><joint name="b" class="main"/><joint name="c" type="slide" range="-2 12"/>'
        '</body></worldbody></mujoco>'
    )
    parsed = parse_sim_artifact(model, file_name="arm.xml")
    assert parsed["joints"] == ["a", "b", "c"]
    assert [row["upper"] for row in parsed["joint_limits"]] == pytest.approx([.5235987756, 3.1415926536, 12])
    assert parsed["max_limit"] == pytest.approx(3.1415926536)
    assert _check(model)["passed"]
    bad = model.replace("-20 30", "60 -10")
    assert _check(bad)["findings"][0]["code"] == "SR03"
    assert _check(bad.replace('name="a"', 'name="a" range="-15 15"'))["passed"]
    radians = model.replace("<mujoco>", '<mujoco><compiler angle="radian"/>')
    assert parse_sim_artifact(radians, file_name="arm.xml")["max_limit"] == 180
    partial = _check(model.replace('<joint name="a"/>', '<include file="other.xml"/>'))
    assert not partial["passed"] and partial["coverage_status"] == "INCOMPLETE"


def test_evidence_binds_source_contents_and_legacy_digest_keeps_its_scope():
    first = _check("dt: 0.02\njoint_names: [a, b]", "control_hz: 50", 50)
    other = _check("dt: 0.02\njoint_names: [c, d]", "control_hz: 50", 50)
    assert first["sim_check_sha256"] == other["sim_check_sha256"]
    assert first["evidence_sha256"] != other["evidence_sha256"]
    encoded = json.dumps(first["evidence"], sort_keys=True, separators=(",", ":")).encode()
    assert first["evidence_sha256"] == hashlib.sha256(encoded).hexdigest()
    assert not _check("dt: 0.02", "control_hz: 100", 50)["passed"]


def test_duplicate_or_unreadable_configuration_returns_tool_error(tmp_path, capsys):
    for name, text in (
        ("arm.xml", "<robot><joint></robot>"),
        ("sim.json", '{"dt": 0.05,"dt": 0.01}'),
        ("sim.yaml", "dt: 0.05\ndt: 0.01"),
        ("sim.toml", "[sim]\ndt = 0.05\n[sim]\ndt = 0.01"),
    ):
        path = tmp_path / name
        path.write_text(text, encoding="utf-8")
        assert run_cli(["sim-check", str(path), "--json"]) == 2
        err = capsys.readouterr().err
        assert err and "Traceback" not in err
    for path in (tmp_path / "sim.yaml", tmp_path / "target.yaml"):
        path.write_bytes(b"control_hz: 20")
        assert run_cli(["sim-check", str(path), "--out", str(path)]) == 2
        assert path.read_bytes() == b"control_hz: 20"
