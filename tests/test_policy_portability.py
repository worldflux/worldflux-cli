"""The dependency-free Python 3.10 policy reader must never drop bad settings."""

import sys

import pytest

from worldflux_cli.evaluator import load_policy_toml


@pytest.fixture(params=["platform", "fallback"])
def reader(request, tmp_path, monkeypatch):
    if request.param == "fallback":
        monkeypatch.setitem(sys.modules, "tomllib", None)

    def load(text):
        path = tmp_path / "limits.toml"
        path.write_text(text, encoding="utf-8")
        return load_policy_toml(path)

    return load


@pytest.mark.parametrize(
    "document",
    [
        "[[broken",
        "[policy]\nmin_clearance_m 0.1",
        "[policy]\nname = 'unclosed",
        '[policy]\nname = "a" trailing "b"',
        "[policy]\nname = ",
        "[policy]\nname = 23",
        "[policy]\nmin_clearance_m = 0.8\nmin_clearance_m = 0.0",
        "[worldflux.policy]\n[worldflux.policy]",
        "worldflux = 23\n[worldflux.policy]\nmin_clearance_m = 1",
        "[policy]\nmax_jerk_mps3 = 01",
        "[policy]\nmax_jerk_mps3 = .5",
        "[policy]\nmax_jerk_mps3 = 1.",
        "[policy]\nmax_jerk_mps3 = true",
        "[policy]\nmax_jerk_mps3 = nan",
        "[policy]\nmax_jerk_mps3 = " + "9" * 400,
        "",
        "# no policy\n",
        "[policy]",
        "[policy]\nname = '   '",
        '[policy]\nname = "first\\nsecond"',
        "min_clearance_m=3\n[policy]\nmin_clearance_m=0.1",
        "[policy]\nmin_clearance_m=3\n[worldflux.policy]\nmin_clearance_m=0.1",
        "[worldflux]\nmin_clearance_m=3\n[worldflux.policy]\nmin_clearance_m=0.1",
        "[worldflux]\nbase_profile='warehouse-amr'\n[worldflux.policy]\nmin_clearance_m=0.1",
    ],
)
def test_invalid_policies_never_fall_back_to_defaults(reader, document):
    with pytest.raises(ValueError):
        reader(document)


@pytest.mark.parametrize("section", ["", "[policy]", "[worldflux]", "[worldflux.policy]"])
def test_policy_formats_preserve_strings_numbers_and_comments(reader, section):
    policy = reader(
        section + '\n# example\nname = "aisle #7 \\"north\\"" # description\n'
        "base_profile = 'warehouse-amr'\nmin_clearance_m = +1.25e-1\n"
        "max_jerk_mps3 = 1_000\n"
    )
    assert policy.name == 'aisle #7 "north"'
    assert policy.min_clearance_m == 0.125
    assert policy.max_jerk_mps3 == 1000
    assert policy.corridor_speed_mps == 1.65


def test_export_preserves_exact_thresholds_and_strings(reader):
    from worldflux_cli.evaluator import SafetyPolicy, audit_bytes
    from worldflux_cli.scaffolds import _render_policy_toml

    custom = SafetyPolicy(
        name='Dock \\rotor #8 "west"',
        min_clearance_m=.80621,
        blind_corner_clearance_m=.87654321,
        blind_corner_speed_mps=1.025,
        glare_speed_mps=.871231,
        corridor_speed_mps=1.0000000003,
        max_jerk_mps3=6.495,
    )
    restored = reader(_render_policy_toml(custom))
    assert restored == custom
    report = audit_bytes("local", b'{"clearance_m":0.807}', policy=restored)
    assert report.passed
    assert report.to_dict()["policy_thresholds"]["min_clearance_m"] == custom.min_clearance_m


def test_zero_and_large_finite_thresholds_keep_their_meaning(reader):
    from worldflux_cli.evaluator import audit_bytes

    zero = reader("[policy]\nmin_clearance_m=0")
    large = reader("[policy]\nmin_clearance_m=1e40")
    data = b'{"clearance_m":1.5}'
    assert audit_bytes("a", data, policy=zero).passed
    assert not audit_bytes("b", data, policy=large).passed


def test_policy_diff_reports_a_single_representable_step(tmp_path, capsys):
    import json
    import math

    from worldflux_cli.cli import run_cli

    base, candidate = tmp_path / "base.toml", tmp_path / "candidate.toml"
    base.write_text("[policy]\nmin_clearance_m=0.8\nglare_speed_mps=1.0")
    candidate.write_text(
        f"[policy]\nmin_clearance_m={math.nextafter(.8, 0.)}\nglare_speed_mps={math.nextafter(1., 2.)}"
    )
    assert run_cli(["policy-diff", str(base), str(candidate), "--fail-on", "relaxed"]) == 2
    report = json.loads(capsys.readouterr().out)
    assert [field["field"] for field in report["relaxed_fields"]] == ["min_clearance_m", "glare_speed_mps"]
