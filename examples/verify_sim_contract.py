"""Generate offline sim-check controls and compare the CLI with browser code.

Python 3.11+ and PyYAML are optional for --reference, which also verifies
that the structured fixtures load identically in three independent readers.
"""

from __future__ import annotations

import json
import sys

from worldflux_cli.sim_check import check_sim_to_real_configs, parse_sim_artifact


TARGET = json.dumps(
    {
        "control_hz": 50,
        "joint_names": ["x", "y"],
        "obs_dim": 8,
        "action_dim": 2,
        "action_units": "rad",
    }
)


def contracts():
    """Equivalent JSON, YAML and TOML configurations with single-property changes."""
    for dt, decimation in ((0.02, 1), (0.01, 2), (0.005, 4), (0.002, 10), (0.00125, 16)):
        base = {
            "physics_dt": dt,
            "decimation": decimation,
            "joint_names": ["x", "y"],
            "obs_dim": 8,
            "action_dim": 2,
            "kp": [2, 1],
            "kd": [0.5, 0.5],
        }
        for name, change, expected in (
            ("clean", {}, True),
            ("drift", {"decimation": decimation + 1}, False),
            ("conflict", {"control_hz": 70}, False),
            ("permutation", {"joint_names": ["y", "x"]}, False),
            ("quoted", {"obs_dim": "8"}, False),
            ("gain", {"kp": [2, -0.001]}, False),
            ("damping", {"kd": [0, 2]}, False),
            ("duplicates", {"joint_names": ["x", "x"]}, False),
            ("limits", {"joint_limits": [[-0.4, 0.8], [-0.6, 0.7]]}, True),
            ("inverted", {"joint_limits": [[-0.4, 0.8], [0.9, 0.7]]}, False),
            ("degrees", {"action_units": "deg"}, False),
            ("fraction", {"decimation": decimation + 0.0001}, False),
        ):
            data = base | change
            for ext, source in (
                ("json", json.dumps({"sim": data})),
                ("yaml", "sim:\n" + "\n".join(f"  {k}: {json.dumps(v)}" for k, v in data.items())),
                ("toml", "[sim]\n" + "\n".join(f"{k} = {json.dumps(v)}" for k, v in data.items())),
            ):
                yield f"{name}-{decimation}.{ext}", source, expected, data

    for rate, expected in ((47.5, True), (47.499999, False), (50, True), (52.63, True), (52.64, False)):
        yield f"rate-{rate}.yaml", f"control_hz: {rate}", expected, None
    for name, ext, source, expected in (
        ("dupTable", "toml", "[sim]\nphysics_dt=0.01\n[sim]\ndecimation=2", False),
        ("dupInline", "yaml", "sim: {physics_dt: 0.02, physics_dt: 0.02}", False),
        (
            "anchorUnsupported",
            "yaml",
            "defaults: &base\n  physics_dt: 0.04\nsim:\n  <<: *base\ncontrol_hz: 50",
            False,
        ),
        ("missingDamping", "yaml", 'joint_names: [x, y]\ncontrol_hz: 50\nkp: [12, "oops"]', False),
        (
            "missingJoint",
            "xml",
            '<robot name="x"><joint name="x" type="revolute"/><joint type="revolute"/><joint name="y" type="revolute"/></robot>',
            False,
        ),
        (
            "fixed",
            "xml",
            '<robot name="x"><joint name="x" type="revolute"/><joint name="base" type="fixed"/><joint name="y" type="prismatic"/></robot>',
            True,
        ),
        (
            "inheritedNegative",
            "xml",
            '<mujoco><default><joint type="hinge" limited="true" range="80 -20"/></default><worldbody><body><joint name="x"/><joint name="y"/></body></worldbody></mujoco>',
            False,
        ),
        ("malformedBool", "json", '{"physics_dt": 0.02, "obs_dim": true}', False),
        ("crossDim", "json", '{"physics_dt": 0.02, "obs_dim": 9}', False),
    ):
        yield f"{name}.{ext}", source, expected, None


def verify(reference: bool = False) -> list[dict]:
    if reference:
        import tomllib

        import yaml

        readers = {"json": json.loads, "toml": tomllib.loads, "yaml": yaml.safe_load}
    rows = []
    target = parse_sim_artifact(TARGET, file_name="target.json")
    for name, source, expected, original in contracts():
        if reference and original is not None and readers[name.split(".")[-1]](source) != {"sim": original}:
            raise AssertionError(f"Fixture roundtrip changed values in {name}")
        try:
            sim = parse_sim_artifact(source, file_name=name)
        except ValueError:
            if name not in {"dupTable.toml", "dupInline.yaml", "anchorUnsupported.yaml"}:
                raise
            report = None
        else:
            report = check_sim_to_real_configs(sim, target_cfg=target)
        if bool(report and report["passed"]) != expected:
            raise AssertionError(f"Unexpected result for {name}: {report}")
        rows.append({"name": name, "source": source, "expected": expected, "result": report})
    return rows


if __name__ == "__main__":
    print(json.dumps({"target": TARGET, "rows": verify("--reference" in sys.argv)}))
