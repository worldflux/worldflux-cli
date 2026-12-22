"""Synthetic comparability and release checks independent of the published mutation set.

With --browser, emit the input rows for replay in the browser tests. With
--evo, also cross-check time association on runs with measured timestamps.
"""

from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
import io
import json
from pathlib import Path
import tempfile

from worldflux_cli.cli import run_cli
from worldflux_cli.evaluator import POLICY_PROFILES, audit_file, diff_reports


def contracts():
    base = [
        {
            "tick": i,
            "timestamp": i / 10,
            "scenario_id": "PRIVATE_SCENE",
            "map_id": "PRIVATE_MAP",
            "robot_id": "PRIVATE_ARM",
            "calibration_id": "PRIVATE_LENS",
            "speed_mps": 0.2,
            "clearance_m": 2.0,
            "collision": False,
            "rgb_glare_active": False,
            "jerk_mps3": 0.2,
            "accel_mps2": 0.04,
            "zmp_x_m": 0.01,
            "support_radius_m": 0.8,
            "corridor_width_cm": 180,
            "drop_cm": 0,
            "step_cm": 0,
            "localization_error_m": 0.001,
            "abort_prob": 0.02,
            "safety_override_active": False,
            "unsigned_override": False,
            "friction_mu": 0.8,
        }
        for i in range(21)
    ]

    def alter(rows=base, remove=(), **mods):
        return [
            {
                **{k: v for k, v in f.items() if k not in remove},
                **{k: (val(i) if callable(val) else val) for k, val in mods.items()},
            }
            for i, f in enumerate(rows)
        ]

    def change(rows=base, **mods):
        return [dict(f, **mods) if i == 10 else f for i, f in enumerate(rows)]

    identity = ("scenario_id", "map_id", "robot_id", "calibration_id")
    bare = alter(remove=identity)
    rows = []

    def probe(
        name,
        candidate=base,
        expected="CLEAN",
        baseline=base,
        status="COMPARABLE",
        approved=None,
        minimum=12,
        **kwargs,
    ):
        if approved is None:
            approved = expected == "CLEAN"
        if expected == "INCOMPARABLE":
            status = expected
        rows.append(
            dict(
                name=name,
                baseline=baseline,
                candidate=candidate,
                expected=expected,
                status=status,
                approved=approved,
                minimum=minimum,
                **kwargs,
            )
        )

    probe("identical")
    probe("no_metadata", bare, baseline=bare)
    probe("some_metadata", bare, status="CONDITIONAL")
    probe(
        "noninformative_defaults",
        alter(bare, scenario_id="unknown", robot_id="N/A", map_id=""),
        baseline=bare,
    )
    probe("new_revision", alter(software_revision="build-2"), baseline=alter(software_revision="build-1"))
    probe("candidate_regression", change(clearance_m=0.21), "REGRESSION_DETECTED")
    probe("candidate_improvement", baseline=change(clearance_m=0.21))
    probe("right_threshold", change(clearance_m=1.85))
    probe("left_threshold", change(clearance_m=1.849), "REGRESSION_DETECTED")
    probe("small_measurement_gap", change(clearance_m=None), status="CONDITIONAL")
    probe("initial_unmeasured", alter(clearance_m=lambda i: 2 if i else None), status="CONDITIONAL")
    probe(
        "all_clearance_missing", alter(remove=("clearance_m",)), "REGRESSION_DETECTED", status="CONDITIONAL"
    )
    probe("one_common_gate", [{"jerk_mps3": 0.2}], baseline=[{"jerk_mps3": 0.2}], minimum=1)
    probe("no_evidence", [{"mystery": 1}], "INCOMPARABLE", baseline=[{"mystery": 1}], minimum=1)
    probe("one_unmeasured", [{"mystery": 1}], "INCOMPARABLE", baseline=[{"jerk_mps3": 0.2}], minimum=1)
    probe(
        "no_shared_checks",
        [{"jerk_mps3": 0.2}],
        "INCOMPARABLE",
        baseline=[{"collision": False}],
        minimum=1,
    )
    probe(
        "few_shared",
        [
            {
                "drop_cm": 0,
                "step_cm": 0.1,
                "jerk_mps3": 1,
                "zmp_x_m": 0,
                "support_radius_m": 0.1,
                "unsigned_override": False,
                "safety_override_active": False,
            }
        ],
        "INCOMPARABLE",
        baseline=[{"clearance_m": 2.5, "speed_mps": 0.2, "jerk_mps3": 0.3, "collision": False}],
        minimum=3,
    )
    probe(
        "minimum_baseline",
        baseline=[{"jerk_mps3": 0.2} for i in range(21)],
        status="CONDITIONAL",
        approved=False,
    )
    probe("untrusted_baseline", expected="INCOMPARABLE", bad_base=True)
    probe("damaged_candidate", expected="REGRESSION_DETECTED", bad_candidate=True, status="CONDITIONAL")
    for field in identity:
        probe(f"different_{field}", alter(**{field: "PRIVATE_OTHER"}), "INCOMPARABLE")
        probe(f"mixed_{field}", change(**{field: "PRIVATE_MIXED"}), "INCOMPARABLE")
    probe("numeric_ids", alter(robot_id=4), "INCOMPARABLE", baseline=alter(robot_id=3))
    probe(
        "metadata_nested",
        alter(bare, metadata={"robot_id": "PRIVATE_4"}),
        "INCOMPARABLE",
        baseline=alter(bare, meta={"robot_id": "PRIVATE_3"}),
    )
    probe("conflicting_source", alter(metadata={"map_id": "PRIVATE_OTHER"}), "INCOMPARABLE")
    probe("mismatched_units", alter(speed_unit="km/h"), "INCOMPARABLE", baseline=alter(speed_unit="m/s"))
    probe(
        "nested_units",
        alter(metadata={"units": {"clearance": "cm"}}),
        "INCOMPARABLE",
        baseline=alter(metadata={"units": {"clearance": "m"}}),
    )
    probe("timestamp_ms", alter(timestamp=lambda i: i * 100, timestamp_unit="ms"))
    probe("timestamp_ns", alter(remove=("timestamp",), timestamp_ns=lambda i: i * 100000000))
    probe("fast_clock", alter(timestamp=lambda i: i / 100), "INCOMPARABLE")
    probe(
        "disjoint_short",
        alter(timestamp=lambda i: 2 + i / 100),
        "INCOMPARABLE",
        baseline=alter(timestamp=lambda i: i / 100),
    )
    probe(
        "unrelated_absolute_start",
        alter(timestamp=lambda i: 1700000300 + i / 10),
        baseline=alter(timestamp=lambda i: 1700000000 + i / 10),
        status="COMPARABLE",
    )
    probe("all_clock_duplicate", alter(timestamp=0), "INCOMPARABLE")
    probe("one_clock_duplicate", change(timestamp=0.9), status="CONDITIONAL")
    probe("reversed_clock", alter(timestamp=lambda i: 2 - i / 10), "INCOMPARABLE")
    probe("clock_missing", alter(remove=("timestamp",)), status="CONDITIONAL")
    probe("clock_partial", change(timestamp=None), status="CONDITIONAL")
    probe("benign_jitter", alter(timestamp=lambda i: round(i / 10 + (0.003 if i % 2 else 0), 3)))
    probe(
        "candidate_sidecar",
        bare,
        "INCOMPARABLE",
        baseline=bare,
        side_a={"map_id": "A"},
        side_b={"map_id": "B"},
    )
    probe("contradictory_sidecar", base, "INCOMPARABLE", side_b={"map_id": "PRIVATE_OTHER"})
    probe("malformed_sidecar", base, "ERROR", status=None, side_b="malformed")
    probe(
        "swapped_parent",
        alter(run_id="a"),
        "INCOMPARABLE",
        baseline=alter(run_id="b", parent_baseline_id="a"),
    )
    probe("proper_parent", alter(run_id="b", parent_baseline_id="a"), baseline=alter(run_id="a"))
    probe(
        "mismatched_parent",
        alter(run_id="b", parent_baseline_id="z"),
        "INCOMPARABLE",
        baseline=alter(run_id="a"),
    )
    probe("unknown_policy", base, "INCOMPARABLE", policy=True, approved=None)
    return rows


def time_matches(case):
    import numpy as np
    from evo.core.sync import matching_time_indices

    def stamps(rows):
        values = []
        for row in rows:
            if "timestamp_ns" in row:
                values.append(row["timestamp_ns"] / 1e9)
            elif row.get("timestamp") is not None:
                values.append(row["timestamp"] * (0.001 if row.get("timestamp_unit") == "ms" else 1))
            else:
                return None
        x = np.asarray(values, dtype=np.float64)
        return x - x[0] if x[0] > 1e6 else x

    a, b = stamps(case["baseline"]), stamps(case["candidate"])
    if a is None or b is None:
        return None
    _, matched = matching_time_indices(a, b, max_diff=0.01)
    return {"matches": len(matched), "distinct_matches": len(set(matched))}


def verify(*, browser=False, evo=False, gate=True):
    results = []
    with tempfile.TemporaryDirectory() as temporary:
        for case in contracts():
            if browser and ("side_a" in case or "side_b" in case):
                continue
            directory = Path(temporary) / case["name"]
            directory.mkdir()
            a, b = directory / "base.jsonl", directory / "candidate.jsonl"
            for path, field, corrupt, side in (
                (a, "baseline", "bad_base", "side_a"),
                (b, "candidate", "bad_candidate", "side_b"),
            ):
                text = "".join(json.dumps(row) + "\n" for row in case[field])
                path.write_text(
                    text + ("{bad\n" if case.get(corrupt) else ""), encoding="utf-8", newline="\n"
                )
                if side in case:
                    contents = case[side] if isinstance(case[side], str) else json.dumps(case[side])
                    Path(f"{path}.meta.json").write_text(contents, encoding="utf-8")
            policy = (
                replace(POLICY_PROFILES["iso15066"], glare_speed_mps=0.85) if case.get("policy") else None
            )
            row = {"name": case["name"]}
            try:
                result = diff_reports(audit_file(a), audit_file(b, policy=policy)).to_dict()
            except ValueError:
                if case["expected"] != "ERROR":
                    raise
                result = {"verdict": "ERROR", "comparability": {}}
            observed = result["verdict"], result["comparability"].get("status")
            if observed != (case["expected"], case["status"]) or "PRIVATE_" in json.dumps(result):
                raise AssertionError((case["name"], observed, result["comparability"]))
            row.update(
                verdict=observed[0],
                status=observed[1],
                common=result["comparability"].get("common_gates"),
                clearance=result.get("clearance_delta_m"),
                collision=result.get("collision_delta"),
            )
            if browser:
                row.update(
                    a=a.read_text(encoding="utf-8"), b=b.read_text(encoding="utf-8"), policy=bool(policy)
                )
            if evo:
                row["time_association"] = time_matches(case)
            if gate and not policy:
                stdout, stderr = io.StringIO(), io.StringIO()
                with redirect_stdout(stdout), redirect_stderr(stderr):
                    code = run_cli(
                        [
                            "gate",
                            str(b),
                            "--baseline",
                            str(a),
                            "--min-evaluated",
                            str(case["minimum"]),
                            "--perturb",
                            "wet-floor",
                            "--format",
                            "json",
                        ]
                    )
                verdict = json.loads(stdout.getvalue() or "{}").get("verdict", "ERROR")
                if (
                    code not in (0, 2)
                    or (code == 0) != case["approved"]
                    or (verdict == "RELEASE_APPROVED") != case["approved"]
                    or (verdict == "ERROR") != (case["expected"] == "ERROR")
                ):
                    raise AssertionError((case["name"], code, verdict, stderr.getvalue()))
                row.update(gate=verdict, gate_exit=code)
            results.append(row)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--browser", action="store_true")
    parser.add_argument("--evo", action="store_true")
    options = parser.parse_args()
    print(json.dumps(verify(browser=options.browser, evo=options.evo, gate=not options.browser)))
