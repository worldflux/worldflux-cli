"""Offline smoke experiment on two LeRobot v3 writers and fixed, unseen seeds.

Run in a disposable Python environment with the checkout and kinema==0.2.1
installed. The independent writer uses PyArrow. Video fixtures are placeholders
for reference tests, so FFmpeg decoding is explicitly disabled.
"""

from __future__ import annotations

import argparse
import contextlib
from collections import Counter
import io
import json
import math
from pathlib import Path
import random
import tempfile

from kinema.fixtures.synth import KNOWN_DEFECTS, make_dataset
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from worldflux_cli.cli import build_parser

KINEMA_CONTROLS = ["clean", "clean-camera", "clean-delta", "clean-velocity", "clean-action-only"]

ARROW_CASES = [
    "valid_clean",
    "valid_pause",
    "pause_then_jump",
    "valid_locked",
    "valid_delta",
    "valid_velocity",
    "valid_variation",
    "valid_camera",
    "valid_fps_limit",
    "stale_pointer",
    "absent_camera",
    "bad_span",
    "bad_shape",
    "ragged",
    "nan",
    "dropped",
    "duplicate_clock",
    "jitter",
    "frozen_command",
    "frozen_sensor",
    "calibration",
    "saturation",
    "bad_stats",
    "short",
    "spike",
    "mixed",
]


def write_dataset(ds: Path, kind: str, seed: int) -> None:
    """Write interleaved controls and single or combined faults with PyArrow."""
    rng = random.Random(seed)
    has_camera = kind in ("valid_camera", "absent_camera", "bad_span")
    names = ["shoulder", "elbow", "wrist", "pitch", "roll", "gripper"]
    action_names = list(names) + (["base.velocity"] if kind == "valid_velocity" else [])
    frame_groups = [[], []]
    em = []
    all_frames = []
    for ep in range(8):
        phase = 2 * math.pi * rng.random()
        n = 64 if not (kind == "short" and ep == 3) else 8
        states = []
        for i in range(n + 1):
            t = i
            if (
                ep == 3
                and kind in ("valid_pause", "valid_velocity")
                and i >= 16
                and i < (31 if kind == "valid_pause" else 66)
            ):
                t = 16
            if ep == 3 and kind == "valid_pause" and i >= 31:
                t = i - 15
            if ep == 3 and kind == "pause_then_jump" and 16 <= i < 31:
                t = 16
            state = [
                (1 + 0.2 * (ep == 3 and kind == "valid_variation"))
                * (
                    0.24 * math.sin(0.14 * t + phase + 0.9 * d)
                    + 0.03 * math.cos(0.1 * t + 0.31 * d)
                )
                for d in range(5)
            ]
            if kind == "valid_locked":
                state[2] = 0.0
            state.append(1.0 if t >= 11 else 0.0)
            states.append(state)
        n0 = len(all_frames)
        for i in range(n):
            s = list(states[i])
            if kind == "valid_delta":
                a = [b - c for b, c in zip(states[i + 1], s)]
            else:
                a = list(s)
            if kind == "valid_velocity":
                a.append(0.9 if ep == 3 and i >= 16 else 0.0)
            active = ep == 3
            if active and kind in ("dropped", "mixed") and i == 19:
                continue
            if active and kind in ("frozen_command", "mixed"):
                a[2] = 0.05
            if active and kind == "frozen_sensor":
                s[1] = 0.05
            if active and kind in ("nan", "mixed") and i == 21:
                a[1] = float("nan")
            if active and kind == "ragged" and i == 21:
                a = a[:-1]
                s = s[:-1]
            if kind in ("calibration", "mixed"):
                a[4] += 0.22
            if kind == "saturation":
                a[1] = min(0.19, a[1])
            if active and kind == "spike" and i == 34:
                a[2] += 1.9
            ts = i / (22 if kind == "valid_fps_limit" else 20)
            if active and kind == "jitter":
                ts += 0.015 * (i % 2)
            if active and kind in ("duplicate_clock", "mixed") and i == 43:
                ts = (i - 1) / 20
            row = {
                "episode_index": ep,
                "frame_index": i,
                "index": len(all_frames),
                "timestamp": ts,
                "task_index": 0,
                "action": a,
                "observation.state": s,
            }
            frame_groups[ep // 4].append(row)
            all_frames.append(row)
        meta = {
            "episode_index": ep,
            "length": n,
            "data/chunk_index": 0,
            "data/file_index": (0 if ep == 4 and kind in ("stale_pointer", "mixed") else ep // 4),
            "dataset_from_index": n0,
            "dataset_to_index": len(all_frames),
            "tasks": ["move the arm to the marked target"],
        }
        if has_camera:
            prefix = "videos/observation.images.top/"
            meta.update(
                {
                    prefix + "chunk_index": 0,
                    prefix + "file_index": ep // 4,
                    prefix + "from_timestamp": (ep % 4) * 3.2,
                    prefix + "to_timestamp": (ep % 4 + 1) * 3.2
                    + (1 if kind == "bad_span" and ep == 5 else 0),
                }
            )
        em.append(meta)
    ds.mkdir()

    def out(path, rows):
        p = ds / path
        p.parent.mkdir(exist_ok=True, parents=True)
        pq.write_table(pa.Table.from_pylist(rows), p, row_group_size=33)

    for fi, g in enumerate(frame_groups):
        out(f"data/chunk-000/file-{fi:03d}.parquet", g)
    out("meta/episodes/chunk-000/file-000.parquet", em)
    out("meta/tasks.parquet", [{"task_index": 0, "task": "move the arm to the marked target"}])
    features = {
        "action": {
            "dtype": "float64",
            "shape": [len(action_names) - (1 if kind == "bad_shape" else 0)],
            "names": action_names,
        },
        "observation.state": {"dtype": "float64", "shape": [len(names)], "names": names},
    }
    features.update(
        {
            key: {"dtype": "int64", "shape": [1]}
            for key in ["episode_index", "frame_index", "task_index", "index"]
        }
    )
    features["timestamp"] = {"dtype": "float64", "shape": [1]}
    info = {
        "features": features,
        "fps": 20,
        "codebase_version": "v3.0",
        "total_frames": len(all_frames),
        "total_episodes": 8,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
    }
    if has_camera:
        features["observation.images.top"] = {"dtype": "video", "shape": [64, 64, 3]}
        info["video_path"] = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
        for fno in range(2):
            p = ds / f"videos/observation.images.top/chunk-000/file-{fno:03d}.mp4"
            if not (kind == "absent_camera" and fno == 1):
                p.parent.mkdir(parents=True, exist_ok=True)
                p.touch()
    (ds / "meta/info.json").write_text(json.dumps(info), encoding="utf8")
    stats = {}
    for key in ("action", "observation.state"):
        ar = np.array([r[key] for r in all_frames if len(r[key]) == len(all_frames[0][key])])
        stats[key] = {
            f: getattr(np, "nan" + f)(ar, axis=0).tolist() for f in ("min", "max", "mean", "std")
        }
        stats[key]["count"] = [len(ar)]
    if kind in ("bad_stats", "mixed"):
        stats["action"]["mean"][0] += 0.25
        stats["observation.state"]["std"][4] *= 1.4
    (ds / "meta/stats.json").write_text(json.dumps(stats), encoding="utf8")


def evidence(report: dict) -> set[str]:
    checks = report["dataset_checks"]
    signals = {f["metrics"].get("subtype") for f in checks["findings"] if f["severity"] != "INFO"}
    signals.update(checks["episode_layout"]["issues"])
    for episode in report["episodes"]:
        signals.update(episode["reasons"])
    if report["saturated_action_dims"]:
        signals.add("saturation")
    if report["zero_variance_state_dims"]:
        signals.add("constant_state")
    return signals - {None}


# The oracle names the expected evidence, not just a nonzero exit code.
TARGETS = {
    "stats-drift": {"normalization_moment_drift"},
    "constant-dim-f32-stats": {"constant_state"},
    "f32-naive-episode-stats": {"float32_provenance"},
    "timestamp-grid": {"non_monotonic_timestamps", "timestamp_grid"},
    "dropped-frames": {"frame_drop_gap", "episode_length_mismatch"},
    "calibration-drift": {"systematic_position_offset"},
    "idle-segments": {"excessive_hesitation"},
    "stuck-actuator": {"constant_paired_signal"},
    "action-saturation": {"saturation"},
    "nan": {"nan_inf_values"},
    "duplicates": {"near_duplicate_episode"},
    "outlier-episodes": {"duration_outlier"},
    "deployment": {"too_short_for_chunk"},
    "stale-file-pointer": {"data_pointer_mismatch"},
    "missing-video-file": {"missing_video_shard"},
    "pause_then_jump": {"peak_velocity_outlier"},
    "stale_pointer": {"data_pointer_mismatch"},
    "absent_camera": {"missing_video_shard"},
    "bad_span": {"overlapping_video_intervals"},
    "bad_shape": {"shape_mismatch"},
    "ragged": {"shape_mismatch"},
    "dropped": {"frame_drop_gap", "episode_length_mismatch"},
    "duplicate_clock": {"non_monotonic_timestamps"},
    "jitter": {"timestamp_grid"},
    "frozen_command": {"constant_paired_signal"},
    "frozen_sensor": {"constant_paired_signal"},
    "calibration": {"systematic_position_offset"},
    "saturation": {"saturation"},
    "bad_stats": {"normalization_moment_drift"},
    "short": {"too_short_for_chunk"},
    "spike": {"peak_velocity_outlier"},
    "mixed": {
        "data_pointer_mismatch",
        "frame_drop_gap",
        "nan_inf_values",
        "non_monotonic_timestamps",
        "systematic_position_offset",
        "constant_paired_signal",
        "normalization_moment_drift",
    },
}


def generate(ds: Path, name: str, seed: int, writer: str):
    if writer == "arrow":
        write_dataset(ds, name, seed)
    else:
        make_dataset(
            ds,
            episodes=12,
            seed=seed,
            shards=3,
            defects=[name] if name in KNOWN_DEFECTS else [],
            velocity_dim=name == "clean-velocity",
            with_state=name != "clean-action-only",
            action_mode="delta" if name == "clean-delta" else "position",
            cameras=["observation.images.front", "observation.images.wrist"]
            if name in ("clean-camera", "missing-video-file")
            else [],
        )


def run(cohort: int):
    parser = build_parser()
    # Seed source is the frozen implementation commit, not a search over scores.
    rng = random.Random(0xB768DD6)
    for _ in range(10 * cohort):
        rng.getrandbits(31)
    seeds = [rng.getrandbits(31) for _ in range(10)]
    results = {"cohort": cohort, "seeds": seeds, "writers": {}}
    for writer, names in [
        ("kinema", KINEMA_CONTROLS + list(KNOWN_DEFECTS)),
        ("arrow", ARROW_CASES),
    ]:
        totals = Counter()
        misses = []
        for seed in seeds:
            for name in names:
                with tempfile.TemporaryDirectory() as temp:
                    dataset = Path(temp) / "dataset"
                    generate(dataset, name, seed, writer)
                    argv = ["curate", str(dataset), "--json", "--fail-on-issues", "--no-video"]
                    # A 30-frame episode is short for a 32-step policy, but valid for 16.
                    if name == "deployment":
                        argv.extend(["--chunk-size", "32"])
                    output = io.StringIO()
                    args = parser.parse_args(argv)
                    with contextlib.redirect_stdout(output):
                        rc = args.func(args)
                    report = json.loads(output.getvalue())
                if name.startswith(("valid_", "clean")):
                    totals["controls"] += 1
                    totals["blocked_controls"] += int(rc != 0)
                    totals["reviewed_controls"] += int(report["verdict"] == "REVIEW")
                    if rc or report["verdict"] != "PASS" or report["quarantine_episode_indices"]:
                        misses.append(
                            {
                                "seed": seed,
                                "case": name,
                                "verdict": report["verdict"],
                                "quarantined": report["quarantine_episode_indices"],
                                "observed": sorted(evidence(report)),
                                "saturated": report["saturated_action_dims"],
                            }
                        )
                else:
                    totals["injections"] += 1
                    observed = evidence(report)
                    missing = TARGETS[name] - observed
                    # A true duplicate is still localized if a simultaneous
                    # order-correlation warning supplied the aggregate subtype.
                    if name == "duplicates" and any(
                        f["metrics"].get("near_duplicate_pair_count", 0) > 0
                        and f["severity"] == "WARN"
                        for f in report["dataset_checks"]["findings"]
                    ):
                        missing.discard("near_duplicate_episode")
                    if missing:
                        misses.append(
                            {
                                "seed": seed,
                                "case": name,
                                "missing": sorted(missing),
                                "observed": sorted(observed),
                                "verdict": report["verdict"],
                            }
                        )
                    else:
                        totals["matched_injections"] += 1
        results["writers"][writer] = {"totals": dict(totals), "exceptions": misses}
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    options = argparse.ArgumentParser(description=__doc__)
    options.add_argument("--cohort", type=int, choices=(0, 1), default=0)
    run(options.parse_args().cohort)
