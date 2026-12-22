"""Independent float32 normalization probes for per-episode LeRobot v3 metadata.

Requires NumPy and PyArrow. The fixture writer deliberately computes the
reference in float64 and the sequential reductions with numpy.cumsum.
No images, robot logs, device runtime or network access are required.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
from pathlib import Path
import tempfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from worldflux_cli.cli import build_parser

CASES = {
    "float64": False,
    "cast_at_end": False,
    "round_to_five": False,
    "count_only": False,
    "no_episode_stats": False,
    "drift_without_roundoff": False,
    "sequential": True,
    "action_only": True,
    "state_only": True,
    "fixed_width": True,
    "reversed_metadata": True,
    "single_file": True,
}


def _moments(x: np.ndarray, case: str, key: str) -> dict:
    n = len(x)
    precise = x.astype(np.float64)
    mean, std = precise.mean(axis=0), precise.std(axis=0)
    if case == "cast_at_end":
        mean, std = mean.astype(np.float32), std.astype(np.float32)
    if case == "round_to_five":
        mean, std = np.round(mean, 5), np.round(std, 5)
    if case == "drift_without_roundoff":
        mean += 0.05
        std *= 1.10
    active = CASES[case] and not (
        (case == "action_only" and key != "action")
        or (case == "state_only" and key != "observation.state")
    )
    if active:
        mean = np.cumsum(x, axis=0, dtype=np.float32)[-1] / np.float32(n)
        deviations = (x - mean) ** 2
        std = np.sqrt(np.cumsum(deviations, axis=0, dtype=np.float32)[-1] / np.float32(n))
    data = {"mean": mean, "std": std, "min": x.min(axis=0), "max": x.max(axis=0)}
    return {f"stats/{key}/{k}": v.tolist() for k, v in data.items()} | {f"stats/{key}/count": [n]}


def _write(path: Path, seed: int, case: str) -> None:
    random = np.random.default_rng(seed)
    names = [f"arm_{i}" for i in range(7)]
    fields = {
        k: {"dtype": "float32", "shape": [len(names)], "names": names}
        for k in ("action", "observation.state")
    }
    fields["timestamp"] = {"dtype": "float32", "shape": [1]}
    fields.update(
        {
            k: {"dtype": "int64", "shape": [1]}
            for k in ("index", "frame_index", "episode_index", "task_index")
        }
    )
    data, metadata = [], []
    for episode in range(12):
        n = 131 + (episode % 4) * 37
        phase = random.uniform(-3, 3, len(names))
        t = np.arange(n)[:, None] / 20
        center = np.array([0.22, 0.41, 0.92, -0.98, 0.008, -0.04, 0.39])
        oscillation = 0.07 * np.sin(phase + t) + 0.008 * np.cos(3 * t - phase)
        position = (center + oscillation + random.normal(0, 0.0005, (n, len(names)))).astype(
            np.float32
        )
        actions = (position + 0.002 * np.cos(t + phase)).astype(np.float32)
        f = 0 if case == "single_file" else episode // 4
        record = {
            "episode_index": episode,
            "length": n,
            "dataset_from_index": len(data),
            "dataset_to_index": len(data) + n,
            "data/chunk_index": 0,
            "data/file_index": f,
            "tasks": ["follow a synthetic pose"],
        }
        for key, array in (("action", actions), ("observation.state", position)):
            if case == "count_only":
                record[f"stats/{key}/count"] = [n]
            elif case != "no_episode_stats":
                record.update(_moments(array, case, key))
        for i in range(n):
            data.append(
                {
                    "episode_index": episode,
                    "frame_index": i,
                    "index": len(data),
                    "task_index": 0,
                    "timestamp": i / 20,
                    "action": actions[i].tolist(),
                    "observation.state": position[i].tolist(),
                }
            )
        metadata.append(record)
    info = {
        "codebase_version": "v3.0",
        "fps": 20,
        "features": fields,
        "total_frames": len(data),
        "total_episodes": len(metadata),
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
    }
    for name in ("meta/episodes/chunk-000", "data/chunk-000"):
        (path / name).mkdir(parents=True)
    (path / "meta/info.json").write_text(json.dumps(info), encoding="utf-8")
    pq.write_table(
        pa.Table.from_pylist([{"task_index": 0, "task": "follow a synthetic pose"}]),
        path / "meta/tasks.parquet",
    )
    k = 1 if case == "single_file" else 3
    for f in range(k):
        rows = data if k == 1 else [r for r in data if r["episode_index"] // 4 == f]
        table = pa.Table.from_pylist(rows)
        for key in ("action", "observation.state"):
            dtype = pa.list_(pa.float32(), 7 if case == "fixed_width" else -1)
            table = table.set_column(
                table.schema.get_field_index(key), key, pa.array([r[key] for r in rows], type=dtype)
            )
        pq.write_table(
            table,
            path / f"data/chunk-000/file-{f:03d}.parquet",
            row_group_size=29,
            compression="zstd",
        )
    if case == "reversed_metadata":
        metadata.reverse()
    for chunk in range(2):
        table = pa.Table.from_pylist(metadata[chunk * 6 : (chunk + 1) * 6])
        if case == "fixed_width":
            for name in table.column_names:
                if name.startswith("stats/") and not name.endswith("/count"):
                    dtype = pa.list_(pa.float32(), 7)
                    table = table.set_column(
                        table.schema.get_field_index(name), name, table[name].cast(dtype)
                    )
        pq.write_table(
            table, path / f"meta/episodes/chunk-000/file-{chunk:03d}.parquet", row_group_size=3
        )


def run(seed: int, cases=CASES):
    parser = build_parser()
    output = []
    for kind in cases:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "dataset"
            _write(root, seed, kind)
            args = parser.parse_args(["curate", str(root), "--json", "--no-video"])
            result = io.StringIO()
            with contextlib.redirect_stdout(result):
                code = args.func(args)
            report = json.loads(result.getvalue())
            findings = report["dataset_checks"]["findings"]
            evidence = [
                f
                for f in findings
                if f["metrics"].get("subtype") == "float32_provenance" and f["severity"] != "INFO"
            ]
            output.append(
                {
                    "seed": seed,
                    "kind": kind,
                    "expected": CASES[kind],
                    "observed": bool(evidence),
                    "verdict": report["verdict"],
                    "exit": code,
                    "signals": [f["metrics"].get("subtype", f["code"]) for f in findings],
                    "quarantine": len(report["quarantine_episode_indices"]),
                }
            )
    return output


def expected_signal(case: str) -> list[str]:
    if CASES[case]:
        return ["float32_provenance"]
    if case == "drift_without_roundoff":
        return ["episode_moment_drift"]
    return []


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seed-base", type=int, default=24112, help="first of six seeds, incremented by 101"
    )
    args = parser.parse_args()
    seeds = [args.seed_base + 101 * i for i in range(6)]
    rows = [sample for seed in seeds for sample in run(seed)]
    wrong = []
    for row in rows:
        signals = expected_signal(row["kind"])
        if (
            row["expected"] != row["observed"]
            or row["signals"] != signals
            or row["verdict"] != ("REVIEW" if signals else "PASS")
            or row["exit"] != 0
            or row["quarantine"] != 0
        ):
            wrong.append(row)
    print(
        json.dumps(
            {
                "seeds": seeds,
                "total": len(rows),
                "matched": len(rows) - len(wrong),
                "expected_sequential": sum(r["expected"] for r in rows),
                "observed_sequential": sum(r["observed"] for r in rows),
                "observed_drift": sum("episode_moment_drift" in r["signals"] for r in rows),
                "passed": sum(r["verdict"] == "PASS" for r in rows),
                "quarantines": sum(r["quarantine"] for r in rows),
                "mismatches": wrong,
            },
            indent=2,
        )
    )
    return int(bool(wrong))


if __name__ == "__main__":
    raise SystemExit(main())
