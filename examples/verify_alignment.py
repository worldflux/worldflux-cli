"""Optional CPU comparison with pandas.merge_asof and exhaustive ordered matching.

Run with Python 3.12, this package and pandas==3.1.2 in an isolated environment.
Pandas answers a nearest-neighbor question. The RT05 contract additionally
requires distinct right-side samples. This example quantifies that difference.
"""
from __future__ import annotations

import itertools
import json
import random
import time
import tracemalloc

import pandas as pd

from worldflux_cli.runtime_alignment import ordered_pairs


def exhaustive(a: list[int], b: list[int], tolerance: int):
    """Independent oracle over all pairs of equal-length ordered subsequences."""
    for size in range(min(len(a), len(b)), -1, -1):
        plans = []
        for left in itertools.combinations(range(len(a)), size):
            for right in itertools.combinations(range(len(b)), size):
                plan = [(i, j, abs(a[i] - b[j])) for i, j in zip(left, right)]
                if all(skew <= tolerance for _, _, skew in plan):
                    plans.append(plan)
        if plans:
            return min(plans, key=lambda p: [(delta, i, j) for i, j, delta in reversed(p)])


def compare(a: list[int], b: list[int], tolerance: int) -> dict:
    left = pd.DataFrame({"time": a, "whole": range(len(a))})
    right = pd.DataFrame({"time": b, "subsystem": range(len(b))})
    nearest = pd.merge_asof(left, right, on="time", direction="nearest", tolerance=tolerance)
    nearest_pairs = [(int(i), int(j)) for i, j in nearest[["whole", "subsystem"]].dropna().values]
    observed = ordered_pairs([(t, i) for i, t in enumerate(a)], [(t, i) for i, t in enumerate(b)], tolerance)
    expected = exhaustive(a, b, tolerance)
    if observed != expected:
        raise AssertionError((a, b, tolerance, expected, observed))
    return {
        "whole_ms": a, "subsystem_ms": b, "tolerance_ms": tolerance,
        "pandas_nearest": nearest_pairs, "ordered_pairs": [(i, j) for i, j, _ in observed],
        "skew_ms": [delta for _, _, delta in observed],
    }


def main() -> None:
    controls = {
        "same_rate": ([0, 10, 20], [0, 10, 20]),
        "slow_sensor": ([0, 10, 20, 30], [20]),
        "two_slow_samples": ([0, 10, 20, 30], [10, 30]),
        "overlap": ([0, 40], [35, 80]),
        "repeated": ([10, 10], [10, 10]),
        "boundary": ([0, 200], [50, 251]),
    }
    results = {case: compare(a, b, 50) for case, (a, b) in controls.items()}

    seed, trials = 26699121, 3000
    rng = random.Random(seed)
    for _ in range(trials):
        a = sorted(rng.randrange(20) for _ in range(rng.randrange(9)))
        b = sorted(rng.randrange(20) for _ in range(rng.randrange(9)))
        tolerance = rng.randrange(11)
        expected = exhaustive(a, b, tolerance)
        actual = ordered_pairs([(t, i) for i, t in enumerate(a)], [(t, i) for i, t in enumerate(b)], tolerance)
        if actual != expected:
            raise AssertionError((a, b, tolerance, expected, actual))

    # Both streams reference the same prebuilt grid. Peak includes grid,
    # sweep scratch space and complete output, excluding decoding and pandas.
    tracemalloc.start()
    grid = [(0, i) for i in range(100_000)]
    start = time.perf_counter()
    dense = ordered_pairs(grid, grid, 50)
    elapsed = time.perf_counter() - start
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    if len(dense) != len(grid) or any((i, i, 0) != pair for i, pair in enumerate(dense)):
        raise AssertionError("Dense duplicates did not retain stable source order")
    print(json.dumps({
        "pandas": pd.__version__, "examples": results, "seed": seed, "exhaustive_trials_passed": trials,
        "duplicate_timestamps_per_stream": len(grid), "elapsed_seconds": elapsed, "peak_python_bytes": peak,
    }, indent=2))


if __name__ == "__main__":
    main()
