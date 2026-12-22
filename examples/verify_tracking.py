"""Compare position tracking screens on controls with known feedback dynamics.

Run from an installation with NumPy and SciPy. No robot, GPU or network is used.
The labels describe generated responses to a step, never hardware safety.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math

import numpy as np
from scipy.signal import correlate, correlation_lags

from worldflux_cli.curation import curate_frames


GROUPS = {
    "responding": ("instant", "transport", "first_order", "damped", "second_goal"),
    "unresponsive": ("stuck", "wrong_direction", "late", "partial"),
    "ambiguous": ("truncated", "missing_feedback", "withdrawn"),
}
RATES = (10, 20, 30, 50, 100)


def trajectory(seed: int, fps: int, kind: str) -> list[dict]:
    rng = np.random.default_rng(seed)
    phase = rng.uniform(-np.pi, np.pi)
    offset = rng.uniform(-0.6, 0.6)
    amplitude = rng.uniform(0.8, 2.5) * rng.choice([-1.0, 1.0])
    tau = rng.uniform(0.06, 0.13)
    dt = 1 / fps
    onset = 2 * fps + round(fps * rng.uniform(0.0, 0.3))
    step = np.arange(4 * fps + 1) - onset
    since = step * dt
    post = np.maximum(since, 0)
    command = (step >= 0).astype(float)
    if kind == "second_goal":
        command += 0.55 * (since >= 0.1)
    elif kind == "withdrawn":
        command = (step == 0).astype(float)
    feedback = command.copy()
    if kind == "transport":
        feedback = (since >= 0.095).astype(float)
    elif kind in ("first_order", "second_goal"):
        feedback = 1.0 - np.exp(-post / tau)
        if kind == "second_goal":
            feedback += 0.55 * (1.0 - np.exp(-np.maximum(0, since - 0.1) / tau))
    elif kind == "damped":
        z = post / tau
        feedback = 1 - (1 + z) * np.exp(-z)
    elif kind == "late":
        feedback = (since >= 0.55).astype(float)
    elif kind == "partial":
        feedback *= 0.12
    elif kind == "wrong_direction":
        feedback *= -0.55
    elif kind in ("stuck", "truncated", "missing_feedback", "withdrawn"):
        feedback *= 0
    base = offset + 0.11 * since + 0.018 * np.sin(2 * since + phase)
    measured = base + amplitude * feedback + rng.normal(0, 0.0007, len(step))
    frames = []
    for i, (s, t) in enumerate(zip(step, since)):
        if kind == "truncated" and s > 1:
            break
        row = {
            "episode_index": 0,
            "frame_index": i,
            "timestamp": i / fps,
            "action": [float(base[i] + amplitude * command[i])],
        }
        if not (kind == "missing_feedback" and 0 <= t < 0.7):
            row["observation.state"] = [float(measured[i])]
        frames.append(row)
    return frames


def perturb(rows: list[dict], prior_step: str, jitter: bool) -> None:
    """Precede the focus step with a larger, correctly followed command."""
    fps = 1 / rows[1]["timestamp"]
    for row in rows:
        t = row["timestamp"]
        shift = 3.0 * (t >= 1.0) + 0.07 * t
        for name in ("action", "observation.state"):
            if name not in row:
                continue
            if prior_step == "same":
                row[name][0] += shift
            elif prior_step == "other":
                row[name].append(shift)
        if jitter:
            row["timestamp"] += 0.1 / fps * math.sin(1.45 * t * fps)


def compare(rows: list[dict]) -> dict[str, str]:
    episode = curate_frames(rows, file_name="step.jsonl", action_space="absolute")["episodes"][0]
    out = {
        "curate": "block"
        if episode["quarantined"]
        else ("review" if episode["review_reasons"] else "pass")
    }
    severity = ("pass", "review", "block")
    for d in range(len(rows[0]["action"])):
        for name, verdict in bands(rows, d).items():
            out[name] = max(out.get(name, "pass"), verdict, key=severity.index)
    return out


def bands(rows: list[dict], dim: int) -> dict[str, str]:
    action = np.array([row["action"][dim] for row in rows])
    state = np.array(
        [row["observation.state"][dim] if "observation.state" in row else np.nan for row in rows]
    )
    t = np.array([row["timestamp"] for row in rows])
    onset = np.argmax(np.abs(np.diff(action))) + 1
    if not np.isfinite(state).all() or t[-1] - t[onset] < 0.2 - 1e-9:
        return {
            "instant_band": "review",
            "lag_band": "review",
            "dwell_band": "review",
            "long_dwell": "review",
        }

    def decision(fault: bool) -> str:
        return "block" if fault else "pass"

    # Four engineering comparators, not controllers or vendor tools.
    out = {}
    error = np.abs(state - action) > 0.25
    out["instant_band"] = decision(error.any())
    bad = np.flatnonzero(error)
    groups = np.split(bad, np.flatnonzero(np.diff(bad) != 1) + 1)
    out["dwell_band"] = decision(
        any(len(group) and t[group[-1]] - t[group[0]] >= 0.2 - 1e-9 for group in groups)
    )
    out["long_dwell"] = decision(
        any(len(group) and t[group[-1]] - t[group[0]] >= 0.4 - 1e-9 for group in groups)
    )
    dx, dy = np.diff(action), np.diff(state)
    lags = correlation_lags(len(dy), len(dx))
    candidates = (lags >= 0) & (lags * t[1] <= 0.15 + 1e-9)
    shift = int(lags[candidates][np.argmax(correlate(dy, dx)[candidates])])
    out["lag_band"] = decision((np.abs(state[shift:] - action[: len(action) - shift]) > 0.25).any())
    return out


def evaluate(seed: int, repeats: int, prior_step: str, jitter: bool) -> dict:
    scores = defaultdict(lambda: defaultdict(Counter))
    breakdown = defaultdict(lambda: defaultdict(Counter))
    by_rate = defaultdict(lambda: defaultdict(lambda: defaultdict(Counter)))
    for group, kinds in GROUPS.items():
        for kind in kinds:
            for fps in RATES:
                for i in range(repeats):
                    frames = trajectory(seed + i, fps, kind)
                    perturb(frames, prior_step, jitter)
                    row = compare(frames)
                    for name, result in row.items():
                        scores[name][group][result] += 1
                        breakdown[name][kind][result] += 1
                        by_rate[name][fps][group][result] += 1
    return {
        "seed": seed,
        "draws": repeats,
        "rates": RATES,
        "scores": scores,
        "by_response": breakdown,
        "by_rate": by_rate,
        "prior_step": prior_step,
        "jitter": jitter,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=711403)
    parser.add_argument("--draws", type=int, default=12)
    parser.add_argument("--prior-step", choices=("none", "same", "other"), default="none")
    parser.add_argument(
        "--jitter", action="store_true", help="perturb timestamps by up to 10% of a period"
    )
    args = parser.parse_args()
    if not 1 <= args.draws <= 1000:
        parser.error("--draws must be between 1 and 1000")
    print(json.dumps(evaluate(args.seed, args.draws, args.prior_step, args.jitter), indent=2))


if __name__ == "__main__":
    main()
