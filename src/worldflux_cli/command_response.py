"""Inspect unusual changes to targets on continuous position axes."""

from __future__ import annotations

import math
import statistics
from typing import Any

# Six nominal 30 Hz periods for an initial response. Observe through the
# half-second hold horizon for late reactions. These are screening conventions.
_RESPONSE_S = 0.20
_OBSERVATION_S = 0.50
_EPS_S = 1e-6
_PRIORITY = {"continued": 0, "tracked": 1, "uncertain": 2, "persistent_gap": 3}


def adjacent(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Do not join records across missing actions, even without frame IDs."""
    left, right = a["frame_idx"], b["frame_idx"]
    return b["source_pos"] == a["source_pos"] + 1 and (
        (left is None and right is None)
        or (left is not None and right is not None and right == left + 1)
    )


def _time_links(rows: list[dict[str, Any]], scale: float) -> list[bool]:
    intervals = [0.0]
    for a, b in zip(rows, rows[1:]):
        dt = 0.0
        if adjacent(a, b) and a["ts"] is not None and b["ts"] is not None:
            dt = (b["ts"] - a["ts"]) / scale
        intervals.append(dt)
    positive = [dt for dt in intervals if dt > 0]
    if not positive:
        return [False] * len(rows)
    cadence = statistics.median(positive)
    low = 0.5 * cadence - _EPS_S
    high = min(_OBSERVATION_S, 1.5 * cadence + _EPS_S)
    return [dt > 0 and low <= dt <= high for dt in intervals]


def _events(rows: list[dict[str, Any]], dim: int) -> list[int]:
    steps = [0.0]
    valid_steps = []
    for a, b in zip(rows, rows[1:]):
        step = 0.0
        if adjacent(a, b) and a["valid_a"][dim] and b["valid_a"][dim]:
            step = abs(b["action"][dim] - a["action"][dim])
            valid_steps.append(step)
        steps.append(step)
    if len(valid_steps) < 8 or max(valid_steps) <= 0.25:
        return []
    moving = [x for x in valid_steps if x > 1e-6]
    threshold = max(0.25, 8 * statistics.median(moving if len(moving) >= 8 else valid_steps))
    return [i for i, step in enumerate(steps) if step > threshold]


def _response(
    rows: list[dict[str, Any]],
    links: list[bool],
    scale: float,
    at: int,
    stop: int,
    dim: int,
    *,
    peak: bool,
    after_hold: bool,
) -> dict[str, Any]:
    previous, event = rows[at - 1], rows[at]
    anchor = previous["action"][dim]
    delta = event["action"][dim] - anchor
    report: dict[str, Any] = {
        "status": "uncertain",
        "step_frame": event["frame_idx"] if event["frame_idx"] is not None else event["source_pos"],
        "dim": dim,
        "command_delta": delta,
        "observed_s": None,
        "response_s": None,
        "reached_s": None,
        "samples": 0,
        "corroboration": None,
    }
    if at < 3 or event["state"] is None:
        return report

    def valid(index: int) -> bool:
        row = rows[index]
        return (
            row["ts"] is not None
            and not row["has_nan"]
            and len(row["action"]) == len(event["action"])
            and row["state"] is not None
            and dim < len(row["state"]) == len(event["state"])
        )

    if not all(valid(i) for i in range(at - 3, at + 1)) or not all(links[at - 2 : at + 1]):
        return report

    measured = previous["state"][dim]
    bias = statistics.median(r["action"][dim] - r["state"][dim] for r in rows[at - 3 : at])
    sustained = True
    persistent = False
    for i in range(at, stop):
        if not links[i] or not valid(i):
            break
        row = rows[i]
        elapsed = (row["ts"] - event["ts"]) / scale
        if elapsed > _OBSERVATION_S + _EPS_S:
            break
        if (row["action"][dim] - anchor) / delta < 0.75 and report["reached_s"] is None:
            break  # The target was withdrawn before it was reached.
        report["samples"] += 1
        report["observed_s"] = elapsed
        progress = (row["state"][dim] - measured) / delta
        gap = row["action"][dim] - row["state"][dim]
        residual = (gap - bias) / delta
        if progress >= 0.25 and report["response_s"] is None:
            report["response_s"] = elapsed
        # Continuing the old trajectory can cover the step distance without
        # actually closing the gap to a moving target.
        if progress >= 0.75 and abs(residual) <= 0.75 and report["reached_s"] is None:
            report["reached_s"] = elapsed
        # A return to the measured position is not a second tracking failure.
        sustained = sustained and progress < 0.25 and residual > 0.75 and gap / delta > 0.75
        if sustained and report["samples"] >= 3 and elapsed >= _RESPONSE_S - _EPS_S:
            persistent = True

    if persistent:
        report["status"] = report["corroboration"] = "persistent_gap"
    elif (
        report["samples"] >= 3
        and report["response_s"] is not None
        and report["response_s"] <= _RESPONSE_S + _EPS_S
        and report["reached_s"] is not None
    ):
        report["status"] = "tracked"
        if peak and after_hold and abs((event["state"][dim] - measured) / delta - 1) <= 0.25:
            report["corroboration"] = "state_jump_after_hold"
    elif peak:
        # Only the velocity peak can corroborate an IQR outlier. Require a
        # one-sample pulse and sustained feedback near the old target.
        band = abs(delta) * 0.25
        for pulse in (at - 1, at):
            if pulse + 1 >= len(rows):
                continue
            start = rows[pulse - 1]
            for j in range(pulse, len(rows)):
                if not links[j] or not valid(j):
                    break
                if j > pulse and abs(rows[j]["action"][dim] - start["action"][dim]) > band:
                    break
                if abs(rows[j]["state"][dim] - start["state"][dim]) >= band:
                    break
                elapsed = (rows[j]["ts"] - rows[pulse]["ts"]) / scale
                if elapsed > _OBSERVATION_S + _EPS_S:
                    break
                if j >= pulse + 2 and elapsed >= _RESPONSE_S - _EPS_S:
                    report["corroboration"] = "reversal"
                    return report
    return report


def _continued_steps(
    rows: list[dict[str, Any]],
    links: list[bool],
    scale: float,
    events: list[int],
    dim: int,
) -> set[int]:
    """Confirm short, superseded targets only when the entire move and last step track."""
    confirmed: set[int] = set()
    k = 0
    while k < len(events):
        start = k
        first = events[start]
        k += 1
        if first < 3 or not links[first]:
            continue
        prior = rows[first - 1]
        action = prior["action"][dim]
        delta = rows[first]["action"][dim] - action
        while k < len(events):
            nxt = events[k]
            if not links[nxt]:
                break
            if (rows[nxt]["ts"] - rows[first]["ts"]) / scale > _RESPONSE_S + _EPS_S:
                break
            if (rows[nxt]["action"][dim] - rows[nxt - 1]["action"][dim]) / delta <= 0:
                break
            k += 1
        if k == start + 1 or prior["state"] is None or dim >= len(prior["state"]):
            continue
        last = events[k - 1]
        stop = events[k] if k < len(events) else len(rows)
        final = _response(rows, links, scale, last, stop, dim, peak=False, after_hold=False)
        if final["status"] != "tracked":
            continue
        total = rows[last]["action"][dim] - action
        if total / delta <= 1:
            continue
        reacted = False
        for j in range(first, last + final["samples"]):
            row = rows[j]
            if (
                not links[j]
                or row["has_nan"]
                or row["state"] is None
                or len(row["state"]) != len(prior["state"])
                or len(row["action"]) != len(prior["action"])
            ):
                break
            elapsed = (row["ts"] - rows[first]["ts"]) / scale
            if elapsed > _OBSERVATION_S + _EPS_S or (row["action"][dim] - action) / delta < 0.75:
                break
            movement = row["state"][dim] - prior["state"][dim]
            if elapsed <= _RESPONSE_S + _EPS_S and movement / delta >= 0.25:
                reacted = True
            gap = row["action"][dim] - row["state"][dim]
            if j >= last and reacted and movement / total >= 0.75 and abs(gap / total) <= 0.75:
                confirmed.update(events[start : k - 1])
                break
    return confirmed


def scan_responses(
    rows: list[dict[str, Any]],
    axes: list[int],
    scale: float,
    budget: int,
    *,
    peak_at: int,
    peak_dim: int | None,
    after_hold: bool,
) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any] | None]:
    """Compute medians once per axis. Same-axis event windows never overlap."""
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Response clock scale must be positive and finite.")
    pairs = max(0, len(rows) - 1) * len(axes)
    summary = {
        "axis_count": len(axes),
        "examined_pairs": pairs if pairs <= budget else 0,
        "event_count": 0,
        "observed_samples": 0,
        "tracked": 0,
        "uncertain": 0,
        "persistent_gap": 0,
        "continued": 0,
        "complete": pairs <= budget,
    }
    if not pairs or pairs > budget:
        return summary, None, None
    links = _time_links(rows, scale)
    selected = peak = rank = None
    for axis in axes:
        events = _events(rows, axis)
        continued = _continued_steps(rows, links, scale, events, axis)
        for k, at in enumerate(events):
            stop = events[k + 1] if k + 1 < len(events) else len(rows)
            is_peak = at == peak_at and axis == peak_dim
            result = _response(
                rows, links, scale, at, stop, axis, peak=is_peak, after_hold=after_hold
            )
            if (
                at in continued
                and result["status"] == "uncertain"
                and result["samples"] == stop - at
            ):
                result["status"] = "continued"
                result["corroboration"] = None
            summary["event_count"] += 1
            summary[result["status"]] += 1
            summary["observed_samples"] += result["samples"]
            if is_peak:
                peak = result
            priority = (_PRIORITY[result["status"]], is_peak, -at, -axis)
            if rank is None or priority > rank:
                selected, rank = result, priority
    return summary, selected, peak
