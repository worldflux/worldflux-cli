"""Action-chunking boundary discontinuity, inference latency stall, and RTC escalation auditor."""

from __future__ import annotations

from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import json
import math
import statistics
from typing import Any

from .comparison import CLOCK_DIVISORS, timestamp


def _is_finite_num(val: Any) -> bool:
    if type(val) not in (int, float):
        return False
    try:
        return math.isfinite(val)
    except OverflowError:
        return False


def _round_hu(value: float, ndigits: int) -> float:
    num = float(value) if math.isfinite(float(value)) else 0.0
    if abs(num) >= 1e20:
        return round(num, max(0, ndigits))
    q = Decimal(10) ** (-ndigits)
    res = float(Decimal(f"{num:.15g}").quantize(q, rounding=ROUND_HALF_UP))
    return 0.0 if res == 0.0 else res


def _json_num(value: float, ndigits: int = 4) -> int | float:
    r = _round_hu(value, ndigits)
    return int(r) if float(r).is_integer() else r


def _detect_timestamp_scale(timestamps: list[float | None], episodes: list[int]) -> float:
    valid = [t for t in timestamps if t is not None]
    if not valid:
        return 1.0
    max_abs = max(abs(t) for t in valid)
    if max_abs > 1e16:
        return 1e9
    if max_abs > 1e13:
        return 1e6
    if max_abs > 1e11:
        return 1e3
    pos_deltas = [
        timestamps[i] - timestamps[i - 1]
        for i in range(1, len(timestamps))
        if episodes[i] == episodes[i - 1]
        and timestamps[i - 1] is not None
        and timestamps[i] is not None
        and timestamps[i] > timestamps[i - 1]
    ]
    if pos_deltas:
        med_dt = statistics.median(pos_deltas)
        if med_dt >= 1e6:
            return 1e9
        if med_dt >= 5e3:
            return 1e6
        if med_dt >= 5.0:
            return 1e3
    return 1.0


def _nearest_quantile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(math.floor(q * (len(s) - 1)))))
    return s[idx]


def _index(value: Any) -> bool:
    return _is_finite_num(value) and 0 <= value <= (1 << 53) - 1 and int(value) == value


def _vector(value: Any) -> list[float] | None:
    if not isinstance(value, list) or not value or not all(map(_is_finite_num, value)):
        return None
    return [float(v) for v in value]


VALID_CONTROL_HZ_SOURCES: frozenset[str] = frozenset({"default", "cli", "lerobot_meta_fps"})


def audit_action_chunks(
    frames: list[dict[str, Any]],
    *,
    file_name: str,
    input_raw_sha256: str = "",
    chunk_size: int = 16,
    control_hz: float = 30.0,
    control_hz_source: str = "default",
    metadata_sha256: str = "",
    container_clock_regressions: int = 0,
    max_inference_ms: float | None = None,
    max_gap_ms: float | None = None,
    boundary_spike_ratio: float = 2.5,
    max_stale_repeat: int = 3,
) -> dict[str, Any]:
    """Inspect action boundaries, recording intervals and measured inference independently."""
    for label, count in (("chunk_size", chunk_size), ("max_stale_repeat", max_stale_repeat)):
        if type(count) is not int or count < 1 or count > (1 << 53) - 1:
            raise ValueError(f"{label} must be a positive integer.")
    if control_hz_source not in VALID_CONTROL_HZ_SOURCES:
        raise ValueError(
            f"Invalid control_hz_source {control_hz_source!r}. Expected one of {sorted(VALID_CONTROL_HZ_SOURCES)}."
        )
    if type(container_clock_regressions) is not int or container_clock_regressions < 0:
        raise ValueError("container_clock_regressions must be a non-negative integer.")
    for label, value in (
        ("control_hz", control_hz),
        ("boundary_spike_ratio", boundary_spike_ratio),
    ):
        if not _is_finite_num(value) or value <= 0:
            raise ValueError(f"{label} must be positive and finite.")
    default_gap_ms = 1500.0 / control_hz
    # Uniformly cap default inference deadline at min(50 ms, 1.5x period) across all control_hz sources (M3).
    default_inf_ms = min(50.0, default_gap_ms)
    inference_limit = default_inf_ms if max_inference_ms is None else max_inference_ms
    gap_limit = default_gap_ms if max_gap_ms is None else max_gap_ms
    for label, limit in (("max_inference_ms", inference_limit), ("max_gap_ms", gap_limit)):
        if not _is_finite_num(limit) or limit <= 0:
            raise ValueError(f"{label} must be positive and finite.")

    issue_counts: Counter[str] = Counter()
    issues: list[dict[str, Any]] = []

    def issue(where: dict[str, int], reason: str) -> None:
        issue_counts[reason] += 1
        if len(issues) < 20:
            issues.append({**where, "reason": reason})

    if container_clock_regressions > 0:
        issue_counts["channel_clock_regression"] += container_clock_regressions
        for _ in range(min(container_clock_regressions, 20)):
            if len(issues) < 20:
                issues.append(
                    {
                        "episode_index": 0,
                        "step": 0,
                        "frame_index_in_audit": 0,
                        "reason": "channel_clock_regression",
                    }
                )

    present = any(isinstance(fr.get("action"), list) and fr["action"] for fr in frames)
    groups: dict[int, list[dict[str, Any]]] = {}
    widths: Counter[int] = Counter()
    for row_index, fr in enumerate(frames if present else []):
        ep_raw = fr.get("episode_index", 0)
        ep = int(ep_raw) if _index(ep_raw) else 0
        rows = groups.setdefault(ep, [])
        fi = fr.get("frame_index")
        index = int(fi) if _index(fi) else None
        where = {
            "episode_index": ep,
            "step": index if index is not None else len(rows),
            "frame_index_in_audit": row_index,
        }
        action = _vector(fr.get("action"))
        if action is None:
            issue(where, "invalid_action" if fr.get("action") is not None else "missing_action")
        if not _index(ep_raw) or (fi is not None and index is None):
            issue(where, "invalid_episode_or_frame_index")
            action = None
        if action is not None:
            widths[len(action)] += 1
        state = _vector(fr.get("observation.state"))
        if state is None and fr.get("observation.state") is not None:
            issue(where, "invalid_state")
        chunk = fr.get("chunk_state") if isinstance(fr.get("chunk_state"), dict) else {}
        cid = fr.get("chunk_id", chunk.get("chunk_id"))
        if cid is not None and not (_index(cid) or (isinstance(cid, str) and cid)):
            issue(where, "invalid_chunk_id")
            cid = None
        ts, unit = timestamp(fr)
        clock = unit
        if unit == "invalid":
            issue(where, "invalid_timestamp")
        elif unit == "ns":
            clock = "timestamp_ns" if fr.get("timestamp_ns") is not None else "log_time_ns"
            if isinstance(ts, float) and (not ts.is_integer() or abs(ts) > (1 << 53) - 1):
                issue(where, "invalid_timestamp_precision")
                ts = None
            elif ts is not None:
                ts = int(ts)
        latency = next(
            (
                v
                for v in (fr.get("inference_ms"), fr.get("latency_ms"), chunk.get("inference_ms"))
                if v is not None
            ),
            None,
        )
        if latency is not None and (not _is_finite_num(latency) or latency < 0):
            issue(where, "invalid_inference_ms")
            latency = None
        rows.append(
            {
                "where": where,
                "index": index,
                "ts": ts,
                "clock": clock,
                "divisor": CLOCK_DIVISORS.get(unit),
                "action": action,
                "state": state,
                "id": cid,
                "ms": latency,
            }
        )

    width = widths.most_common(1)[0][0] if widths else 0
    timestamps, episode_ids = [], []
    final_values: set[float] = set()
    for ep, rows in groups.items():
        for row in rows:
            timestamps.append(None if row["divisor"] else row["ts"])
            episode_ids.append(ep)
            action = row["action"]
            if action is not None and len(action) != width:
                issue(row["where"], "action_width_changed")
                row["action"] = None
            elif action is not None and len(final_values) <= 3:
                final_values.add(action[-1])
    # Only infer a binary terminal gripper. A step on an arm coordinate must
    # not disappear simply because that coordinate took two distinct values.
    gripper = width >= 6 and len(final_values) >= 2 and final_values <= {-1.0, 0.0, 1.0}
    dims = range(width - int(gripper))
    scale = _detect_timestamp_scale(timestamps, episode_ids)
    interior: list[float] = []
    boundaries: list[dict[str, Any]] = []
    intervals: list[float] = []
    overruns: list[dict[str, Any]] = []
    stale_windows: list[dict[str, Any]] = []
    stalls = observations = timed_pairs = transitions = explicit_pairs = triggers = 0
    inference_count = inference_overruns = frame_gaps = stale_runs = max_stale = 0
    maximum_latency = 0.0
    maximum_ns: int | None = None
    gap_limit_ns = int(Decimal(str(gap_limit)) * 1_000_000)
    for ep in sorted(groups):
        rows = groups[ep]
        stale = 0
        stale_distance = 0.0
        stale_duration: float | None = None
        for i, row in enumerate(rows):
            where = row["where"]
            latency = row["ms"]
            if latency is not None:
                inference_count += 1
                maximum_latency = max(maximum_latency, latency)
            slow = latency is not None and latency > inference_limit
            prev = rows[i - 1] if i else None
            adjacent = prev is not None and prev["action"] is not None and row["action"] is not None
            dt = None
            dt_ns = None
            if adjacent and prev["index"] is not None and row["index"] is not None:
                if row["index"] - prev["index"] != 1:
                    issue(where, "frame_index_discontinuity")
                    adjacent = False
            if adjacent and prev["ts"] is not None and row["ts"] is not None and prev["clock"] != row["clock"]:
                issue(where, "timestamp_source_changed")
                adjacent = False
            if adjacent and prev["ts"] is not None and row["ts"] is not None:
                # Subtract integer readings before converting the elapsed interval.
                # Two epoch timestamps one nanosecond apart may have the same float.
                elapsed = row["ts"] - prev["ts"]
                if row["divisor"] == 1_000_000_000:
                    dt_ns = elapsed
                    dt = dt_ns / 1_000_000
                else:
                    dt = elapsed * 1000.0 / (row["divisor"] or scale)
                if not math.isfinite(dt) or dt <= 0:
                    issue(where, "timestamp_not_increasing")
                    adjacent = False
                    dt = dt_ns = None
                else:
                    intervals.append(dt)
                    if dt_ns is not None:
                        maximum_ns = max(maximum_ns or 0, dt_ns)
            gap = (
                dt_ns > gap_limit_ns if dt_ns is not None else
                dt is not None and dt > gap_limit and not math.isclose(dt, gap_limit, rel_tol=1e-10)
            )
            if latency is not None or dt is not None:
                observations += 1
            inference_overruns += int(slow)
            frame_gaps += int(gap)
            if gap or slow:
                # A single frame can overrun both limits. Count that frame once.
                stalls += 1
                if len(overruns) < 15:
                    overruns.append(
                        {
                            **where,
                            "inference_ms": latency,
                            "frame_gap_ms": dt,
                            **({"frame_gap_ns": dt_ns} if dt_ns is not None else {}),
                            "inference_overrun": slow,
                            "frame_gap": gap,
                        }
                    )
            if not adjacent:
                stale = 0
                continue
            delta = math.hypot(*(row["action"][d] - prev["action"][d] for d in dims))
            if not math.isfinite(delta):
                issue(where, "invalid_action_delta")
                stale = 0
                continue
            transitions += 1
            timed_pairs += int(latency is not None or dt is not None)
            if row["id"] is not None and prev["id"] is not None:
                explicit_pairs += 1
                boundary = row["id"] != prev["id"]
                triggers += int(boundary)
            else:
                boundary = where["step"] > 0 and where["step"] % chunk_size == 0
            if boundary:
                boundaries.append({**where, "delta_l2": delta})
            else:
                interior.append(delta)
            movement = 0.0
            if prev["state"] is not None and row["state"] is not None:
                if len(prev["state"]) != len(row["state"]):
                    issue(where, "state_width_changed")
                else:
                    if gripper and len(row["state"]) == width:
                        movement = math.dist(prev["state"][:-1], row["state"][:-1])
                    else:
                        movement = math.dist(prev["state"], row["state"])
                    if not math.isfinite(movement):
                        issue(where, "invalid_state_delta")
                        movement = 0.0
            if delta < 1e-6 and movement > 1e-3:
                if stale == 0:
                    stale_distance = 0.0
                    stale_duration = 0.0
                stale_distance += movement
                if not math.isfinite(stale_distance):
                    raise ValueError("Accumulated state movement exceeds the numeric range.")
                stale_duration = (
                    stale_duration + dt if stale_duration is not None and dt is not None else None
                )
                stale += 1
                max_stale = max(max_stale, stale)
                if stale == max_stale_repeat:
                    stale_runs += 1
                    if len(stale_windows) < 15:
                        stale_windows.append(dict(rows[i - stale]["where"]))
                if stale >= max_stale_repeat and stale_runs <= len(stale_windows):
                    stale_windows[-1].update(
                        last_step=where["step"],
                        last_frame_index_in_audit=where["frame_index_in_audit"],
                        repeat_count=stale,
                        duration_ms=_round_hu(stale_duration, 4)
                        if stale_duration is not None
                        else None,
                        state_path_l2=_round_hu(stale_distance, 6),
                    )
            else:
                stale = 0

    positive = [v for v in interior if v > 1e-6]
    inside = statistics.median(positive or interior) if interior else 0.0
    outside = statistics.median(e["delta_l2"] for e in boundaries) if boundaries else 0.0
    ratio = outside / inside if inside > 1e-6 else 0.0
    threshold = max(boundary_spike_ratio * inside, 0.25)
    if not math.isfinite(threshold) or not math.isfinite(ratio):
        raise ValueError("Chunk delta statistics exceed the numeric range.")
    spikes = [
        {**event, "threshold": threshold} for event in boundaries if event["delta_l2"] > threshold
    ]
    spikes.sort(key=lambda e: (-e["delta_l2"], e["episode_index"], e["step"]))
    rate = 100.0 * stalls / observations if observations else 0.0
    escalation = (
        explicit_pairs >= max(1, chunk_size - 1)
        and triggers / explicit_pairs > 1.0 / max(1.0, 0.65 * chunk_size)
    ) or (stalls >= 2 and rate >= 15.0)
    clock_issue = any("timestamp" in reason or "clock" in reason for reason in issue_counts)
    timing_status = (
        "FAIL"
        if stalls or clock_issue
        else (
            "NOT_EVALUATED"
            if not observations
            else "PARTIAL"
            if timed_pairs < transitions
            else "PASS"
        )
    )
    boundary_status = "FAIL" if spikes else "PASS" if boundaries else "NOT_EVALUATED"
    failed = bool(spikes or stalls or escalation or stale_runs or issues)
    complete = bool(transitions and boundaries and timing_status == "PASS")
    severity = "FAIL" if failed else "PASS" if complete else "NOT_EVALUATED"
    maximum_dt = max(intervals, default=0.0)
    summary = {
        "schemaVersion": "wf-chunk-v2",
        "fileName": file_name,
        "chunkSize": chunk_size,
        "controlHz": _json_num(control_hz, 6),
        "maxInferenceMs": _json_num(inference_limit, 6),
        "maxGapMs": _json_num(gap_limit, 6),
        "maxStaleRepeat": max_stale_repeat,
        "boundarySpikeRatio": _json_num(boundary_spike_ratio, 6),
        "episodeCount": len(groups),
        "totalTransitions": transitions,
        "boundaryCount": len(boundaries),
        "boundarySpikeCount": len(spikes),
        "boundaryJumpRatio": _json_num(ratio),
        "stallCount": stalls,
        "timingObservationCount": observations,
        "frameGapCount": frame_gaps,
        "inferenceOverrunCount": inference_overruns,
        "maxDtMs": _json_num(maximum_dt, 2),
        "staleRepeatRuns": stale_runs,
        "escalationDetected": escalation,
        "integrityCounts": dict(issue_counts),
        "timingStatus": timing_status,
        "severity": severity,
    }
    # Bind non-default control_hz_source & metadata digest into canonical receipt hash (M6)
    # while keeping exact browser parity for default source without external metadata.
    if control_hz_source != "default":
        summary["controlHzSource"] = control_hz_source
    if metadata_sha256:
        summary["metadataSha256"] = metadata_sha256
    canonical = json.dumps(
        summary, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf8")
    return {
        "present": present,
        "file_name": file_name,
        "input_raw_sha256": input_raw_sha256,
        "schemaVersion": "wf-chunk-v2",
        "chunk_size": chunk_size,
        "control_hz": _round_hu(control_hz, 6),
        "control_hz_source": control_hz_source,
        **({"metadata_sha256": metadata_sha256} if metadata_sha256 else {}),
        "max_inference_ms": _round_hu(inference_limit, 6),
        "max_gap_ms": _round_hu(gap_limit, 6),
        "max_stale_repeat": max_stale_repeat,
        "boundary_spike_ratio": boundary_spike_ratio,
        "episode_count": len(groups),
        "total_transitions": transitions,
        "boundary_count": len(boundaries),
        "boundary_status": boundary_status,
        "timing_status": timing_status,
        "interior_median_delta": _round_hu(inside, 4),
        "boundary_median_delta": _round_hu(outside, 4),
        "boundary_jump_ratio": _round_hu(ratio, 4),
        "boundary_spike_count": len(spikes),
        "boundary_spikes": spikes[:15],
        "stall_count": stalls,
        "stall_rate_pct": _round_hu(rate, 2),
        "timing_observation_count": observations,
        "timed_transition_count": timed_pairs,
        "frame_interval_count": len(intervals),
        "explicit_inference_count": inference_count,
        "inference_overrun_count": inference_overruns,
        "frame_gap_count": frame_gaps,
        "timing_overruns": overruns,
        "p95_dt_ms": _round_hu(_nearest_quantile(intervals, 0.95), 2),
        "max_dt_ms": _round_hu(maximum_dt, 2),
        "max_frame_interval_ns": maximum_ns,
        "max_explicit_inference_ms": _round_hu(maximum_latency, 2),
        "explicit_chunk_triggers": triggers,
        "escalation_detected": escalation,
        "stale_repeat_runs": stale_runs,
        "stale_repeat_windows": stale_windows,
        "max_stale_run": max_stale,
        "integrity_issue_count": sum(issue_counts.values()),
        "integrity_counts": dict(issue_counts),
        "integrity_issues": issues,
        "passed": severity == "PASS",
        "severity": severity,
        "chunk_audit_sha256": hashlib.sha256(canonical).hexdigest() if present else "",
    }
