"""Coverage of the signals used by the local fleet score and remediation ranking."""

from __future__ import annotations

import math
from typing import Any, Sequence

from .evaluator import AuditReport, SafetyPolicy, _incomplete, _is_finite_num


def measurement_coverage(reports: Sequence[AuditReport], *, require_speed: bool = False) -> dict[str, Any]:
    """Count fresh measurements, separating short ROS holds from newly observed values."""
    frames = sum(r.frame_count for r in reports)
    held_clearance = sum(r.held_clearance_count for r in reports)
    held_speed = sum(r.held_speed_count for r in reports)
    clearance = max(0, sum(s.clearance_measured for r in reports for s in r.timeline) - held_clearance)
    speed = max(0, sum(s.speed_measured for r in reports for s in r.timeline) - held_speed)
    p02 = max(0, sum(s.collision_measured for r in reports for s in r.timeline) - held_clearance)
    incomplete = sum(_incomplete(r) or not r.evaluated_count for r in reports)
    reasons = []
    if not frames:
        reasons.append("no_telemetry")
    if incomplete:
        reasons.append("incomplete_inputs")
    if not clearance or clearance != frames:
        reasons.append("missing_or_held_clearance")
    if not p02 or p02 != frames:
        reasons.append("missing_contact_and_clearance")
    if require_speed and (not speed or speed != frames):
        reasons.append("missing_or_held_speed")
    return {
        "status": "INSUFFICIENT_COVERAGE" if reasons else "COMPLETE",
        "frame_count": frames,
        "measured_clearance_frames": clearance,
        "measured_speed_frames": speed,
        "p02_observation_frames": p02,
        "held_clearance_frames": held_clearance,
        "held_speed_frames": held_speed,
        "incomplete_files": incomplete,
        "reasons": reasons,
    }


def regime_severity(report: AuditReport, policy: SafetyPolicy) -> dict[str, Any]:
    """Apply the original coefficients only to observed terms. Ranking is diagnostic."""
    coverage = measurement_coverage([report], require_speed=True)
    measured_clearance = report.min_clearance_m if coverage["measured_clearance_frames"] else None
    measured_speed = report.max_speed_mps if coverage["measured_speed_frames"] else None
    flagged = report.unsafe_collision_count if coverage["p02_observation_frames"] else None
    for value in (measured_clearance, measured_speed, policy.min_clearance_m, policy.corridor_speed_mps):
        if value is not None and not _is_finite_num(value):
            raise ValueError("Severity measurements and thresholds must be finite.")
    deficit = (
        max(0.0, round(policy.min_clearance_m - measured_clearance, 4))
        if measured_clearance is not None
        else None
    )
    excess = (
        max(0.0, round(measured_speed - policy.corridor_speed_mps, 4))
        if measured_speed is not None
        else None
    )
    points = {
        "failed_checks": report.failure_count * 100.0,
        "p02": flagged * 250.0 if flagged is not None else None,
        "clearance": deficit * 100.0 if deficit is not None else None,
        "speed": excess * 40.0 if excess is not None else None,
    }
    observed = round(sum(value for value in points.values() if value is not None), 2)
    if not math.isfinite(observed):
        raise ValueError("Severity score exceeds the supported numeric range.")
    return {
        "coverage": coverage,
        "min_clearance_m": measured_clearance,
        "max_speed_mps": measured_speed,
        "unsafe_collision_count": flagged,
        "clearance_deficit_m": deficit,
        "points": points,
        "observed_points": observed,
        "severity_score": observed if coverage["status"] == "COMPLETE" else None,
    }
