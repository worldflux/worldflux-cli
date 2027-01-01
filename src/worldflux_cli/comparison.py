"""Evidence for comparing two recordings independently of their individual scores."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Iterable


IDENTITY_FIELDS = ("scenario_id", "map_id", "robot_id", "calibration_id")
_LINKS = ("run_id", "parent_baseline_id")
_TIME_ALIASES = {
    "s": "s",
    "sec": "s",
    "second": "s",
    "seconds": "s",
    "ms": "ms",
    "millisecond": "ms",
    "milliseconds": "ms",
    "us": "us",
    "µs": "us",
    "μs": "us",
    "microsecond": "us",
    "microseconds": "us",
    "ns": "ns",
    "nanosecond": "ns",
    "nanoseconds": "ns",
}
CLOCK_DIVISORS = {"s": 1, "ms": 1_000, "us": 1_000_000, "ns": 1_000_000_000}
_CLOCK_KEYS = (
    ("timestamp_ns", "ns"),
    ("timestamp_us", "us"),
    ("timestamp_ms", "ms"),
    ("timestamp", ""),
    ("ts", ""),
    ("time", ""),
    ("t", ""),
    ("log_time_ns", "ns"),
    ("log_time", "s"),
)
_UNIT_ALIASES = {
    "time": "timestamp",
    "timestamp": "timestamp",
    "speed": "speed",
    "velocity": "speed",
    "speed_mps": "speed",
    "ego_speed_mps": "speed",
    "length": "distance",
    "distance": "distance",
    "clearance": "distance",
    "clearance_m": "distance",
    "min_clearance_m": "distance",
    "nearest_human_dist_m": "distance",
}
_UNIT_FIELDS = {f"{name}_unit": kind for name, kind in _UNIT_ALIASES.items()}
_CONTEXT_FIELDS = set(IDENTITY_FIELDS + _LINKS) | set(_UNIT_FIELDS) | {"units", "metadata", "meta"}
_MISSING = {"", "-", "n/a", "unknown", "unspecified", "none", "null", "not available"}


@dataclass
class RecordingContext:
    """Raw identities stay internal. Diagnostics contain only field and issue names."""

    values: dict[str, str] = field(default_factory=dict)
    problems: set[str] = field(default_factory=set)

    def _remember(self, key: str, value: str) -> None:
        if self.values.setdefault(key, value) != value:
            self.problems.add("conflicting_" + key)

    def _unit(self, kind: str, raw: Any) -> None:
        if raw is None:
            return
        if not isinstance(raw, str):
            self.problems.add("invalid_" + kind + "_unit")
            return
        unit = raw.strip().lower()
        if unit in _MISSING:
            return
        if kind == "timestamp":
            if unit in _TIME_ALIASES:
                self._remember("timestamp_unit", _TIME_ALIASES[unit])
            else:
                self.problems.add("unsupported_timestamp_unit")
        elif kind == "speed" and unit not in {"m/s", "mps", "meters_per_second", "metres_per_second"}:
            self.problems.add("unsupported_speed_unit")
        elif kind == "distance" and unit not in {"m", "metre", "meter", "meters", "metres"}:
            self.problems.add("unsupported_distance_unit")

    def ingest(self, source: dict[str, Any]) -> None:
        if _CONTEXT_FIELDS.isdisjoint(source):
            return
        for block in (source, source.get("metadata"), source.get("meta")):
            if not isinstance(block, dict):
                continue
            for key in IDENTITY_FIELDS + _LINKS:
                raw = block.get(key)
                if raw is None:
                    continue
                if isinstance(raw, str):
                    text = raw.strip()
                elif (
                    not isinstance(raw, bool)
                    and isinstance(raw, (int, float))
                    and abs(raw) <= 2**53 - 1
                    and int(raw) == raw
                ):
                    text = str(int(raw))
                else:
                    self.problems.add("invalid_" + key)
                    continue
                if text.lower() not in _MISSING:
                    self._remember(key, text)
            for key in _UNIT_FIELDS.keys() & block.keys():
                self._unit(_UNIT_FIELDS[key], block[key])
            units = block.get("units")
            if isinstance(units, dict):
                for key in _UNIT_ALIASES.keys() & units.keys():
                    self._unit(_UNIT_ALIASES[key], units[key])


def timestamp(frame: dict[str, Any]) -> tuple[int | float | None, str]:
    """Preserve integer clocks until subtraction. Bare timestamp fields use the declared unit."""
    for name, unit in _CLOCK_KEYS:
        raw = frame.get(name)
        if raw is None:
            continue
        if (
            not isinstance(raw, bool)
            and isinstance(raw, (float, int))
            and abs(raw) < 1e30
            and math.isfinite(raw)
        ):
            return raw, unit
        return None, "invalid"
    return None, ""


@dataclass(frozen=True)
class Clock:
    source: str
    samples: int
    partial: bool
    repeated: int
    backwards: int
    start: float
    end: float
    span: float
    rate: float
    divisor: int


def summarize_clock(timeline: list[Any], context: RecordingContext) -> Clock:
    """Use recorded time when available. Never replace a broken clock with row indices."""
    samples = [point.stamp for point in timeline if point.stamp is not None]
    source = "timestamp" if samples else "tick"
    invalid = any(point.stamp_unit == "invalid" for point in timeline)
    if invalid:
        context.problems.add("invalid_timestamp")
    if not samples:
        samples = [point.tick for point in timeline]
    units = {point.stamp_unit for point in timeline if point.stamp is not None}
    declared = context.values.get("timestamp_unit")
    resolved = {unit or declared or "s" for unit in units}
    if len(resolved) > 1 or (declared and resolved and declared not in resolved):
        context.problems.add("conflicting_timestamp_unit")
    divisor = CLOCK_DIVISORS[next(iter(sorted(resolved)), "s")]
    if not declared and units == {""} and samples:
        # Unqualified epoch clocks are common in exported robot logs.
        maximum = max(abs(value) for value in samples)
        divisor = 10**9 if maximum > 1e16 else 10**6 if maximum > 1e13 else 1000 if maximum > 1e11 else 1
    first = samples[0] if samples else 0
    last = samples[-1] if samples else 0
    sampled_points = [point for point in timeline if point.stamp is not None] if source == "timestamp" else timeline
    distinct_episodes = {
        ep for ep in (getattr(point, "episode", None) for point in sampled_points) if ep is not None
    }
    if len(distinct_episodes) > 1:
        runs: list[list[Any]] = []
        prev_ep: object = object()
        for point, val in zip(sampled_points, samples):
            ep = getattr(point, "episode", None)
            if not runs or ep != prev_ep:
                runs.append([val])
                prev_ep = ep
            else:
                runs[-1].append(val)
        span = sum(max(0, run[-1] - run[0]) for run in runs if len(run) >= 2) / divisor
        transitions = sum(len(run) - 1 for run in runs if len(run) >= 2)
        repeated = sum(a == b for run in runs for a, b in zip(run, run[1:]))
        backwards = sum(a > b for run in runs for a, b in zip(run, run[1:]))
        rate = transitions / span if span else 0.0
        start_out = 0.0
        end_out = span
    else:
        span = max(0, last - first) / divisor
        repeated = sum(a == b for a, b in zip(samples, samples[1:]))
        backwards = sum(a > b for a, b in zip(samples, samples[1:]))
        rate = (len(samples) - 1) / span if span else 0.0
        start_out = first / divisor
        end_out = last / divisor
    if not math.isfinite(rate):
        # Finite, increasing subnormal timestamps can still overflow the reciprocal.
        context.problems.add("invalid_timestamp")
        rate = 0.0
    return Clock(
        source,
        len(samples),
        len(samples) != len(timeline),
        repeated,
        backwards,
        start_out,
        end_out,
        span,
        rate,
        divisor,
    )


def gate_overlap(
    a: Iterable[str],
    b: Iterable[str],
) -> tuple[list[str], bool, bool]:
    """Half of the smaller evaluated set is required. Unequal coverage remains conditional."""
    first, second = set(a), set(b)
    common = sorted(first & second)
    sufficient = bool(common) and len(common) * 2 >= min(len(first), len(second))
    return common, sufficient, first != second
