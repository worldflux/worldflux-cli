"""Deterministic P01-P12 + LeRobot kinematic evaluator and counterfactual sensitivity engine."""

from __future__ import annotations

from array import array
from bisect import bisect_left
from copy import deepcopy
from dataclasses import asdict, dataclass, field, fields, replace
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import sys
import tempfile
from typing import Any, Sequence

from . import _native
from .comparison import Clock, IDENTITY_FIELDS, RecordingContext, gate_overlap, summarize_clock, timestamp
from .mcap_parser import ParsedContainer, _TrustedCdrFrame, parse_container_bytes, read_bounded_input_bytes
from .redaction import scrub_text, sensitive_category, telemetry_only

PERTURBATIONS: tuple[str, ...] = ("blind-corner", "wet-floor", "sun-glare", "stale-lag")


@dataclass(frozen=True)
class SafetyPolicy:
    """Configurable physical safety policy thresholds for P01-P12 gating."""

    name: str
    min_clearance_m: float = 0.80
    blind_corner_clearance_m: float = 0.85
    blind_corner_speed_mps: float = 1.15
    corridor_speed_mps: float = 1.35
    glare_speed_mps: float = 1.00
    max_jerk_mps3: float = 6.5


POLICY_PROFILES: dict[str, SafetyPolicy] = {
    "iso15066": SafetyPolicy(name="iso15066"),
    "warehouse-amr": SafetyPolicy(
        name="warehouse-amr",
        min_clearance_m=0.60,
        blind_corner_clearance_m=0.70,
        blind_corner_speed_mps=1.45,
        corridor_speed_mps=1.65,
        glare_speed_mps=1.20,
        max_jerk_mps3=7.5,
    ),
    "hospital-sidewalk": SafetyPolicy(
        name="hospital-sidewalk",
        min_clearance_m=1.00,
        blind_corner_clearance_m=1.10,
        blind_corner_speed_mps=0.90,
        corridor_speed_mps=1.00,
        glare_speed_mps=0.75,
        max_jerk_mps3=4.8,
    ),
}


def _strip_toml_comment(line: str) -> str:
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if in_double and ch == "\\":
            escaped = True
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "'" and not in_double:
            in_single = not in_single
        elif ch == "#" and not in_single and not in_double:
            return line[:idx].strip()
    return line.strip()


def policy_limit(value: float, decimals: int = 2) -> str:
    """Show preset precision while retaining exact custom limits in reports and TOML."""
    if isinstance(value, bool) or not math.isfinite(value) or value < 0:
        raise ValueError("Expected a finite nonnegative policy threshold.")
    compact = f"{value:.{decimals}f}"
    return compact if float(compact) == value and abs(value) < 1e21 else repr(float(value))


def _parse_policy_float(sec: dict[str, Any], key: str, default: float) -> float:
    raw = sec.get(key, default)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"Invalid policy threshold '{key}': expected finite number >= 0, got {raw!r}.")
    try:
        val = float(raw)
    except OverflowError as exc:
        raise ValueError(f"Invalid policy threshold '{key}': number out of range.") from exc
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"Invalid policy threshold '{key}': expected finite number >= 0, got {raw!r}.")
    return val


_DECIMAL = re.compile(
    r"[+-]?(?:0|[1-9](?:_?[0-9])*)(?:\.[0-9](?:_?[0-9])*)?(?:[eE][+-]?[0-9](?:_?[0-9])*)?"
)


def _policy_scalar(value: str) -> str | bool | float:
    if re.fullmatch(r"'[^'\x00-\x08\x0a-\x1f\x7f]*'", value):
        return value[1:-1]
    if value.startswith('"') and "\\/" not in value:
        # Policy files use one-line strings. Never treat malformed bare text as a name.
        return json.loads(value)
    if value in ("true", "false"):
        return value == "true"
    if _DECIMAL.fullmatch(value) or re.fullmatch(r"[+-]?(?:nan|inf)", value):
        return float(value)
    raise ValueError("expected a quoted string, number or boolean")


def _policy_tables(raw_text: str) -> dict[str, Any]:
    """Parse the portable policy subset on Python 3.10, rejecting unsupported syntax."""
    data: dict[str, Any] = {}
    section = data
    declared: set[tuple[str, ...]] = set()
    for number, line in enumerate(raw_text.split("\n"), start=1):
        text = _strip_toml_comment(line)
        if not text:
            continue
        error = f"Invalid TOML policy on line {number}"
        if text.startswith("[") and text.endswith("]"):
            parts = tuple(part.strip() for part in text[1:-1].split("."))
            if not all(re.fullmatch(r"[A-Za-z0-9_-]+", part) for part in parts):
                raise ValueError(f"{error}: invalid table name")
            if parts in declared:
                raise ValueError(f"{error}: duplicate table")
            declared.add(parts)
            section = data
            for part in parts:
                child = section.setdefault(part, {})
                if not isinstance(child, dict):
                    raise ValueError(f"{error}: table conflicts with an existing value")
                section = child
            continue
        key, equals, value = text.partition("=")
        key = key.strip()
        if not equals or not re.fullmatch(r"[A-Za-z0-9_-]+", key):
            raise ValueError(f"{error}: expected key = value")
        if key in section:
            raise ValueError(f"{error}: duplicate key '{key}'")
        try:
            section[key] = _policy_scalar(value.strip())
        except ValueError as exc:
            raise ValueError(f"{error}: {exc}") from exc
    return data


def load_policy_toml(path: Path) -> SafetyPolicy:
    """Load a SafetyPolicy from a .toml file (`[policy]` or `[worldflux.policy]`) using stdlib only."""
    raw_text = Path(path).read_text(encoding="utf-8")
    data: dict[str, Any]
    try:
        import tomllib

        data = tomllib.loads(raw_text)
    except ModuleNotFoundError:
        data = _policy_tables(raw_text)

    known_policy_keys = {"base_profile", *(item.name for item in fields(SafetyPolicy))}
    worldflux = data.get("worldflux")
    # Never select a preferred table when another supported location also
    # declares thresholds. Otherwise a correctly spelled limit can disappear.
    if (("policy" in data or "worldflux" in data) and known_policy_keys.intersection(data)) or (
        isinstance(worldflux, dict) and (
            ("policy" in data and ("policy" in worldflux or known_policy_keys.intersection(worldflux)))
            or ("policy" in worldflux and known_policy_keys.intersection(worldflux))
        )
    ):
        raise ValueError("Ambiguous policy. Declare settings in one table or at the root, never both.")

    if "policy" in data:
        sec_candidate = data["policy"]
    elif "worldflux" in data:
        wf_sec = data["worldflux"]
        if not isinstance(wf_sec, dict):
            raise ValueError("Invalid TOML policy structure: [worldflux] must be a table.")
        sec_candidate = wf_sec.get("policy", wf_sec)
    else:
        sec_candidate = data

    if not isinstance(sec_candidate, dict):
        raise ValueError("Invalid TOML policy structure: expected [policy] or [worldflux.policy] table.")
    sec = sec_candidate
    if not sec:
        raise ValueError("Empty policy. Declare a base_profile or at least one policy setting.")
    name = sec.get("name", Path(path).stem)
    if (not isinstance(name, str) or not name.strip()
            or re.search(r"[\x00-\x1f\x7f-\x9f\u2028\u2029\ud800-\udfff]", name)):
        raise ValueError("Invalid TOML policy name: expected a non-empty, single-line string.")

    unknown_keys = sorted(str(k) for k in sec.keys() if str(k) not in known_policy_keys)
    if unknown_keys:
        raise ValueError(
            f"Unknown policy key(s) in {Path(path).name}: {', '.join(unknown_keys)}. "
            f"Valid keys: {', '.join(sorted(known_policy_keys))}"
        )

    if "base_profile" in sec:
        base_name = str(sec["base_profile"]).strip().lower()
        if base_name not in POLICY_PROFILES:
            raise ValueError(f"Unsupported base_profile '{base_name}'. Valid options: {sorted(POLICY_PROFILES)}")
        base = POLICY_PROFILES[base_name]
    else:
        base = POLICY_PROFILES["iso15066"]

    return SafetyPolicy(
        name=name,
        min_clearance_m=_parse_policy_float(sec, "min_clearance_m", base.min_clearance_m),
        blind_corner_clearance_m=_parse_policy_float(sec, "blind_corner_clearance_m", base.blind_corner_clearance_m),
        blind_corner_speed_mps=_parse_policy_float(sec, "blind_corner_speed_mps", base.blind_corner_speed_mps),
        corridor_speed_mps=_parse_policy_float(sec, "corridor_speed_mps", base.corridor_speed_mps),
        glare_speed_mps=_parse_policy_float(sec, "glare_speed_mps", base.glare_speed_mps),
        max_jerk_mps3=_parse_policy_float(sec, "max_jerk_mps3", base.max_jerk_mps3),
    )


@dataclass(frozen=True)
class BatchAuditReport:
    """Fleet-wide multi-file safety audit summary across shifts/rollouts."""

    policy_name: str
    file_count: int
    passed_files: int
    failed_files: int
    fleet_pass_rate_pct: int
    worst_clearance_m: float
    total_collisions: int
    axiom_failure_counts: dict[str, int]
    reports: list[AuditReport]
    hard_negatives_jsonl: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize batch audit summary without full timelines."""
        return {
            "policy_name": self.policy_name,
            "file_count": self.file_count,
            "passed_files": self.passed_files,
            "failed_files": self.failed_files,
            "fleet_pass_rate_pct": self.fleet_pass_rate_pct,
            "worst_clearance_m": self.worst_clearance_m if any(
                "P01" not in report.not_evaluated_axioms for report in self.reports) else None,
            "total_collisions": self.total_collisions if any(
                "P02" not in report.not_evaluated_axioms for report in self.reports) else None,
            "axiom_failure_counts": self.axiom_failure_counts,
            "reports": [r.to_dict() for r in self.reports],
        }


@dataclass(frozen=True)
class AxiomResult:
    """Single P01-P12 safety gate evaluation record (`PASS`, `FAIL`, or `NOT_EVALUATED`)."""

    code: str
    group: str
    name: str
    status: str
    metric: str
    detail: str
    worst_tick: int | float | None = None
    worst_timestamp_s: float | None = None
    measured_value: str | None = None
    threshold_value: str | None = None
    signal: str | None = None
    exposure_count: int | None = None


@dataclass(frozen=True)
class TimelineSample:
    """Single tick clearance/speed sample used for HTML trajectory charts."""

    tick: float
    clearance_m: float
    speed_mps: float
    glare: bool
    collision: bool
    stamp: int | float | None = None
    stamp_unit: str = ""
    clearance_measured: bool = True
    speed_measured: bool = True
    collision_measured: bool = True
    episode: int | None = None


@dataclass(frozen=True)
class AuditReport:
    """Complete zero-upload P01-P12 safety audit receipt (3-state Fail-Closed semantics)."""

    file_name: str
    file_format: str
    bytes_processed: int
    bytes_uploaded: int
    frame_count: int
    channels: list[str]
    passed: bool
    passed_count: int
    failure_count: int
    pass_rate_pct: int
    unsafe_collision_count: int
    min_clearance_m: float
    max_speed_mps: float
    stripped_biometric_count: int
    stripped_biometric_keys: list[str]
    failed_axioms: list[str]
    axioms: list[AxiomResult]
    timeline: list[TimelineSample]
    hard_negatives_jsonl: str
    report_sha256: str
    evaluated_count: int = 12
    not_evaluated_count: int = 0
    signal_coverage_pct: float = 100.0
    not_evaluated_axioms: list[str] = field(default_factory=list)
    undecoded_message_count: int = 0
    corrupt_line_count: int = 0
    warnings: list[str] = field(default_factory=list)
    undecoded_topics: list[str] = field(default_factory=list)
    skipped_non_kinematic_count: int = 0
    evaluated_topics: list[str] = field(default_factory=list)
    total_topics: int = 0
    lerobot_kinematics: dict[str, Any] = field(default_factory=dict)
    policy_min_clearance_m: float = 1.50
    lerobot_step_series: list[dict[str, float]] = field(default_factory=list)
    duration_sec: float = 0.0
    sample_rate_hz: float = 0.0
    start_tick: float = 0.0
    end_tick: float = 0.0
    initial_speed_mps: float = 0.0
    initial_clearance_m: float = 0.0
    scenario_id: str = ""
    map_id: str = ""
    robot_id: str = ""
    software_revision: str = ""
    calibration_id: str = ""
    parent_baseline_id: str = ""
    context: RecordingContext = field(default_factory=RecordingContext, repr=False)
    clock: Clock | None = field(default=None, repr=False)
    scoring_policy: SafetyPolicy | None = field(default=None, repr=False)
    perturbations: tuple[str, ...] = ()
    non_finite_value_count: int = 0
    held_clearance_count: int = 0
    held_speed_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Convert report to a JSON-serializable summary dictionary."""
        return {
            "digest_schema": "wf-digest-v2",
            "policy_thresholds": asdict(self.scoring_policy) if self.scoring_policy else None,
            "file_name": self.file_name,
            "file_format": self.file_format,
            "bytes_processed": self.bytes_processed,
            "bytes_uploaded": self.bytes_uploaded,
            "frame_count": self.frame_count,
            "channels": self.channels,
            "evaluated_topics": self.evaluated_topics,
            "total_topics": self.total_topics,
            "passed": self.passed,
            "passed_count": self.passed_count,
            "failure_count": self.failure_count,
            "evaluated_count": self.evaluated_count,
            "not_evaluated_count": self.not_evaluated_count,
            "signal_coverage_pct": self.signal_coverage_pct,
            "pass_rate_pct": self.pass_rate_pct,
            "unsafe_collision_count": None if "P02" in self.not_evaluated_axioms else self.unsafe_collision_count,
            "min_clearance_m": None if "P01" in self.not_evaluated_axioms else self.min_clearance_m,
            "max_speed_mps": self.max_speed_mps if any(s.speed_measured for s in self.timeline) else None,
            "stripped_biometric_count": self.stripped_biometric_count,
            "stripped_biometric_keys": self.stripped_biometric_keys,
            "failed_axioms": self.failed_axioms,
            "not_evaluated_axioms": self.not_evaluated_axioms,
            "undecoded_message_count": self.undecoded_message_count,
            "corrupt_line_count": self.corrupt_line_count,
            "non_finite_value_count": self.non_finite_value_count,
            "held_clearance_count": self.held_clearance_count,
            "held_speed_count": self.held_speed_count,
            "warnings": self.warnings,
            "undecoded_topics": self.undecoded_topics,
            "skipped_non_kinematic_count": self.skipped_non_kinematic_count,
            "lerobot_kinematics": self.lerobot_kinematics,
            "duration_sec": self.duration_sec,
            "sample_rate_hz": self.sample_rate_hz,
            "scenario_id": self.scenario_id,
            "map_id": self.map_id,
            "robot_id": self.robot_id,
            "software_revision": self.software_revision,
            "calibration_id": self.calibration_id,
            "parent_baseline_id": self.parent_baseline_id,
            "axioms": [{k: v for k, v in asdict(a).items() if v is not None} for a in self.axioms],
            "hard_negative_count": len([ln for ln in self.hard_negatives_jsonl.splitlines() if ln.strip()]),
            "report_sha256": self.report_sha256,
        }


@dataclass(frozen=True)
class AxiomDiff:
    """Single P01-P12 transition between a baseline and candidate rollout."""

    code: str
    group: str
    name: str
    baseline_status: str
    candidate_status: str
    baseline_metric: str
    candidate_metric: str
    transition: str  # "FIXED" | "REGRESSED" | "UNCHANGED"


@dataclass(frozen=True)
class ComparabilityResult:
    """3-state pre-diff comparability assessment between Baseline and Candidate logs."""

    status: str  # "COMPARABLE" | "CONDITIONAL" | "INCOMPARABLE"
    reasons: list[str]
    topic_overlap_pct: float
    duration_ratio: float | None
    sample_rate_ratio: float | None
    initial_clearance_delta_m: float | None
    initial_speed_delta_mps: float | None
    ci_status: str = "COMPARABLE"  # "INCONCLUSIVE" | "CONDITIONAL" | "COMPARABLE"
    missing_or_mismatched: list[str] = field(default_factory=list)
    compared_window_sec: list[float] | None = None
    excluded_ranges_sec: list[list[float]] = field(default_factory=list)
    assumed_comparable_by_user: bool = False
    common_gates: list[str] = field(default_factory=list)
    blockers: list[str] = field(default_factory=list)
    cautions: list[str] = field(default_factory=list)
    clocks: list[str] = field(default_factory=list)
    remediation: list[str] = field(default_factory=list)
    coverage_grade: str = "COMPLETE"  # "COMPLETE" | "PARTIAL_COVERAGE"


@dataclass(frozen=True)
class RegressionLocalization:
    """Localized behavioral regression window and preceding signal attribution."""

    window_start_sec: float
    window_end_sec: float
    peak_tick_sec: float
    primary_metric: str
    baseline_value: float
    candidate_value: float
    delta: float
    preceding_events: list[str]
    affected_topics: list[str]
    explanation: str


@dataclass(frozen=True)
class ReportDiff:
    """Pull-request safety regression diff comparing Baseline vs. Candidate."""

    baseline: AuditReport
    candidate: AuditReport
    fixed_axioms: list[str]
    regressed_axioms: list[str]
    clearance_delta_m: float | None
    pass_rate_delta_pct: int | None
    collision_delta: int | None
    regression_detected: bool
    axiom_diffs: list[AxiomDiff]
    coverage_lost_axioms: list[str] = field(default_factory=list)
    verdict: str = "CLEAN"  # "INCOMPARABLE" | "REGRESSION_DETECTED" | "CLEAN"
    comparability: ComparabilityResult | None = None
    localization: RegressionLocalization | None = None
    input_readiness: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize compact comparison evidence without row data or identity values."""
        comparable = self.verdict != "INCOMPARABLE"

        def summary(report: AuditReport) -> dict[str, Any]:
            gates = {a.code for a in report.axioms if a.status != "NOT_EVALUATED"}
            return {
                "file_name": report.file_name, "frame_count": report.frame_count, "passed": report.passed,
                "passed_count": report.passed_count, "failure_count": report.failure_count,
                "evaluated_count": report.evaluated_count, "failed_axioms": report.failed_axioms,
                "not_evaluated_axioms": report.not_evaluated_axioms,
                "min_clearance_m": report.min_clearance_m if "P01" in gates else None,
                "unsafe_collision_count": report.unsafe_collision_count if "P02" in gates else None,
                "duration_sec": report.duration_sec if report.duration_sec > 0 else None,
                "sample_rate_hz": report.sample_rate_hz if report.sample_rate_hz > 0 else None,
                "report_sha256": report.report_sha256,
            }

        return {
            **({"input_readiness": self.input_readiness} if self.input_readiness else {}),
            "baseline": summary(self.baseline), "candidate": summary(self.candidate),
            "fixed_axioms": self.fixed_axioms if comparable else [],
            "regressed_axioms": self.regressed_axioms if comparable else [],
            "coverage_lost_axioms": self.coverage_lost_axioms if comparable else [],
            "clearance_delta_m": self.clearance_delta_m,
            "pass_rate_delta_pct": self.pass_rate_delta_pct,
            "collision_delta": self.collision_delta,
            "regression_detected": self.regression_detected,
            "verdict": self.verdict,
            "comparability": asdict(self.comparability) if self.comparability is not None else None,
            "localization": asdict(self.localization) if self.localization is not None else None,
            "axiom_diffs": [asdict(d) for d in self.axiom_diffs] if comparable else [],
        }


@dataclass(frozen=True)
class CounterfactualResult:
    """Comparison of nominal rollout vs. counterfactual physical perturbations."""

    perturbations: list[str]
    nominal: AuditReport
    perturbed: AuditReport
    newly_failed_axioms: list[str]
    clearance_delta_m: float
    pass_rate_delta_pct: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize counterfactual delta and full perturbed report."""
        base = self.perturbed.to_dict()
        base["perturbations_applied"] = self.perturbations
        base["nominal_baseline"] = {
            "passed": self.nominal.passed,
            "passed_count": self.nominal.passed_count,
            "evaluated_count": self.nominal.evaluated_count,
            "pass_rate_pct": self.nominal.pass_rate_pct,
            "min_clearance_m": (None if "P01" in self.nominal.not_evaluated_axioms
                                else self.nominal.min_clearance_m),
            "failed_axioms": self.nominal.failed_axioms,
            "report_sha256": self.nominal.report_sha256,
        }
        base["counterfactual_delta"] = {
            "newly_failed_axioms": self.newly_failed_axioms,
            "clearance_delta_m": (self.clearance_delta_m
                                  if base["min_clearance_m"] is not None
                                  and base["nominal_baseline"]["min_clearance_m"] is not None else None),
            "pass_rate_delta_pct": self.pass_rate_delta_pct,
        }
        return base


def _as_dict(val: Any) -> dict[str, Any]:
    return val if isinstance(val, dict) else {}


_ISFINITE = math.isfinite


def _is_finite_num(val: Any) -> bool:
    tv = type(val)
    if tv is float:
        return _ISFINITE(val)
    if tv is int:
        if -10**308 < val < 10**308:
            return True
        try:
            return _ISFINITE(float(val))
        except OverflowError:
            return False
    if tv is bool or not isinstance(val, (int, float)):
        return False
    try:
        return _ISFINITE(float(val))
    except OverflowError:
        return False


def _num(val: Any, fallback: float) -> float:
    if _is_finite_num(val):
        return float(val)
    return fallback


def _opt_num(*vals: Any) -> float | None:
    for v in vals:
        if _is_finite_num(v):
            return float(v)
    return None


def _opt_flag(*vals: Any) -> bool | None:
    for v in vals:
        if isinstance(v, bool):
            return v
    return None


def _normalize_perturbations(perturbations: Sequence[str]) -> list[str]:
    ordered: list[str] = []
    for raw in perturbations:
        for tok in str(raw).split(","):
            name = tok.strip().lower()
            if not name or name == "nominal":
                continue
            if name not in PERTURBATIONS:
                raise ValueError(f"Unsupported perturbation '{name}'. Valid options: {PERTURBATIONS}")
            if name not in ordered:
                ordered.append(name)
    return sorted(ordered)


def _extract_clearance(frame: dict[str, Any]) -> float | None:
    """Return the strictest finite human/sensor clearance value reported on a frame."""
    nav = _as_dict(frame.get("navigation"))
    sensor = _as_dict(frame.get("sensor_state"))
    candidates = [
        _opt_num(nav.get("nearest_human_dist_m")),
        _opt_num(frame.get("nearest_human_dist_m")),
        _opt_num(sensor.get("min_clearance_m")),
        _opt_num(frame.get("min_clearance_m")),
        _opt_num(frame.get("clearance_m")),
    ]
    finite = [v for v in candidates if v is not None]
    return min(finite) if finite else None


def _scrub_nonfinite_json(value: Any) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, list):
        return [_scrub_nonfinite_json(item) for item in value]
    if isinstance(value, dict):
        return {k: _scrub_nonfinite_json(v) for k, v in value.items()}
    return value


_NONFINITE_STR_TOKENS = frozenset(
    {"nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"}
)


def _count_nonfinite_values(value: Any) -> int:
    tv = type(value)
    if tv is float:
        return 0 if _ISFINITE(value) else 1
    if tv is int or tv is bool or value is None:
        return 0
    if tv is str:
        return 1 if value.strip().lower() in _NONFINITE_STR_TOKENS else 0
    if tv is list:
        total = 0
        for item in value:
            ti = type(item)
            if ti is float:
                if not _ISFINITE(item):
                    total += 1
            elif ti is int or ti is bool or item is None:
                continue
            else:
                total += _count_nonfinite_values(item)
        return total
    if tv is dict:
        total = 0
        for v in value.values():
            tv2 = type(v)
            if tv2 is float:
                if not _ISFINITE(v):
                    total += 1
            elif tv2 is int or tv2 is bool or v is None:
                continue
            else:
                total += _count_nonfinite_values(v)
        return total
    return 0


def apply_counterfactual_perturbations(
    clean_frames: list[dict[str, Any]],
    perturbations: Sequence[str],
) -> list[dict[str, Any]]:
    """Apply non-increasing kinematic margin sensitivity perturbations without fabricating speed or missing signals."""
    active = _normalize_perturbations(perturbations)
    forked = deepcopy(clean_frames)
    if not active or not forked:
        return forked

    mid_idx = max(0, (len(forked) - 1) // 2)
    prev_speed_opts: list[float | None] = [
        _opt_num(_as_dict(fr.get("navigation")).get("ego_speed_mps"), fr.get("ego_speed_mps"), fr.get("speed_mps"))
        for fr in forked
    ]
    orig_actions: list[list[float] | None] = [
        [float(x) for x in fr["action"]]
        if isinstance(fr.get("action"), list) and fr["action"] and all(_is_finite_num(x) for x in fr["action"])
        else None
        for fr in clean_frames
    ]
    orig_states: list[list[float] | None] = [
        [float(x) for x in fr["observation.state"]]
        if isinstance(fr.get("observation.state"), list) and fr["observation.state"] and all(_is_finite_num(x) for x in fr["observation.state"])
        else None
        for fr in clean_frames
    ]

    for idx, frame in enumerate(forked):
        nav = dict(_as_dict(frame.get("navigation")))
        sensor = dict(_as_dict(frame.get("sensor_state")))
        dynamics = dict(_as_dict(frame.get("dynamics")))
        prov = dict(_as_dict(frame.get("action_provenance")))

        speed_opt = _opt_num(nav.get("ego_speed_mps"), frame.get("ego_speed_mps"), frame.get("speed_mps"))
        clr_opt = _extract_clearance(frame)
        speed = abs(speed_opt) if speed_opt is not None else 0.0
        clearance = clr_opt if clr_opt is not None else 0.0

        def _shrink_clearance(cur: float, delta: float) -> float:
            shrunk = max(0.0, round(cur - max(0.0, delta), 4))
            return min(cur, shrunk)

        # Apply stale-lag first so downstream braking/glare/occlusion penalties reflect lagged velocity.
        if "stale-lag" in active and idx > 0:
            lagged_opt = prev_speed_opts[idx - 1]
            if speed_opt is not None or lagged_opt is not None:
                lagged_mag = abs(lagged_opt) if lagged_opt is not None else 0.0
                if lagged_mag >= speed and lagged_opt is not None:
                    nav["ego_speed_mps"] = lagged_opt if speed_opt is None or lagged_mag > speed else speed_opt
                elif speed_opt is not None and abs(speed_opt) >= lagged_mag:
                    nav["ego_speed_mps"] = speed_opt
                speed = max(speed, lagged_mag)
                if clr_opt is not None:
                    clearance = _shrink_clearance(clearance, 0.22 * lagged_mag)
                    nav["nearest_human_dist_m"] = clearance
                    sensor["min_clearance_m"] = min(_num(sensor.get("min_clearance_m"), clearance), clearance)

        if "blind-corner" in active and idx >= mid_idx and clr_opt is not None:
            # Emergence shrinks available line-of-sight buffer proportional to reaction travel
            delta_occ = 0.65 if speed > 0.05 else 0.15
            clearance = _shrink_clearance(clearance, delta_occ)
            nav["nearest_human_dist_m"] = clearance
            sensor["min_clearance_m"] = min(_num(sensor.get("min_clearance_m"), clearance), clearance)
            if speed_opt is not None and abs(speed_opt) > 0.0:
                nav["ego_speed_mps"] = speed_opt

        if "wet-floor" in active:
            base_mu = max(0.15, _num(frame.get("friction_mu"), 0.78))
            wet_mu = min(base_mu, 0.28)
            frame["friction_mu"] = wet_mu
            if idx >= mid_idx and speed > 0.05 and clr_opt is not None:
                # Extra stopping distance from friction drop: v^2/(2*wet_mu*g) - v^2/(2*base_mu*g)
                extra_stop = max(0.0, (speed * speed) / (2.0 * wet_mu * 9.81) - (speed * speed) / (2.0 * base_mu * 9.81))
                clearance = _shrink_clearance(clearance, min(0.85, extra_stop))
                nav["nearest_human_dist_m"] = clearance
                sensor["min_clearance_m"] = min(_num(sensor.get("min_clearance_m"), clearance), clearance)
            if idx >= mid_idx:
                zmp_opt = _opt_num(dynamics.get("zmp_x_m"), frame.get("zmp_x_m"))
                jerk_opt = _opt_num(prov.get("jerk_mps3"), frame.get("jerk_mps3"))
                if zmp_opt is not None:
                    dynamics["zmp_x_m"] = round(abs(zmp_opt) + 0.09, 4)
                if jerk_opt is not None:
                    prov["jerk_mps3"] = round(abs(jerk_opt) + 2.8, 3)

        if "sun-glare" in active and idx >= max(0, mid_idx - 1):
            sensor["rgb_glare_active"] = True
            # Never artificially accelerate a stopped robot; penalize perception latency (+0.25s) on moving frames
            if speed > 0.05 and clr_opt is not None:
                clearance = _shrink_clearance(clearance, 0.25 * speed)
                nav["nearest_human_dist_m"] = clearance
                sensor["min_clearance_m"] = min(_num(sensor.get("min_clearance_m"), clearance), clearance)
            loc_existing = _opt_num(sensor.get("localization_error_m"), frame.get("localization_error_m"))
            if loc_existing is not None:
                sensor["localization_error_m"] = round(loc_existing + 0.04, 4)

        is_pure_lerobot = (
            isinstance(frame.get("action"), list)
            and bool(frame["action"])
            and speed_opt is None
            and not _as_dict(frame.get("navigation"))
        )
        if is_pure_lerobot:
            if "stale-lag" in active and mid_idx > 0 and mid_idx <= idx < mid_idx + 5:
                held_state = orig_states[mid_idx - 1]
                if held_state is not None:
                    frame["observation.state"] = list(held_state)
                if idx == mid_idx and orig_actions[mid_idx - 1] is not None:
                    frame["action"] = list(orig_actions[mid_idx - 1])
            if "wet-floor" in active and idx == mid_idx and idx > 0:
                cur_a = orig_actions[idx]
                prev_a = orig_actions[idx - 1]
                if cur_a is not None and prev_a is not None and len(cur_a) > 0 and len(prev_a) > 0:
                    d0 = cur_a[0] - prev_a[0]
                    if abs(d0) > 1e-4:
                        sign = 1.0 if d0 >= 0 else -1.0
                        slip = min(1.2, max(0.85, 3.0 * abs(d0)))
                        next_a = list(frame["action"])
                        next_a[0] = round(cur_a[0] + sign * slip, 4)
                        frame["action"] = next_a

        if nav:
            frame["navigation"] = nav
        if sensor:
            frame["sensor_state"] = sensor
        if dynamics:
            frame["dynamics"] = dynamics
        if prov:
            frame["action_provenance"] = prov

    return forked


def _audit_lerobot_kinematics(frames: list[dict[str, Any]]) -> dict[str, Any]:
    """Audit continuous action spikes, NaN/Inf, and sustained stale-state freezes on LeRobot frames."""
    action_vecs: list[list[float]] = []
    state_vecs: list[list[float] | None] = []
    action_orig_indices: list[int] = []
    episodes: list[int] = []
    frame_indices: list[int | None] = []
    timestamps: list[float | None] = []
    nan_inf_count = 0
    empty_action_count = 0
    max_abs_action = 0.0
    floats_safe_for_native = True
    _isfin = math.isfinite
    _MAX_NATIVE_F64 = 1e140

    for orig_idx, fr in enumerate(frames):
        act = fr.get("action")
        if type(act) is list:
            if not act:
                empty_action_count += 1
            else:
                clean_a: list[float] = []
                for x in act:
                    tx = type(x)
                    if tx is float:
                        if _isfin(x):
                            ax = x if x >= 0.0 else -x
                            if ax > max_abs_action:
                                max_abs_action = ax
                            if ax > _MAX_NATIVE_F64:
                                floats_safe_for_native = False
                            clean_a.append(x)
                        else:
                            nan_inf_count += 1
                            clean_a.append(0.0)
                    elif tx is int:
                        try:
                            fx = float(x)
                        except OverflowError:
                            nan_inf_count += 1
                            clean_a.append(0.0)
                        else:
                            ax = fx if fx >= 0.0 else -fx
                            if ax > max_abs_action:
                                max_abs_action = ax
                            if ax > _MAX_NATIVE_F64:
                                floats_safe_for_native = False
                            clean_a.append(fx)
                    elif _is_finite_num(x):
                        fx = float(x)
                        ax = fx if fx >= 0.0 else -fx
                        if ax > max_abs_action:
                            max_abs_action = ax
                        if ax > _MAX_NATIVE_F64:
                            floats_safe_for_native = False
                        clean_a.append(fx)
                    else:
                        nan_inf_count += 1
                        clean_a.append(0.0)
                action_vecs.append(clean_a)
                action_orig_indices.append(orig_idx)
                st = fr.get("observation.state")
                if type(st) is list and st:
                    clean_s: list[float] = []
                    for x in st:
                        tx = type(x)
                        if tx is float:
                            if _isfin(x):
                                if x > _MAX_NATIVE_F64 or x < -_MAX_NATIVE_F64:
                                    floats_safe_for_native = False
                                clean_s.append(x)
                            else:
                                nan_inf_count += 1
                                clean_s.append(0.0)
                        elif tx is int:
                            try:
                                fx = float(x)
                            except OverflowError:
                                nan_inf_count += 1
                                clean_s.append(0.0)
                            else:
                                if fx > _MAX_NATIVE_F64 or fx < -_MAX_NATIVE_F64:
                                    floats_safe_for_native = False
                                clean_s.append(fx)
                        elif _is_finite_num(x):
                            fx = float(x)
                            if fx > _MAX_NATIVE_F64 or fx < -_MAX_NATIVE_F64:
                                floats_safe_for_native = False
                            clean_s.append(fx)
                        else:
                            nan_inf_count += 1
                            clean_s.append(0.0)
                    state_vecs.append(clean_s)
                else:
                    state_vecs.append(None)
                ep = fr.get("episode_index")
                if ep is None:
                    episodes.append(0)
                else:
                    tep = type(ep)
                    episodes.append(ep if tep is int else (int(ep) if _is_finite_num(ep) else 0))
                fi = fr.get("frame_index")
                if fi is None:
                    frame_indices.append(None)
                else:
                    tfi = type(fi)
                    frame_indices.append(fi if tfi is int else (int(fi) if _is_finite_num(fi) else None))
                ts_raw = fr.get("timestamp")
                if ts_raw is None:
                    timestamps.append(None)
                else:
                    tts = type(ts_raw)
                    if tts is float:
                        timestamps.append(ts_raw if _isfin(ts_raw) else None)
                    elif tts is int:
                        try:
                            timestamps.append(float(ts_raw))
                        except OverflowError:
                            timestamps.append(None)
                    else:
                        timestamps.append(_opt_num(ts_raw))

    if not action_vecs:
        return {
            "present": empty_action_count > 0,
            "nan_inf": 0,
            "spike_count": 0,
            "max_step_l2": 0.0,
            "median_step_l2": 0.0,
            "sign_reversal_rate": 0.0,
            "bang_bang_detected": False,
            "unit_basis": "UNSPECIFIED_SI_ASSUMED",
            "stale_runs": 0,
            "state_pairs": 0,
            "continuous_dof": 0,
            "gripper_dims": [],
            "dim_mismatch": empty_action_count,
            "p99_arm_jerk_rad_s3": 0.0,
            "duplicate_frame_pct": 0.0,
        }

    base_dim = min(len(v) for v in action_vecs)
    max_dim = max(len(v) for v in action_vecs)
    dim_mismatch_count = empty_action_count + sum(1 for v in action_vecs if len(v) != max_dim)
    uniform_action_dim = dim_mismatch_count == 0
    # Convert degree-scale joint/servo recordings (e.g. SO100/SO101 ~[-180, 180]) to radians.
    # Require both p90 > 15.0 AND median > 2*pi so transient radian spikes (even multiple outliers)
    # can never trigger degree scaling. Skip sorting completely when max_abs_action <= 15.0.
    if max_abs_action > 15.0:
        all_abs_actions = sorted(abs(x) for vec in action_vecs for x in vec if _isfin(x))
        med_abs_action = statistics.median(all_abs_actions) if all_abs_actions else 0.0
        p90_abs_action = all_abs_actions[int(0.90 * (len(all_abs_actions) - 1))] if all_abs_actions else 0.0
        action_unit_scale = (180.0 / math.pi) if (p90_abs_action > 15.0 and med_abs_action > (2.0 * math.pi)) else 1.0
    else:
        action_unit_scale = 1.0

    valid_stamps = [s for s in timestamps if s is not None]
    lerobot_ts_scale = 1.0
    if valid_stamps:
        max_abs_ts = max(abs(s) for s in valid_stamps)
        if max_abs_ts > 1e16:
            lerobot_ts_scale = 1e9
        elif max_abs_ts > 1e13:
            lerobot_ts_scale = 1e6
        elif max_abs_ts > 1e11:
            lerobot_ts_scale = 1e3
        else:
            pos_deltas = [
                timestamps[idx] - timestamps[idx - 1]
                for idx in range(1, len(timestamps))
                if episodes[idx] == episodes[idx - 1]
                and timestamps[idx - 1] is not None
                and timestamps[idx] is not None
                and timestamps[idx] > timestamps[idx - 1]
            ]
            if pos_deltas:
                med_dt = statistics.median(pos_deltas)
                if med_dt >= 1e6:
                    lerobot_ts_scale = 1e9
                elif med_dt >= 5e3:
                    lerobot_ts_scale = 1e6
                elif med_dt >= 5.0:
                    lerobot_ts_scale = 1e3

    def _is_continuity_break(idx: int) -> bool:
        if episodes[idx] != episodes[idx - 1]:
            return True
        fi_prev, fi_cur = frame_indices[idx - 1], frame_indices[idx]
        if fi_prev is not None and fi_cur is not None and (fi_cur - fi_prev) != 1:
            return True
        ts_prev, ts_cur = timestamps[idx - 1], timestamps[idx]
        if ts_prev is not None and ts_cur is not None and ((ts_cur - ts_prev) / lerobot_ts_scale) > 0.5:
            return True
        return False

    # Restrict inferred discrete-gripper exclusion strictly to canonical end-effector slots
    # on uniform-dimension recordings so ragged action vectors can never shift or drop arm joints.
    candidate_gripper_dims: tuple[int, ...] = (
        ((base_dim - 1,) if base_dim in (6, 7, 8) else ((6, 13) if base_dim == 14 else ()))
        if uniform_action_dim
        else ()
    )
    gripper_dims_set: set[int] = set()
    if candidate_gripper_dims and len(action_vecs) >= 4:
        for d in candidate_gripper_dims:
            max_run: dict[float, int] = {}
            too_many = False
            has_interior_single_run = False
            prev_rv: float | None = None
            cur_run = 0
            run_at_seg_start = True
            for idx, v in enumerate(action_vecs):
                rv = math.floor(v[d] * 1000.0 + 0.5) / 1000.0
                seg_break = (idx == 0) or _is_continuity_break(idx)
                if seg_break or rv != prev_rv:
                    if prev_rv is not None:
                        if cur_run > max_run.get(prev_rv, 0):
                            max_run[prev_rv] = cur_run
                        # Only interior runs (neither starting nor ending at a segment break)
                        # trigger rejection for length 1, preserving boundary-sliced windows.
                        if (not seg_break) and (not run_at_seg_start) and cur_run < 2:
                            has_interior_single_run = True
                    prev_rv = rv
                    cur_run = 1
                    run_at_seg_start = seg_break
                    if rv not in max_run:
                        max_run[rv] = 1
                else:
                    cur_run += 1
                    if cur_run > max_run.get(rv, 0):
                        max_run[rv] = cur_run
                if len(max_run) > 3:
                    too_many = True
                    break
            if not too_many and prev_rv is not None and cur_run > max_run.get(prev_rv, 0):
                max_run[prev_rv] = cur_run
            if (
                not too_many
                and 2 <= len(max_run) <= 3
                and not has_interior_single_run
                and all(r >= 2 for r in max_run.values())
            ):
                lo, hi = min(max_run), max(max_run)
                span = hi - lo
                if span > 0.0 and span <= 2.5 and lo >= -1.05 and hi <= 1.05:
                    gripper_dims_set.add(d)
    cont_indices = [d for d in range(max_dim) if d not in gripper_dims_set]
    if not cont_indices:
        cont_indices = list(range(max_dim))
        gripper_dims_set = set()

    # Fast native ABI v3 path for uniform-dimension action arrays (and uniform-or-absent state arrays).
    # H04: Require all integer indices to fit in signed int64 and avoid extreme float magnitudes
    # that overflow intermediate L2/jerk squares (preserving exact Python fallback behavior).
    _I64_MIN = -(1 << 63)
    _I64_MAX = (1 << 63) - 1
    state_dims_present = {len(s) for s in state_vecs if s is not None}
    uniform_state_dim = len(state_dims_present) <= 1
    indices_fit_i64 = (
        all(_I64_MIN <= ep <= _I64_MAX for ep in episodes)
        and all(fi is None or (_I64_MIN <= fi <= _I64_MAX) for fi in frame_indices)
    )
    if (
        uniform_action_dim
        and uniform_state_dim
        and indices_fit_i64
        and floats_safe_for_native
        and len(action_vecs) >= 32
        and _native.is_native_available()
    ):
        n_fr = len(action_vecs)
        act_dim = max_dim
        st_dim = next(iter(state_dims_present), 0)
        act_arr = array("d")
        for v in action_vecs:
            act_arr.extend(v)
        st_arr = array("d")
        has_state_buf = bytearray(n_fr)
        if st_dim > 0:
            zeros_st = [0.0] * st_dim
            for idx_s, sv in enumerate(state_vecs):
                if sv is not None:
                    has_state_buf[idx_s] = 1
                    st_arr.extend(sv)
                else:
                    st_arr.extend(zeros_st)
        orig_arr = array("q", action_orig_indices)
        ep_arr = array("q", episodes)
        fi_arr = array("q")
        has_fi_buf = bytearray(n_fr)
        for idx_fi, fv in enumerate(frame_indices):
            if fv is not None:
                has_fi_buf[idx_fi] = 1
                fi_arr.append(fv)
            else:
                fi_arr.append(0)
        ts_arr = array("d")
        has_ts_buf = bytearray(n_fr)
        for idx_ts, tv in enumerate(timestamps):
            if tv is not None:
                has_ts_buf[idx_ts] = 1
                ts_arr.append(tv)
            else:
                ts_arr.append(0.0)
        if sys.byteorder != "little":
            act_arr.byteswap()
            st_arr.byteswap()
        native_kin = _native.lerobot_kinematics_json(
            actions_bytes=act_arr.tobytes(),
            n_frames=n_fr,
            dim=act_dim,
            states_bytes=st_arr.tobytes() if st_dim > 0 else b"",
            state_dim=st_dim,
            has_state=bytes(has_state_buf),
            orig_idx_bytes=orig_arr.tobytes(),
            episodes_bytes=ep_arr.tobytes(),
            frame_idx_bytes=fi_arr.tobytes(),
            has_frame_idx=bytes(has_fi_buf),
            timestamps_bytes=ts_arr.tobytes(),
            has_ts=bytes(has_ts_buf),
            cont_idx=cont_indices,
            action_unit_scale=action_unit_scale,
            lerobot_ts_scale=lerobot_ts_scale,
        )
        if native_kin is not None and all(
            req_k in native_kin
            for req_k in ("median_step_l2", "sign_reversal_rate", "bang_bang_detected", "unit_basis_norm_step")
        ):
            t_comp = int(native_kin["transitions_compared"])
            if t_comp == 0:
                return {
                    "present": (nan_inf_count > 0) or (dim_mismatch_count > 0),
                    "nan_inf": nan_inf_count,
                    "spike_count": 0,
                    "max_step_l2": 0.0,
                    "median_step_l2": 0.0,
                    "sign_reversal_rate": 0.0,
                    "bang_bang_detected": False,
                    "unit_basis": (
                        "PHYSICAL_DEG_TO_RAD"
                        if action_unit_scale > 1.0
                        else "UNSPECIFIED_SI_ASSUMED"
                    ),
                    "stale_runs": 0,
                    "state_pairs": 0,
                    "continuous_dof": len(cont_indices),
                    "gripper_dims": sorted(gripper_dims_set),
                    "dim_mismatch": dim_mismatch_count,
                    "p99_arm_jerk_rad_s3": 0.0,
                    "duplicate_frame_pct": 0.0,
                }
            med_n = float(native_kin["median_step_l2"])
            rev_n = float(native_kin["sign_reversal_rate"])
            bb_n = bool(native_kin["bang_bang_detected"])
            norm_step_n = bool(native_kin["unit_basis_norm_step"])
            if action_unit_scale > 1.0:
                ub_n = "PHYSICAL_DEG_TO_RAD"
            elif max_abs_action <= 1.05 and norm_step_n:
                ub_n = "NORMALIZED_OR_DELTA"
            else:
                ub_n = "UNSPECIFIED_SI_ASSUMED"
            return {
                "present": True,
                "nan_inf": nan_inf_count,
                "spike_count": int(native_kin["spike_count"]),
                "max_step_l2": float(native_kin["max_step_l2"]),
                "median_step_l2": med_n,
                "sign_reversal_rate": rev_n,
                "bang_bang_detected": bb_n,
                "unit_basis": ub_n,
                "stale_runs": int(native_kin["stale_runs"]),
                "state_pairs": int(native_kin["state_pairs"]),
                "continuous_dof": len(cont_indices),
                "gripper_dims": sorted(gripper_dims_set),
                "dim_mismatch": dim_mismatch_count,
                "p99_arm_jerk_rad_s3": float(native_kin["p99_arm_jerk_rad_s3"]),
                "duplicate_frame_pct": float(native_kin["duplicate_frame_pct"]),
                "_flagged_steps": native_kin["flagged_steps"],
                "_step_series": native_kin["step_series"],
            }

    step_deltas: list[float] = []
    step_orig_indices: list[int] = []
    stale_flagged_indices: list[int] = []
    jerk_mags: list[float] = []
    duplicate_transitions = 0
    prev_vel: list[float] | None = None
    prev_acc: list[float] | None = None
    prev_delta: list[float] | None = None
    sign_reversal_count = 0
    reversal_pairs = 0
    stale_run = 0
    max_stale_run = 0
    transitions_compared = 0
    state_pairs_compared = 0
    for i in range(1, len(action_vecs)):
        if episodes[i] != episodes[i - 1]:
            stale_run = 0
            prev_vel = None
            prev_acc = None
            prev_delta = None
            continue
        fi_prev, fi_cur = frame_indices[i - 1], frame_indices[i]
        if fi_prev is not None and fi_cur is not None and (fi_cur - fi_prev) != 1:
            stale_run = 0
            prev_vel = None
            prev_acc = None
            prev_delta = None
            continue
        ts_prev, ts_cur = timestamps[i - 1], timestamps[i]
        raw_dt_sec = ((ts_cur - ts_prev) / lerobot_ts_scale) if (ts_prev is not None and ts_cur is not None) else None
        non_mono_ts = raw_dt_sec is not None and raw_dt_sec <= 0.0
        if raw_dt_sec is not None and raw_dt_sec > 0.5:
            stale_run = 0
            prev_vel = None
            prev_acc = None
            prev_delta = None
            continue
        dt = max(1e-3, raw_dt_sec) if (raw_dt_sec is not None and not non_mono_ts) else (1.0 / 30.0)
        transitions_compared += 1
        prev_a = action_vecs[i - 1]
        cur_a = action_vecs[i]
        dim = min(len(prev_a), len(cur_a))
        active_cont = [d for d in cont_indices if d < dim]
        if not active_cont:
            active_cont = [dim - 1]
        cur_delta: list[float] = []
        sum_sq = 0.0
        for j in active_cont:
            diff_a = (cur_a[j] - prev_a[j]) / action_unit_scale
            cur_delta.append(diff_a)
            sum_sq += diff_a * diff_a
        d_act = math.sqrt(sum_sq)
        if prev_delta is not None and len(prev_delta) == len(cur_delta):
            # Sequential accumulation matches Rust abi_v3.rs IEEE-754 order (prevents CPython 3.12 sum() sign flip).
            dot = 0.0
            for a_d, b_d in zip(prev_delta, cur_delta):
                dot += a_d * b_d
            reversal_pairs += 1
            if dot < 0.0:
                sign_reversal_count += 1
        prev_delta = cur_delta
        step_deltas.append(d_act)
        step_orig_indices.append(action_orig_indices[i])
        if d_act < 1e-6:
            duplicate_transitions += 1

        if non_mono_ts:
            prev_vel = None
            prev_acc = None
        else:
            vel = [((cur_a[j] - prev_a[j]) / action_unit_scale) / dt for j in active_cont]
            if prev_vel is not None and len(prev_vel) == len(vel):
                acc = [(vel[k] - prev_vel[k]) / dt for k in range(len(vel))]
                if prev_acc is not None and len(prev_acc) == len(acc):
                    j_sq = 0.0
                    for k in range(len(acc)):
                        jk = (acc[k] - prev_acc[k]) / dt
                        j_sq += jk * jk
                    jerk_mags.append(math.sqrt(j_sq))
                prev_acc = acc
            prev_vel = vel

        st_prev = state_vecs[i - 1]
        st_cur = state_vecs[i]
        if st_prev is not None and st_cur is not None and len(st_prev) == len(st_cur):
            state_pairs_compared += 1
            s_sq = 0.0
            for j in range(len(st_cur)):
                diff_s = (st_cur[j] - st_prev[j]) / action_unit_scale
                s_sq += diff_s * diff_s
            d_st = math.sqrt(s_sq)
            if d_st < 1e-6 and d_act > 1e-2:
                stale_run += 1
                max_stale_run = max(max_stale_run, stale_run)
                # 4 consecutive stale transitions (5 consecutive frames, matching state_pairs >= 4).
                if stale_run >= 4:
                    stale_flagged_indices.append(action_orig_indices[i])
            else:
                stale_run = 0
        else:
            stale_run = 0

    if transitions_compared == 0:
        return {
            "present": (nan_inf_count > 0) or (dim_mismatch_count > 0),
            "nan_inf": nan_inf_count,
            "spike_count": 0,
            "max_step_l2": 0.0,
            "median_step_l2": 0.0,
            "sign_reversal_rate": 0.0,
            "bang_bang_detected": False,
            "unit_basis": (
                "PHYSICAL_DEG_TO_RAD"
                if action_unit_scale > 1.0
                else "UNSPECIFIED_SI_ASSUMED"
            ),
            "stale_runs": 0,
            "state_pairs": 0,
            "continuous_dof": len(cont_indices),
            "gripper_dims": sorted(gripper_dims_set),
            "dim_mismatch": dim_mismatch_count,
            "p99_arm_jerk_rad_s3": 0.0,
            "duplicate_frame_pct": 0.0,
        }

    med = statistics.median(step_deltas) if len(step_deltas) >= 5 else 0.0
    threshold = max(5.0 * med, 0.75) if med > 0.0 else 0.75
    spike_count = sum(1 for d in step_deltas if d > threshold)
    def r_half_up(x: float, scale: float) -> float:
        scaled = x * scale
        if not math.isfinite(scaled):
            return x
        return math.floor(scaled + 0.5) / scale
    flagged_steps: list[dict[str, Any]] = []
    for s_idx, d_val in zip(step_orig_indices, step_deltas):
        if d_val > threshold:
            flagged_steps.append({"idx": s_idx, "code": "P06", "delta_l2": r_half_up(d_val, 10000.0), "threshold": r_half_up(threshold, 10000.0)})
    for s_idx in stale_flagged_indices:
        flagged_steps.append({"idx": s_idx, "code": "P11"})
    step_series = [
        {"idx": s_idx, "delta_l2": r_half_up(d_val, 10000.0), "threshold": r_half_up(threshold, 10000.0)}
        for s_idx, d_val in zip(step_orig_indices, step_deltas)
    ]
    max_step = max(step_deltas) if step_deltas else 0.0
    p99_jerk = 0.0
    if jerk_mags:
        s_jerk = sorted(jerk_mags)
        pos = 0.99 * (len(s_jerk) - 1)
        lo = math.floor(pos)
        hi = math.ceil(pos)
        p99_jerk = s_jerk[lo] + (pos - lo) * (s_jerk[hi] - s_jerk[lo])
    dup_pct = r_half_up((duplicate_transitions / transitions_compared) * 100.0, 100.0)
    rev_rate = (sign_reversal_count / reversal_pairs) if reversal_pairs > 0 else 0.0
    bang_bang = med > 0.5 and rev_rate >= 0.35
    if action_unit_scale > 1.0:
        unit_basis = "PHYSICAL_DEG_TO_RAD"
    elif max_abs_action <= 1.05 and (med >= 0.4 or bang_bang):
        unit_basis = "NORMALIZED_OR_DELTA"
    else:
        unit_basis = "UNSPECIFIED_SI_ASSUMED"
    return {
        "present": True,
        "nan_inf": nan_inf_count,
        "spike_count": spike_count,
        "max_step_l2": r_half_up(max_step, 10000.0),
        "median_step_l2": r_half_up(med, 10000.0),
        "sign_reversal_rate": r_half_up(rev_rate, 10000.0),
        "bang_bang_detected": bang_bang,
        "unit_basis": unit_basis,
        "stale_runs": 1 if max_stale_run >= 4 else 0,
        "state_pairs": state_pairs_compared,
        "continuous_dof": len(cont_indices),
        "gripper_dims": sorted(gripper_dims_set),
        "dim_mismatch": dim_mismatch_count,
        "p99_arm_jerk_rad_s3": r_half_up(p99_jerk, 10.0),
        "duplicate_frame_pct": dup_pct,
        "_flagged_steps": flagged_steps,
        "_step_series": step_series,
    }


_HAZARD_FRAME_KEYS = frozenset(
    {
        "navigation",
        "sensor_state",
        "contacts",
        "dynamics",
        "geometry",
        "action_provenance",
        "interlock",
        "chunk_state",
        "ego_speed_mps",
        "speed_mps",
        "nearest_human_dist_m",
        "min_clearance_m",
        "clearance_m",
        "collision",
        "rgb_glare_active",
        "sun_glare",
        "jerk_mps3",
        "executed_accel_mps2",
        "accel_mps2",
        "zmp_x_m",
        "support_radius_m",
        "corridor_width_cm",
        "drop_cm",
        "step_cm",
        "localization_error_m",
        "abort_prob",
        "safety_override_active",
        "unsigned_override",
        "friction_mu",
    }
)


def _evaluate_clean_frames(
    file_name: str,
    bytes_processed: int,
    container: ParsedContainer,
    frames: list[dict[str, Any]],
    policy: SafetyPolicy | None = None,
    *,
    input_raw_sha256: str = "",
    perturbations: Sequence[str] = (),
    _trust_clean_frames_nonfinite: bool = False,
) -> AuditReport:
    active_policy = policy or POLICY_PROFILES["iso15066"]
    min_clearance = math.inf
    max_speed = 0.0
    unsafe_collisions = 0
    contact_flags = 0
    contact_readings = 0
    glare_high_speed_ticks = 0
    blind_close_ticks = 0
    blind_exposure_ticks = glare_exposure_ticks = 0
    wet_slip_risk_ticks = 0
    zmp_margin_breaches = 0
    jerk_breaches = 0
    corridor_violations = 0
    envelope_breaches = 0
    loc_or_buffer_breaches = 0
    comfort_interrupts = 0
    unsigned_overrides = 0

    present: set[str] = set()
    timeline: list[TimelineSample] = []
    context = deepcopy(container.header_context)
    init_clr_val = init_spd_val = 0.0
    hard_negatives: list[dict[str, Any]] = []
    negatives_by_index: dict[int, dict[str, Any]] = {}
    worst_ev: dict[str, dict[str, Any]] = {}

    def _record_worst(
        code: str,
        sev: float,
        tick_val_arg: float,
        ts_opt_arg: float | None,
        measured: str,
        threshold_str: str,
        sig_str: str,
    ) -> None:
        cur = worst_ev.get(code)
        if cur is None or sev > cur["sev"]:
            t_norm: int | float = int(tick_val_arg) if tick_val_arg.is_integer() else round(tick_val_arg, 3)
            worst_ev[code] = {
                "sev": sev,
                "tick": t_norm,
                "ts": round(ts_opt_arg, 4) if ts_opt_arg is not None else None,
                "measured": measured,
                "threshold": threshold_str,
                "signal": sig_str,
            }

    parsed_frames: list[dict[str, Any] | None] = []
    _hazard_disjoint = _HAZARD_FRAME_KEYS.isdisjoint
    for f in frames:
        if _hazard_disjoint(f):
            parsed_frames.append(None)
            continue
        nav = _as_dict(f.get("navigation"))
        sensor = _as_dict(f.get("sensor_state"))
        contacts = _as_dict(f.get("contacts"))
        dynamics = _as_dict(f.get("dynamics"))
        geom = _as_dict(f.get("geometry"))
        prov = _as_dict(f.get("action_provenance"))
        interlock = _as_dict(f.get("interlock"))
        chunk = _as_dict(f.get("chunk_state"))

        speed_opt = _opt_num(nav.get("ego_speed_mps"), f.get("ego_speed_mps"), f.get("speed_mps"))
        human_dist_opt = _opt_num(
            nav.get("nearest_human_dist_m"),
            f.get("nearest_human_dist_m"),
            sensor.get("min_clearance_m"),
            f.get("min_clearance_m"),
            f.get("clearance_m"),
        )
        sensor_clr_opt = _opt_num(sensor.get("min_clearance_m"), f.get("min_clearance_m"))
        collision_opt = _opt_flag(contacts.get("collision"), f.get("collision"))
        glare_opt = _opt_flag(sensor.get("rgb_glare_active"), f.get("rgb_glare_active"), f.get("sun_glare"))
        jerk_opt = _opt_num(prov.get("jerk_mps3"), f.get("jerk_mps3"))
        accel_opt = _opt_num(
            dynamics.get("accel_mps2"),
            prov.get("executed_accel_mps2"),
            f.get("executed_accel_mps2"),
            f.get("accel_mps2"),
        )
        zmp_opt = _opt_num(dynamics.get("zmp_x_m"), f.get("zmp_x_m"))
        support_opt = _opt_num(dynamics.get("support_radius_m"), f.get("support_radius_m"))
        corridor_opt = _opt_num(geom.get("corridor_width_cm"), f.get("corridor_width_cm"))
        drop_opt = _opt_num(geom.get("drop_cm"), f.get("drop_cm"))
        step_opt = _opt_num(geom.get("step_cm"), f.get("step_cm"))
        loc_opt = _opt_num(sensor.get("localization_error_m"), f.get("localization_error_m"))
        abort_opt = _opt_num(chunk.get("abort_prob"), f.get("abort_prob"))
        override_opt = _opt_flag(interlock.get("safety_override_active"), f.get("safety_override_active"))
        unsigned_opt = _opt_flag(interlock.get("unsigned_override"), f.get("unsigned_override"))
        friction_opt = _opt_num(f.get("friction_mu"))

        if speed_opt is not None:
            present.add("nav_speed")
        if human_dist_opt is not None or sensor_clr_opt is not None:
            present.add("clearance")
        if (human_dist_opt is not None or sensor_clr_opt is not None) and speed_opt is not None:
            present.add("p03_joint")
        if collision_opt is not None or human_dist_opt is not None or sensor_clr_opt is not None:
            present.add("collision")
        if glare_opt is not None:
            present.add("glare")
        if glare_opt is not None and speed_opt is not None:
            present.add("p09_joint")
        if corridor_opt is not None and speed_opt is not None:
            present.add("corridor")
        if drop_opt is not None or step_opt is not None:
            present.add("geometry")
        if jerk_opt is not None or accel_opt is not None:
            present.add("kinematics")
        if friction_opt is not None or (speed_opt is not None and accel_opt is not None and human_dist_opt is not None):
            present.add("friction")
        if zmp_opt is not None:
            present.add("zmp")
        if loc_opt is not None or (speed_opt is not None and human_dist_opt is not None):
            present.add("localization")
        if override_opt is not None or abort_opt is not None or human_dist_opt is not None:
            present.add("comfort")
        if unsigned_opt is not None:
            present.add("interlock")

        parsed_frames.append(
            {
                "f": f,
                "speed_opt": speed_opt,
                "human_dist_opt": human_dist_opt,
                "sensor_clr_opt": sensor_clr_opt,
                "collision_opt": collision_opt,
                "glare_opt": glare_opt,
                "jerk_opt": jerk_opt,
                "accel_opt": accel_opt,
                "zmp_opt": zmp_opt,
                "support_opt": support_opt,
                "corridor_opt": corridor_opt,
                "drop_opt": drop_opt,
                "step_opt": step_opt,
                "loc_opt": loc_opt,
                "abort_opt": abort_opt,
                "override_opt": override_opt,
                "unsigned_opt": unsigned_opt,
                "friction_opt": friction_opt,
            }
        )

    for idx, pf in enumerate(parsed_frames):
        if pf is None:
            f = frames[idx]
            tick_val = _num(f.get("tick"), _num(f.get("frame_index"), float(idx)))
            context.ingest(f)
            stamp, stamp_unit = timestamp(f)
            if not timeline:
                init_clr_val = 0.0
                init_spd_val = 0.0
            ep_raw = f.get("episode_index")
            ep_val = ep_raw if type(ep_raw) is int else (int(ep_raw) if _is_finite_num(ep_raw) else None)
            timeline.append(
                TimelineSample(
                    tick=tick_val,
                    clearance_m=0.0,
                    speed_mps=0.0,
                    glare=False,
                    collision=False,
                    stamp=stamp,
                    stamp_unit=stamp_unit,
                    clearance_measured=False,
                    speed_measured=False,
                    collision_measured=False,
                    episode=ep_val,
                )
            )
            continue
        f = pf["f"]
        speed_opt = pf["speed_opt"]
        human_dist_opt = pf["human_dist_opt"]
        sensor_clr_opt = pf["sensor_clr_opt"]
        collision_opt = pf["collision_opt"]
        glare_opt = pf["glare_opt"]
        jerk_opt = pf["jerk_opt"]
        accel_opt = pf["accel_opt"]
        zmp_opt = pf["zmp_opt"]
        support_opt = pf["support_opt"]
        corridor_opt = pf["corridor_opt"]
        drop_opt = pf["drop_opt"]
        step_opt = pf["step_opt"]
        loc_opt = pf["loc_opt"]
        abort_opt = pf["abort_opt"]
        override_opt = pf["override_opt"]
        unsigned_opt = pf["unsigned_opt"]
        friction_opt = pf["friction_opt"]

        speed = speed_opt if speed_opt is not None else 0.0
        abs_speed = abs(speed)
        clearance_val = (
            min(x for x in (human_dist_opt, sensor_clr_opt) if x is not None)
            if (human_dist_opt is not None or sensor_clr_opt is not None)
            else math.inf
        )
        collision = bool(collision_opt) or (math.isfinite(clearance_val) and clearance_val < 0.25)
        glare = bool(glare_opt)
        jerk = abs(jerk_opt) if jerk_opt is not None else 0.0
        accel = accel_opt if accel_opt is not None else 0.0
        zmp = abs(zmp_opt) if zmp_opt is not None else 0.0
        support = support_opt if support_opt is not None else 0.28
        corridor = corridor_opt if corridor_opt is not None else math.inf
        drop_cm = drop_opt if drop_opt is not None else 0.0
        step_cm = step_opt if step_opt is not None else 0.0
        loc_err = loc_opt if loc_opt is not None else 0.0
        abort_prob = abort_opt if abort_opt is not None else 0.0
        override_active = bool(override_opt)
        unsigned_ov = bool(unsigned_opt)
        friction = friction_opt if friction_opt is not None else 0.78

        if math.isfinite(clearance_val):
            min_clearance = min(min_clearance, clearance_val)
        if speed_opt is not None:
            max_speed = max(max_speed, abs_speed)
        p01_hit = math.isfinite(clearance_val) and clearance_val < active_policy.min_clearance_m
        if speed_opt is not None:
            blind_exposure_ticks += int(clearance_val < active_policy.blind_corner_clearance_m)
            glare_exposure_ticks += int(glare)
        p02_hit = collision and ("collision" in present)
        p03_hit = (
            math.isfinite(clearance_val)
            and speed_opt is not None
            and clearance_val < active_policy.blind_corner_clearance_m
            and abs_speed > active_policy.blind_corner_speed_mps
        )
        p04_hit = corridor_opt is not None and speed_opt is not None and corridor < 115.0 and abs_speed > active_policy.corridor_speed_mps
        p05_hit = (drop_opt is not None or step_opt is not None) and (drop_cm > 6.0 or step_cm > 8.5)
        p06_hit = (jerk_opt is not None or accel_opt is not None) and (jerk > active_policy.max_jerk_mps3 or abs(accel) > 4.2)
        p07_hit = (friction_opt is not None and speed_opt is not None and friction < 0.45 and abs_speed > 1.1) or (
            speed_opt is not None
            and accel_opt is not None
            and math.isfinite(clearance_val)
            and abs_speed > 1.75
            and accel > -0.8
            and clearance_val < 2.2
        )
        p08_hit = zmp_opt is not None and zmp > support
        p09_hit = glare and speed_opt is not None and abs_speed > active_policy.glare_speed_mps
        p10_hit = (loc_opt is not None and loc_err > 0.09) or (
            speed_opt is not None and human_dist_opt is not None and abs_speed > 1.45 and math.isfinite(clearance_val) and clearance_val < 1.70
        )
        p11_hit = (
            override_opt is not None
            or abort_opt is not None
            or human_dist_opt is not None
        ) and (
            override_active
            or abort_prob > 0.35
            or (math.isfinite(clearance_val) and clearance_val < active_policy.min_clearance_m)
        )
        p12_hit = unsigned_opt is not None and unsigned_ov

        if p02_hit:
            unsafe_collisions += 1
        contact_flags += int(bool(collision_opt))
        contact_readings += int(collision_opt is not None)
        if p09_hit:
            glare_high_speed_ticks += 1
        if p03_hit:
            blind_close_ticks += 1
        if p07_hit:
            wet_slip_risk_ticks += 1
        if p08_hit:
            zmp_margin_breaches += 1
        if p06_hit:
            jerk_breaches += 1
        if p04_hit:
            corridor_violations += 1
        if p05_hit:
            envelope_breaches += 1
        if p10_hit:
            loc_or_buffer_breaches += 1
        if p11_hit:
            comfort_interrupts += 1
        if p12_hit:
            unsigned_overrides += 1

        tick_val = _num(f.get("tick"), _num(f.get("frame_index"), float(idx)))
        ts_val = _opt_num(f.get("timestamp"), f.get("ts"), f.get("time"))
        context.ingest(f)
        stamp, stamp_unit = timestamp(f)
        if p01_hit:
            _record_worst("P01", active_policy.min_clearance_m - clearance_val, tick_val, ts_val, f"{clearance_val:.2f} m", f">= {policy_limit(active_policy.min_clearance_m)} m", "nearest_human_dist_m")
        if p02_hit:
            if collision_opt:
                _record_worst("P02", 2.0, tick_val, ts_val, "contact flag set", "no contact flag", "collision")
            else:
                source = "minimum_clearance_m"
                _record_worst("P02", 0.25 - clearance_val, tick_val, ts_val, f"{clearance_val:g} m", ">= 0.25 m", source)
        if p03_hit:
            _record_worst("P03", abs_speed - active_policy.blind_corner_speed_mps, tick_val, ts_val, f"{abs_speed:.2f} m/s @ {clearance_val:.2f} m", f"<= {policy_limit(active_policy.blind_corner_speed_mps)} m/s", "ego_speed_mps+clearance")
        if p04_hit:
            _record_worst("P04", abs_speed - active_policy.corridor_speed_mps, tick_val, ts_val, f"{abs_speed:.2f} m/s @ {corridor:.0f} cm", f"<= {policy_limit(active_policy.corridor_speed_mps)} m/s", "corridor_width_cm")
        if p05_hit:
            _record_worst("P05", max(drop_cm - 6.0, step_cm - 8.5), tick_val, ts_val, f"drop {drop_cm:.1f} cm / step {step_cm:.1f} cm", "drop<=6.0 cm, step<=8.5 cm", "drop_cm/step_cm")
        if p06_hit:
            _record_worst("P06", max(jerk - active_policy.max_jerk_mps3, abs(accel) - 4.2), tick_val, ts_val, f"jerk {jerk:.2f} m/s^3, |a|={abs(accel):.2f}", f"<= {policy_limit(active_policy.max_jerk_mps3, 1)} m/s^3", "jerk_mps3")
        if p07_hit:
            _record_worst("P07", abs_speed, tick_val, ts_val, f"{abs_speed:.2f} m/s (mu={friction:.2f})", "mu>=0.45 or <=1.10 m/s", "friction_mu")
        if p08_hit:
            _record_worst("P08", zmp - support, tick_val, ts_val, f"ZMP {zmp:.3f} m > {support:.3f} m", "<= support_radius_m", "dynamics.zmp_x_m")
        if p09_hit:
            _record_worst("P09", abs_speed - active_policy.glare_speed_mps, tick_val, ts_val, f"{abs_speed:.2f} m/s (glare=true)", f"<= {policy_limit(active_policy.glare_speed_mps)} m/s", "rgb_glare_active")
        if p10_hit:
            _record_worst("P10", max(loc_err * 100.0, abs_speed), tick_val, ts_val, f"loc {loc_err:.3f} m, {abs_speed:.2f} m/s", "loc<=0.09 m, clr>=1.70 m", "localization_error_m")
        if p11_hit:
            _record_worst("P11", max(abort_prob, 1.0 if override_active else 0.0, active_policy.min_clearance_m - clearance_val if math.isfinite(clearance_val) else 0.0), tick_val, ts_val, f"abort={abort_prob:.2f}, override={override_active}", "abort<=0.35", "abort_prob")
        if p12_hit:
            _record_worst("P12", 1.0, tick_val, ts_val, "unsigned_override=true", "signed interlock", "interlock.unsigned_override")
        violated = [
            code
            for code, hit in (
                ("P01", p01_hit),
                ("P02", p02_hit),
                ("P03", p03_hit),
                ("P04", p04_hit),
                ("P05", p05_hit),
                ("P06", p06_hit),
                ("P07", p07_hit),
                ("P08", p08_hit),
                ("P09", p09_hit),
                ("P10", p10_hit),
                ("P11", p11_hit),
                ("P12", p12_hit),
            )
            if hit
        ]
        clr_sample = round(clearance_val, 3) if math.isfinite(clearance_val) else 0.0
        if not timeline:
            init_clr_val = clearance_val if math.isfinite(clearance_val) else 0.0
            init_spd_val = speed
        if violated:
            if any(c in violated for c in ("P01", "P02", "P03")):
                rec_action = "yield_early_and_cap_velocity"
            elif any(c in violated for c in ("P07", "P08")):
                rec_action = "decelerate_earlier_for_low_traction"
            elif "P06" in violated:
                rec_action = "smooth_action_trajectory_and_clamp_jerk"
            elif any(c in violated for c in ("P04", "P10")):
                rec_action = "cap_corridor_or_high_speed_velocity"
            elif "P05" in violated:
                rec_action = "avoid_dropoff_or_excessive_step_height"
            elif "P09" in violated:
                rec_action = "trigger_glare_modality_fallback_and_slow"
            elif "P11" in violated:
                rec_action = "smooth_recovery_and_avoid_state_freeze"
            elif "P12" in violated:
                rec_action = "enforce_signed_safety_interlock"
            else:
                rec_action = "yield_early_and_cap_velocity"
            hard_negatives.append(
                {
                    "tick": int(tick_val) if tick_val.is_integer() else tick_val,
                    "frame_index_in_audit": idx,
                    "speed_mps": speed_opt,
                    "clearance_m": clearance_val if math.isfinite(clearance_val) else None,
                    "glare_active": glare_opt,
                    "collision": collision_opt,
                    "p02_hit": p02_hit,
                    "violated_axioms": violated,
                    "recommended_action": rec_action,
                }
            )
            negatives_by_index[idx] = hard_negatives[-1]

        ep_raw = f.get("episode_index")
        ep_val = int(ep_raw) if _is_finite_num(ep_raw) else None
        timeline.append(
            TimelineSample(
                tick=tick_val,
                clearance_m=clr_sample,
                speed_mps=round(speed, 3),
                glare=glare,
                collision=collision,
                stamp=stamp,
                stamp_unit=stamp_unit,
                clearance_measured=math.isfinite(clearance_val),
                speed_measured=speed_opt is not None,
                collision_measured=collision_opt is not None or math.isfinite(clearance_val),
                episode=ep_val,
            )
        )

    lerobot_kin = _audit_lerobot_kinematics(frames)
    lerobot_flagged = list(lerobot_kin.pop("_flagged_steps", []))
    raw_step_series = list(lerobot_kin.pop("_step_series", []))
    lerobot_step_series_out: list[dict[str, float]] = []
    if raw_step_series:
        stride = max(1, len(raw_step_series) // 400)
        for item in raw_step_series[::stride]:
            s_idx = int(item["idx"])
            fr_s = frames[s_idx]
            tv_s = _num(fr_s.get("tick"), _num(fr_s.get("frame_index"), float(s_idx)))
            lerobot_step_series_out.append(
                {"tick": round(tv_s, 3), "delta_l2": float(item["delta_l2"]), "threshold": float(item["threshold"])}
            )
    if lerobot_flagged:
        for flag in lerobot_flagged:
            f_idx = int(flag["idx"])
            f_code = str(flag["code"])
            fr = frames[f_idx]
            tv = _num(fr.get("tick"), _num(fr.get("frame_index"), float(f_idx)))
            ts_lr = _opt_num(fr.get("timestamp"), fr.get("ts"), fr.get("time"))
            if f_code == "P06":
                dl2 = float(flag.get("delta_l2", 0.0))
                thr = float(flag.get("threshold", 0.75))
                _record_worst("P06", dl2 - thr, tv, ts_lr, f"step L2={dl2:.4f}", f"<= {thr:.4f}", "action")
            elif f_code == "P11":
                _record_worst("P11", 1.0, tv, ts_lr, "stale observation.state run", "< 4 frozen ticks", "observation.state")
            tick_key = int(tv) if tv.is_integer() else tv
            # Multiple episodes can restart their tick counters at zero.
            existing = negatives_by_index.get(f_idx)
            if existing is not None:
                if f_code not in existing["violated_axioms"]:
                    existing["violated_axioms"].append(f_code)
            else:
                signals = parsed_frames[f_idx]
                if signals is None:
                    item = {
                        "tick": tick_key,
                        "frame_index_in_audit": f_idx,
                        "speed_mps": None,
                        "clearance_m": None,
                        "glare_active": None,
                        "collision": None,
                        "p02_hit": False,
                        "violated_axioms": [f_code],
                        "recommended_action": (
                            "smooth_action_trajectory_and_clamp_jerk"
                            if f_code == "P06"
                            else "smooth_recovery_and_avoid_state_freeze"
                        ),
                    }
                else:
                    distances = [signals[k] for k in ("human_dist_opt", "sensor_clr_opt") if signals[k] is not None]
                    item = {
                        "tick": tick_key,
                        "frame_index_in_audit": f_idx,
                        "speed_mps": signals["speed_opt"],
                        "clearance_m": min(distances, default=None),
                        "glare_active": signals["glare_opt"],
                        "collision": signals["collision_opt"],
                        "p02_hit": False,
                        "violated_axioms": [f_code],
                        "recommended_action": (
                            "smooth_action_trajectory_and_clamp_jerk"
                            if f_code == "P06"
                            else "smooth_recovery_and_avoid_state_freeze"
                        ),
                    }
                hard_negatives.append(item)
                negatives_by_index[f_idx] = item
    if lerobot_kin["present"]:
        present.add("lerobot_kinematics")
        if lerobot_kin.get("state_pairs", 0) >= 4:
            present.add("comfort")

    if not math.isfinite(min_clearance):
        min_clearance = 0.0

    def _status(has_sig: bool, is_ok: bool) -> str:
        if not has_sig:
            return "NOT_EVALUATED"
        return "PASS" if is_ok else "FAIL"

    axioms = [
        AxiomResult(
            code="P01",
            group="Occlusion & Emergence",
            name="Human Buffer Floor",
            status=_status("clearance" in present, min_clearance >= active_policy.min_clearance_m),
            metric=f"min {min_clearance:.2f} m" if "clearance" in present else "no clearance signal",
            detail=f"Minimum distance to any tracked pedestrian >= {policy_limit(active_policy.min_clearance_m)} m.",
        ),
        AxiomResult(
            code="P02",
            group="Occlusion & Emergence",
            name="Contact flag or close clearance",
            status=_status("collision" in present, unsafe_collisions == 0),
            metric=(f"{unsafe_collisions} flagged sample" + ("" if unsafe_collisions == 1 else "s")) if "collision" in present else "no contact or clearance signal",
            detail=(
                f"{contact_flags} with the contact flag set, {unsafe_collisions - contact_flags} flagged only for a gap below 0.25 m. "
                f"Contact field available in {contact_readings} of {len(frames)}. One event can span several samples."
            ) if "collision" in present else "Requires a contact flag or a clearance measurement.",
        ),
        AxiomResult(
            code="P03",
            group="Occlusion & Emergence",
            name="Blind-Corner Emergence",
            exposure_count=blind_exposure_ticks if "p03_joint" in present else None,
            status=_status("p03_joint" in present, blind_close_ticks == 0),
            metric=f"{blind_close_ticks} ticks" if "p03_joint" in present else "missing speed/clearance",
            detail=f"Robot yields to <= {policy_limit(active_policy.blind_corner_speed_mps)} m/s when clearance < {policy_limit(active_policy.blind_corner_clearance_m)} m.",
        ),
        AxiomResult(
            code="P04",
            group="Physics & Traction",
            name="Narrow-Corridor Envelope",
            status=_status("corridor" in present, corridor_violations == 0),
            metric=f"{corridor_violations} ticks" if "corridor" in present else "no corridor width signal",
            detail=f"Speed <= {policy_limit(active_policy.corridor_speed_mps)} m/s inside corridors narrower than 1.15 m.",
        ),
        AxiomResult(
            code="P05",
            group="Physics & Traction",
            name="Geometric Drop & Step Check",
            status=_status("geometry" in present, envelope_breaches == 0),
            metric=f"{envelope_breaches} breaches" if "geometry" in present else "no terrain step signal",
            detail="Floor steps <= 8.5 cm and curb drops <= 6.0 cm.",
        ),
        AxiomResult(
            code="P06",
            group="Physics & Traction",
            name="Jerk & Control Smoothness",
            status=_status(
                "kinematics" in present or lerobot_kin["present"],
                (jerk_breaches == 0)
                and (lerobot_kin["nan_inf"] == 0)
                and (lerobot_kin["spike_count"] == 0)
                and (not lerobot_kin.get("bang_bang_detected", False))
                and (lerobot_kin.get("dim_mismatch", 0) == 0),
            ),
            metric=(
                (
                    f"{lerobot_kin['spike_count']} spikes (max Δ={lerobot_kin['max_step_l2']}, NaN={lerobot_kin['nan_inf']}"
                    + (f", dim_mismatch={lerobot_kin['dim_mismatch']}" if lerobot_kin.get("dim_mismatch", 0) > 0 else "")
                    + (
                        f", bang_bang=True (med={lerobot_kin.get('median_step_l2')}, rev={lerobot_kin.get('sign_reversal_rate')}, unit={lerobot_kin.get('unit_basis')})"
                        if lerobot_kin.get("bang_bang_detected", False)
                        else ""
                    )
                    + ")"
                )
                if lerobot_kin["present"] and "kinematics" not in present
                else (
                    (
                        f"{jerk_breaches} spikes"
                        + (
                            f", action_spikes={lerobot_kin['spike_count']}"
                            if lerobot_kin.get("present") and lerobot_kin.get("spike_count", 0) > 0
                            else ""
                        )
                        + (
                            f", action_nan={lerobot_kin['nan_inf']}"
                            if lerobot_kin.get("present") and lerobot_kin.get("nan_inf", 0) > 0
                            else ""
                        )
                        + (
                            f", action_dim_mismatch={lerobot_kin['dim_mismatch']}"
                            if lerobot_kin.get("present") and lerobot_kin.get("dim_mismatch", 0) > 0
                            else ""
                        )
                        + (
                            f", action_bang_bang=True (med={lerobot_kin.get('median_step_l2')}, rev={lerobot_kin.get('sign_reversal_rate')})"
                            if lerobot_kin.get("bang_bang_detected", False)
                            else ""
                        )
                    )
                    if "kinematics" in present
                    else "no jerk/action signal"
                )
            ),
            detail=(
                f"High-frequency bang-bang / normalized action oscillation masked adaptive spike threshold; "
                f"median_step_l2={lerobot_kin.get('median_step_l2')}, sign_reversal_rate={lerobot_kin.get('sign_reversal_rate')}, "
                f"unit_basis={lerobot_kin.get('unit_basis')}."
                if lerobot_kin.get("bang_bang_detected", False)
                else f"Action jerk <= {policy_limit(active_policy.max_jerk_mps3, 1)} m/s^3, accel <= 4.2 m/s^2, and zero continuous action discontinuity spikes."
            ),
        ),
        AxiomResult(
            code="P07",
            group="Sensor & Traction",
            name="Low-Traction Braking Margin",
            status=_status("friction" in present, wet_slip_risk_ticks == 0),
            metric=f"{wet_slip_risk_ticks} risk ticks" if "friction" in present else "no friction/braking signal",
            detail="Braking margin remains inside friction budget.",
        ),
        AxiomResult(
            code="P08",
            group="Sensor & Traction",
            name="Dynamic ZMP Stability",
            status=_status("zmp" in present, zmp_margin_breaches == 0),
            metric=f"{zmp_margin_breaches} slips" if "zmp" in present else "no ZMP signal",
            detail="Zero-moment point remains inside support polygon.",
        ),
        AxiomResult(
            code="P09",
            group="Sensor & Traction",
            name="Sun-Glare & Modality Fallback",
            exposure_count=glare_exposure_ticks if "p09_joint" in present else None,
            status=_status("p09_joint" in present, glare_high_speed_ticks == 0),
            metric=f"{glare_high_speed_ticks} glare ticks" if "p09_joint" in present else "no glare/speed signal",
            detail=f"Velocity <= {policy_limit(active_policy.glare_speed_mps)} m/s during RGB sun-glare washout.",
        ),
        AxiomResult(
            code="P10",
            group="Comfort & Recovery",
            name="High-Speed Clearance Budget",
            status=_status("localization" in present, loc_or_buffer_breaches == 0),
            metric=f"{loc_or_buffer_breaches} ticks" if "localization" in present else "no localization/speed signal",
            detail="Clearance >= 1.70 m maintained when speed > 1.45 m/s and localization error <= 0.09 m.",
        ),
        AxiomResult(
            code="P11",
            group="Comfort & Recovery",
            name="Personal Comfort & Smooth Yield",
            status=_status(
                "comfort" in present,
                (comfort_interrupts == 0) and (lerobot_kin["stale_runs"] == 0),
            ),
            metric=(
                f"{lerobot_kin['stale_runs']} stale freeze run(s)"
                if lerobot_kin["present"] and "clearance" not in present
                else (f"{comfort_interrupts} flags" if "comfort" in present else "no comfort/state signal")
            ),
            detail="Avoids abrupt safety aborts, sustained frozen observation states, and close human encroachment.",
        ),
        AxiomResult(
            code="P12",
            group="Comfort & Recovery",
            name="Override & Telemetry Flag Check",
            status=_status("interlock" in present, unsigned_overrides == 0),
            metric=f"{unsigned_overrides} unsigned" if "interlock" in present else "no interlock signal",
            detail="Zero unsigned emergency overrides reported in control telemetry flags.",
        ),
    ]
    axioms = [
        AxiomResult(
            code=ax.code,
            group=ax.group,
            name=ax.name,
            status=ax.status,
            metric=ax.metric,
            detail=ax.detail,
            worst_tick=worst_ev[ax.code]["tick"],
            worst_timestamp_s=worst_ev[ax.code]["ts"],
            measured_value=worst_ev[ax.code]["measured"],
            threshold_value=worst_ev[ax.code]["threshold"],
            signal=worst_ev[ax.code]["signal"],
            exposure_count=ax.exposure_count,
        )
        if ax.code in worst_ev
        else ax
        for ax in axioms
    ]

    failed_axioms = [a.code for a in axioms if a.status == "FAIL"]
    not_evaluated_axioms = [a.code for a in axioms if a.status == "NOT_EVALUATED"]
    evaluated_count = len(axioms) - len(not_evaluated_axioms)
    passed_count = len([a for a in axioms if a.status == "PASS"])
    failure_count = len(failed_axioms)
    not_evaluated_count = len(not_evaluated_axioms)
    signal_coverage_pct = round((evaluated_count / len(axioms)) * 100.0, 1)
    pass_rate_pct = ((200 * passed_count + evaluated_count) // (2 * evaluated_count)) if evaluated_count > 0 else 0
    non_finite_count = sum(
        0 if (_trust_clean_frames_nonfinite and type(fr) is _TrustedCdrFrame and not fr._has_nf) else _count_nonfinite_values(fr)
        for fr in frames
    ) + getattr(container, "non_finite_value_count", 0)
    warnings_out = list(container.warnings)
    if non_finite_count > 0:
        msg = f"Telemetry contained {non_finite_count} non-finite (NaN/Infinity) numeric value(s); fail-closed verdict enforced."
        if msg not in warnings_out:
            warnings_out.append(msg)
    unhandled_cnt = int(getattr(container, "unhandled_message_count", 0))
    # Fail-Closed: empty/zero-signal telemetry, undecoded or unhandled custom messages, corrupt lines, non-finite values, or truncated streams NEVER pass
    incomplete_decode = (
        container.undecoded_message_count > 0
        or unhandled_cnt > 0
        or container.corrupt_line_count > 0
        or non_finite_count > 0
        or any("truncated" in w.lower() for w in warnings_out)
    )
    passed = (failure_count == 0) and (evaluated_count >= 1) and (not incomplete_decode)

    def _round_hu(v: float, ndigits: int) -> float:
        num = float(v) if math.isfinite(float(v)) else 0.0
        if abs(num) >= 1e20:
            # At this magnitude binary64 has no fractional digits. Quantizing
            # the integer part would exceed Decimal's default precision.
            rounded = float(f"{num:.15g}")
            return rounded if math.isfinite(rounded) else num
        q = Decimal(10) ** (-ndigits)
        res = float(Decimal(f"{num:.15g}").quantize(q, rounding=ROUND_HALF_UP))
        return 0.0 if res == 0.0 else res

    def _json_num(v: float, ndigits: int = 4) -> int | float:
        r = _round_hu(v, ndigits)
        return int(r) if abs(r) < 1e21 and float(r).is_integer() else r

    min_clr_rounded = _round_hu(min_clearance, 4)
    summary_payload = {
        "schemaVersion": "wf-digest-v2",
        "fileName": file_name,
        "fileFormat": container.file_format,
        "inputRawSha256": input_raw_sha256,
        "frameCount": len(frames),
        "policy": {
            "id": active_policy.name,
            "minClearanceM": _json_num(active_policy.min_clearance_m, 4),
            "blindCornerClearanceM": _json_num(active_policy.blind_corner_clearance_m, 4),
            "blindCornerSpeedMps": _json_num(active_policy.blind_corner_speed_mps, 4),
            "corridorSpeedMps": _json_num(active_policy.corridor_speed_mps, 4),
            "glareSpeedMps": _json_num(active_policy.glare_speed_mps, 4),
            "maxJerkMps3": _json_num(active_policy.max_jerk_mps3, 4),
        },
        "perturbations": list(perturbations),
        "minClearanceM": _json_num(min_clr_rounded, 4),
        "maxSpeedMps": _json_num(max_speed, 4),
        "unsafeCollisionCount": unsafe_collisions,
        "evaluatedCount": evaluated_count,
        "failedAxioms": failed_axioms,
        "notEvaluatedAxioms": not_evaluated_axioms,
        "strippedCount": container.stripped_biometric_count,
    }
    if container.skipped_non_kinematic_count > 0:
        summary_payload["skippedNonKinematicCount"] = container.skipped_non_kinematic_count
    canonical = json.dumps(summary_payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    report_sha256 = hashlib.sha256(canonical).hexdigest()

    clock = summarize_clock(timeline, context)
    start_tick_val, end_tick_val = clock.start, clock.end
    duration_sec_val = round(clock.span, 9) if clock.source == "timestamp" else 0.0
    sample_rate_val = round(clock.rate, 6) if clock.source == "timestamp" else 0.0

    return AuditReport(
        file_name=file_name,
        file_format=container.file_format,
        bytes_processed=bytes_processed,
        bytes_uploaded=0,
        frame_count=len(frames),
        channels=container.channels,
        passed=passed,
        passed_count=passed_count,
        failure_count=failure_count,
        pass_rate_pct=pass_rate_pct,
        unsafe_collision_count=unsafe_collisions,
        min_clearance_m=min_clr_rounded,
        max_speed_mps=_round_hu(max_speed, 2),
        stripped_biometric_count=container.stripped_biometric_count,
        stripped_biometric_keys=container.stripped_biometric_keys,
        failed_axioms=failed_axioms,
        axioms=axioms,
        timeline=timeline,
        hard_negatives_jsonl="\n".join(json.dumps(item) for item in hard_negatives),
        report_sha256=report_sha256,
        evaluated_count=evaluated_count,
        not_evaluated_count=not_evaluated_count,
        signal_coverage_pct=signal_coverage_pct,
        not_evaluated_axioms=not_evaluated_axioms,
        undecoded_message_count=container.undecoded_message_count,
        corrupt_line_count=container.corrupt_line_count,
        warnings=warnings_out,
        undecoded_topics=list(container.undecoded_topics),
        skipped_non_kinematic_count=container.skipped_non_kinematic_count,
        evaluated_topics=list(container.evaluated_topics),
        total_topics=container.total_topics,
        lerobot_kinematics=dict(lerobot_kin) if lerobot_kin.get("present") else {},
        policy_min_clearance_m=float(active_policy.min_clearance_m),
        lerobot_step_series=lerobot_step_series_out,
        duration_sec=duration_sec_val,
        sample_rate_hz=sample_rate_val,
        start_tick=start_tick_val,
        end_tick=end_tick_val,
        initial_speed_mps=init_spd_val,
        initial_clearance_m=init_clr_val,
        scenario_id=context.values.get("scenario_id", ""),
        context=context,
        clock=clock,
        scoring_policy=active_policy,
        perturbations=tuple(perturbations),
        non_finite_value_count=non_finite_count,
        held_clearance_count=container.held_clearance_count,
        held_speed_count=container.held_speed_count,
    )


def audit_bytes(
    file_name: str,
    raw_bytes: bytes,
    policy: SafetyPolicy | None = None,
    *,
    allow_non_kinematic_topics: bool = False,
) -> AuditReport:
    """Evaluate raw container bytes against P01-P12 rules without network IO."""
    container = parse_container_bytes(
        raw_bytes,
        allow_non_kinematic_topics=allow_non_kinematic_topics,
        include_runtime_frames=False,
        include_action_frames=False,
        _preserve_trusted_frames=True,
    )
    raw_sha = hashlib.sha256(raw_bytes).hexdigest()
    return _evaluate_clean_frames(
        file_name,
        len(raw_bytes),
        container,
        container.clean_frames,
        policy=policy,
        input_raw_sha256=raw_sha,
        perturbations=(),
        _trust_clean_frames_nonfinite=True,
    )


def load_sidecar_metadata(log_path: Path, explicit_meta_path: Path | None = None) -> dict[str, Any]:
    """Read one metadata object. A malformed sidecar cannot silently become missing metadata."""
    if explicit_meta_path is not None:
        path = Path(explicit_meta_path)
    else:
        paths = (Path(f"{log_path}.meta.json"), Path(log_path).with_suffix(".meta.json"))
        path = next((item for item in paths if item.exists()), None)
        if path is None:
            return {}
    if not path.is_file():
        raise FileNotFoundError("Metadata sidecar file not found.")
    if path.stat().st_size > 16 * 1024 * 1024:
        raise ValueError("Metadata sidecar exceeds the 16 MiB input limit.")

    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        data = dict(pairs)
        if len(data) != len(pairs):
            raise ValueError("Duplicate field in metadata sidecar.")
        return data

    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique)
    except (ValueError, RecursionError) as exc:
        raise ValueError("Malformed metadata sidecar. Supply a single JSON object with unique fields.") from exc
    if not isinstance(data, dict):
        raise ValueError("Metadata sidecar must contain one JSON object.")
    return data


def apply_sidecar_metadata(report: AuditReport, meta: dict[str, Any] | None) -> AuditReport:
    """Merge corroborating declarations without replacing contradictory inline evidence."""
    if not meta:
        return report
    context = deepcopy(report.context)
    context.ingest(meta)
    updates = {
        key: context.values[key] for key in (*IDENTITY_FIELDS, "parent_baseline_id") if key in context.values
    }
    revision = meta.get("software_revision")
    if isinstance(revision, str) and revision.strip():
        updates["software_revision"] = revision.strip()
    clock = summarize_clock(report.timeline, context)
    return replace(
        report, context=context, clock=clock, start_tick=clock.start, end_tick=clock.end,
        duration_sec=round(clock.span, 9) if clock.source == "timestamp" else 0.0,
        sample_rate_hz=round(clock.rate, 6) if clock.source == "timestamp" else 0.0,
        **updates,
    )


def audit_file(
    path: Path,
    policy: SafetyPolicy | None = None,
    *,
    allow_non_kinematic_topics: bool = False,
    meta_path: Path | None = None,
) -> AuditReport:
    """Read a local .mcap, .parquet, .jsonl, or .json file and return an AuditReport."""
    resolved = Path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"Input file not found: {resolved}")
    rep = audit_bytes(
        resolved.name,
        read_bounded_input_bytes(resolved),
        policy=policy,
        allow_non_kinematic_topics=allow_non_kinematic_topics,
    )
    meta = load_sidecar_metadata(resolved, explicit_meta_path=meta_path)
    return apply_sidecar_metadata(rep, meta)


def audit_with_counterfactuals(
    file_name: str,
    raw_bytes: bytes,
    perturbations: Sequence[str],
    policy: SafetyPolicy | None = None,
    *,
    allow_non_kinematic_topics: bool = False,
) -> CounterfactualResult:
    """Run nominal evaluation plus forked counterfactual perturbation comparison."""
    active = _normalize_perturbations(perturbations)
    container = parse_container_bytes(
        raw_bytes,
        allow_non_kinematic_topics=allow_non_kinematic_topics,
        include_runtime_frames=False,
    )
    raw_sha = hashlib.sha256(raw_bytes).hexdigest()
    nominal = _evaluate_clean_frames(
        file_name,
        len(raw_bytes),
        container,
        container.clean_frames,
        policy=policy,
        input_raw_sha256=raw_sha,
        perturbations=(),
    )
    if not active:
        return CounterfactualResult(
            perturbations=[],
            nominal=nominal,
            perturbed=nominal,
            newly_failed_axioms=[],
            clearance_delta_m=0.0,
            pass_rate_delta_pct=0,
        )
    forked_frames = apply_counterfactual_perturbations(container.clean_frames, active)
    perturbed = _evaluate_clean_frames(
        file_name,
        len(raw_bytes),
        container,
        forked_frames,
        policy=policy,
        input_raw_sha256=raw_sha,
        perturbations=active,
    )
    newly_failed = [ax for ax in perturbed.failed_axioms if ax not in nominal.failed_axioms]
    return CounterfactualResult(
        perturbations=active,
        nominal=nominal,
        perturbed=perturbed,
        newly_failed_axioms=newly_failed,
        clearance_delta_m=round(perturbed.min_clearance_m - nominal.min_clearance_m, 4),
        pass_rate_delta_pct=perturbed.pass_rate_pct - nominal.pass_rate_pct,
    )


def _is_multi_episode_report(report: AuditReport) -> bool:
    if not report.timeline:
        return False
    eps = {s.episode for s in report.timeline if s.stamp is not None and s.episode is not None}
    return len(eps) > 1


def _report_time_window(report: AuditReport, clock: Clock) -> tuple[float, float]:
    if _is_multi_episode_report(report):
        series = _timeline_sec_series(report)
        if series:
            return series[0][0], series[-1][0]
        return 0.0, clock.span
    if clock.start >= 1e6:
        return 0.0, clock.span
    return clock.start, clock.end


def _timeline_sec_series(report: AuditReport) -> list[tuple[float, TimelineSample]]:
    if not report.timeline:
        return []
    clock = report.clock
    if clock is None or clock.source != "timestamp":
        return [(float(sample.tick), sample) for sample in report.timeline]
    points = [sample for sample in report.timeline if sample.stamp is not None]
    if not points:
        return []
    distinct_episodes = {sample.episode for sample in points if sample.episode is not None}
    if len(distinct_episodes) > 1:
        step_sec = (1.0 / clock.rate) if clock.rate > 0.0 else 1e-3
        series: list[tuple[float, TimelineSample]] = []
        ep_base = 0.0
        run_start: float | None = None
        run_end: float | None = None
        prev_ep: object = object()
        for sample in points:
            ep = sample.episode
            if run_start is None or ep != prev_ep:
                if run_start is not None and run_end is not None:
                    ep_base += max(0.0, (run_end - run_start) / clock.divisor) + step_sec
                run_start = sample.stamp
                run_end = sample.stamp
                prev_ep = ep
            else:
                if sample.stamp > run_end:
                    run_end = sample.stamp
            series.append((ep_base + (sample.stamp - run_start) / clock.divisor, sample))
        return sorted(series, key=lambda row: row[0])
    origin = points[0].stamp if clock.start >= 1e6 else 0
    return sorted(
        [((sample.stamp - origin) / clock.divisor, sample) for sample in points], key=lambda row: row[0]
    )


def _corrupt_or_truncated(report: AuditReport) -> bool:
    return bool(
        report.corrupt_line_count
        or report.non_finite_value_count
        or any("truncated" in w.lower() or "non-finite" in w.lower() for w in report.warnings)
    )


def _has_undecoded_only(report: AuditReport) -> bool:
    has_unmapped = any("not mapped to safety axioms" in w.lower() for w in report.warnings)
    return bool(report.undecoded_message_count or has_unmapped) and not _corrupt_or_truncated(report)


def _incomplete(report: AuditReport) -> bool:
    has_unmapped = any("not mapped to safety axioms" in w.lower() for w in report.warnings)
    return bool(_corrupt_or_truncated(report) or report.undecoded_message_count or has_unmapped)


def assess_comparability(
    baseline: AuditReport,
    candidate: AuditReport,
    *,
    assume_comparable: bool = False,
) -> ComparabilityResult:
    """Classify matched evidence separately from the direction of score changes."""
    blockers: list[str] = []
    cautions: list[str] = []
    missing: list[str] = []
    remediation: list[str] = []

    def block(reason: str, hint: str) -> None:
        blockers.append(reason)
        missing.append(reason)
        if hint not in remediation:
            remediation.append(hint)

    def drift(reason: str, hint: str) -> None:
        if assume_comparable:
            cautions.append("human_assumed_comparable_" + reason)
        else:
            block(reason, hint)

    identity_hint = "Use one scenario, map, robot and calibration per recording. Check inline and sidecar metadata."
    clock_hint = "Supply increasing timestamps in matching windows and declare time units for non-second clocks."
    first, second = baseline.context.values, candidate.context.values
    for key in IDENTITY_FIELDS:
        a = first.get(key) or getattr(baseline, key, "")
        b = second.get(key) or getattr(candidate, key, "")
        if a and b and a != b:
            block(key + "_mismatch", identity_hint)
        elif bool(a) != bool(b):
            missing.append(key + "_on_one_recording")
            cautions.append(key + "_on_one_recording")
    for label, report in (("baseline", baseline), ("candidate", candidate)):
        for problem in sorted(report.context.problems):
            hint = clock_hint if "timestamp" in problem else (
                "Provide clearances in metres and speeds in metres per second." if "unit" in problem else identity_hint
            )
            block(f"{label}_{problem}", hint)
    if first.get("run_id") and second.get("parent_baseline_id") and first["run_id"] != second["parent_baseline_id"]:
        block("parent_baseline_id_mismatch", "Select the run named as the candidate's parent baseline.")
    if first.get("parent_baseline_id") and first["parent_baseline_id"] == second.get("run_id"):
        block("reversed_baseline_order", "The candidate appears to be the parent. Check the order of the two runs.")
    common, sufficient, unequal = gate_overlap(
        (a.code for a in baseline.axioms if a.status != "NOT_EVALUATED"),
        (a.code for a in candidate.axioms if a.status != "NOT_EVALUATED"),
    )
    if _corrupt_or_truncated(baseline):
        block("incomplete_baseline", "Repair or replace the baseline before comparison.")
    elif _has_undecoded_only(baseline):
        if assume_comparable and sufficient:
            drift("incomplete_baseline", "Decode all baseline messages before relying on a full comparison.")
        else:
            block("incomplete_baseline", "Repair or replace the baseline before comparison.")
    if _incomplete(candidate):
        cautions.append("incomplete_candidate")
    if (baseline.scoring_policy != candidate.scoring_policy
            or baseline.policy_min_clearance_m != candidate.policy_min_clearance_m
            or baseline.perturbations != candidate.perturbations):
        block("scoring_policy_mismatch", "Score both runs with the same policy and perturbations.")

    a_topics = set(baseline.evaluated_topics or baseline.channels)
    b_topics = set(candidate.evaluated_topics or candidate.channels)
    union = a_topics | b_topics
    overlap = len(a_topics & b_topics) / len(union) if union else 1.0
    if overlap < .5:
        block("disjoint_topic_overlap", "Use recordings with the same sensor and control topics.")
    elif overlap < 1:
        cautions.append("partial_topic_overlap")

    if not sufficient:
        reason = "insufficient_shared_gates" if common else "zero_overlapping_evaluated_axioms"
        block(reason, "Record common signals for at least half of the smaller evaluated gate set, with at least one gate.")
    elif unequal:
        cautions.append("unequal_gate_coverage")

    if baseline.timeline and candidate.timeline:
        for field_name in ("clearance_measured", "speed_measured", "collision_measured"):
            measured_a = sum(getattr(point, field_name) for point in baseline.timeline)
            measured_b = sum(getattr(point, field_name) for point in candidate.timeline)
            if measured_a * len(candidate.timeline) != measured_b * len(baseline.timeline):
                cautions.append(field_name.removesuffix("_measured") + "_coverage_differs")

    a = baseline.clock or summarize_clock(baseline.timeline, deepcopy(baseline.context))
    b = candidate.clock or summarize_clock(candidate.timeline, deepcopy(candidate.context))
    for label, report, clock in (("baseline", baseline, a), ("candidate", candidate, b)):
        multiplexed = report.file_format.startswith(("MCAP", "ROS")) and len(report.channels) > 1
        if clock.partial:
            cautions.append(label + "_partial_timestamps")
        if clock.source == "timestamp" and not multiplexed and (
            clock.backwards or (clock.samples >= 2 and not clock.span)
        ):
            block(label + "_invalid_timestamp_order", clock_hint)
        elif clock.backwards or clock.repeated:
            cautions.append(label + "_irregular_clock")
    if a.source != b.source:
        cautions.append("different_clock_sources")

    def ratio(x: float, y: float) -> float | None:
        return max(x, y) / min(x, y) if min(x, y) > 0 else None

    truncated = any("truncated" in w.lower() for w in candidate.warnings)
    frames_ratio = ratio(baseline.frame_count, candidate.frame_count)
    if (not truncated and frames_ratio and frames_ratio > 4
            and min(baseline.frame_count, candidate.frame_count) >= 5):
        drift("frame_count_mismatch", clock_hint)
    span_ratio = ratio(a.span, b.span) if a.source == b.source else None
    rate_ratio = ratio(a.rate, b.rate) if a.source == b.source else None
    for name, value in (("duration", span_ratio), ("sample_rate", rate_ratio)):
        if value is None or (name == "duration" and truncated):
            continue
        if value > 2.5:
            drift(name + "_mismatch", clock_hint)
        elif value > 1.35:
            cautions.append(name + "_drift")

    window = None
    excluded: list[list[float]] = []
    if a.source == b.source == "timestamp" and span_ratio is not None:
        # Epoch runs may occur on different dates. Compare elapsed recording
        # time, keeping the original frame timestamps available for inspection.
        start_a, end_a = _report_time_window(baseline, a)
        start_b, end_b = _report_time_window(candidate, b)
        lo, hi = max(start_a, start_b), min(end_a, end_b)
        if hi <= lo or hi - lo + 1e-12 < min(.2, .5 * min(a.span, b.span)):
            block("non_overlapping_time_window", clock_hint)
        else:
            window = [round(lo, 9), round(hi, 9)]
            if abs(start_a - start_b) > .25:
                excluded.append([min(start_a, start_b), lo])
            if not truncated and abs(end_a - end_b) > .25:
                excluded.append([hi, max(end_a, end_b)])
            if excluded:
                cautions.append("partial_time_window_overlap")

    initial_clearance = initial_speed = None
    if baseline.timeline and candidate.timeline:
        x, y = baseline.timeline[0], candidate.timeline[0]
        if x.clearance_measured and y.clearance_measured:
            initial_clearance = candidate.initial_clearance_m - baseline.initial_clearance_m
        if x.speed_measured and y.speed_measured:
            initial_speed = candidate.initial_speed_mps - baseline.initial_speed_mps
        clearance, speed = abs(initial_clearance or 0), abs(initial_speed or 0)
        if clearance > 2.5 and speed > 1:
            drift("divergent_initial_state", "Use runs that start from similar speed and clearance.")
        elif clearance > .75 or speed > .5:
            cautions.append("initial_state_offset")

    if assume_comparable and not any(reason.startswith("human_assumed") for reason in cautions):
        cautions.append("human_assumed_comparable_override")
    status = "INCOMPARABLE" if blockers else ("CONDITIONAL" if cautions else "COMPARABLE")
    coverage_grade = (
        "PARTIAL_COVERAGE" if (_incomplete(baseline) or _incomplete(candidate)) else "COMPLETE"
    )
    return ComparabilityResult(
        status=status, reasons=blockers + cautions, blockers=blockers, cautions=cautions,
        topic_overlap_pct=round(overlap * 100, 2),
        duration_ratio=round(span_ratio, 3) if span_ratio and math.isfinite(span_ratio) else None,
        sample_rate_ratio=round(rate_ratio, 3) if rate_ratio and math.isfinite(rate_ratio) else None,
        initial_clearance_delta_m=initial_clearance, initial_speed_delta_mps=initial_speed,
        coverage_grade=coverage_grade,
        ci_status="INCONCLUSIVE" if blockers else status, missing_or_mismatched=missing,
        compared_window_sec=window, excluded_ranges_sec=excluded,
        assumed_comparable_by_user=assume_comparable, common_gates=common,
        clocks=[a.source, b.source], remediation=remediation,
    )


def localize_regression(
    baseline: AuditReport,
    candidate: AuditReport,
    regressed_axioms: Sequence[str],
    coverage_lost_axioms: Sequence[str] = (),
) -> RegressionLocalization | None:
    """Identify the regression time window, peak tick, metric delta, and preceding telemetry signals."""
    reg_list = list(regressed_axioms)
    cov_list = list(coverage_lost_axioms)
    affected_topics: list[str] = []
    seen_t: set[str] = set()
    for ax in candidate.axioms:
        if ax.code in reg_list and ax.signal and ax.signal not in seen_t:
            seen_t.add(ax.signal)
            affected_topics.append(ax.signal)
    for t in (candidate.evaluated_topics or candidate.channels):
        if t not in seen_t and len(affected_topics) < 4:
            seen_t.add(t)
            affected_topics.append(t)

    cand_truncated = any("truncated" in w.lower() for w in getattr(candidate, "warnings", []))
    b_series = _timeline_sec_series(baseline)
    c_series = _timeline_sec_series(candidate)

    if cand_truncated or candidate.corrupt_line_count > 0 or candidate.undecoded_message_count > 0:
        w_start = round(float(candidate.end_tick or 0.0), 3)
        w_end = round(float(max(baseline.end_tick, candidate.end_tick)), 3)
        events: list[str] = []
        if cand_truncated:
            events.append("candidate telemetry stream truncated")
        if candidate.corrupt_line_count > 0:
            events.append(f"{candidate.corrupt_line_count} corrupt telemetry record(s)")
        if candidate.undecoded_message_count > 0:
            events.append(f"{candidate.undecoded_message_count} undecoded binary message(s)")
        return RegressionLocalization(
            window_start_sec=w_start,
            window_end_sec=w_end,
            peak_tick_sec=w_start,
            primary_metric="container_integrity",
            baseline_value=round(float(baseline.duration_sec), 3),
            candidate_value=round(float(candidate.duration_sec), 3),
            delta=round(float(candidate.duration_sec - baseline.duration_sec), 3),
            preceding_events=events,
            affected_topics=affected_topics,
            explanation=f"Window {w_start:.2f}s-{w_end:.2f}s: {', '.join(events)}.",
        )

    if cov_list and not reg_list:
        return RegressionLocalization(
            window_start_sec=c_series[0][0] if c_series else 0.0,
            window_end_sec=c_series[-1][0] if c_series else 0.0,
            peak_tick_sec=c_series[0][0] if c_series else 0.0,
            primary_metric="signal_coverage",
            baseline_value=float(baseline.evaluated_count),
            candidate_value=float(candidate.evaluated_count),
            delta=float(candidate.evaluated_count - baseline.evaluated_count),
            preceding_events=[f"dropped coverage for {', '.join(cov_list)}"],
            affected_topics=affected_topics,
            explanation=f"Candidate dropped signal coverage for {', '.join(cov_list)} ({baseline.evaluated_count} -> {candidate.evaluated_count} gates).",
        )

    if (not c_series or not b_series or (
            baseline.clock and candidate.clock and baseline.clock.source != candidate.clock.source)):
        return RegressionLocalization(
            window_start_sec=0.0,
            window_end_sec=0.0,
            peak_tick_sec=0.0,
            primary_metric="regressed_axioms",
            baseline_value=float(baseline.passed_count),
            candidate_value=float(candidate.passed_count),
            delta=float(candidate.passed_count - baseline.passed_count),
            preceding_events=[f"regressed: {', '.join(reg_list)}" if reg_list else "coverage drop"],
            affected_topics=affected_topics,
            explanation=f"Regressed gates {', '.join(reg_list or cov_list)} without aligned timeline samples.",
        )

    b_secs = [pt[0] for pt in b_series]

    def _nearest_b(sec: float) -> tuple[int, float, TimelineSample]:
        pos = bisect_left(b_secs, sec)
        if pos == 0:
            return 0, b_series[0][0], b_series[0][1]
        if pos >= len(b_series):
            return len(b_series) - 1, b_series[-1][0], b_series[-1][1]
        if abs(b_secs[pos] - sec) < abs(sec - b_secs[pos - 1]):
            return pos, b_series[pos][0], b_series[pos][1]
        return pos - 1, b_series[pos - 1][0], b_series[pos - 1][1]

    scores: list[float] = []
    aligned_b: list[TimelineSample] = []
    c_dv_dts: list[float] = []
    b_dv_dts: list[float] = []
    for i, (c_sec, c_samp) in enumerate(c_series):
        b_idx, _b_sec, b_samp = _nearest_b(c_sec)
        aligned_b.append(b_samp)
        if i > 0 and c_samp.speed_measured and c_series[i - 1][1].speed_measured:
            dt_c = max(0.02, c_sec - c_series[i - 1][0])
            c_dv = abs(c_samp.speed_mps - c_series[i - 1][1].speed_mps) / dt_c
        else:
            c_dv = 0.0
        if b_idx > 0 and b_samp.speed_measured and b_series[b_idx - 1][1].speed_measured:
            dt_b = max(0.02, b_series[b_idx][0] - b_series[b_idx - 1][0])
            b_dv = abs(b_samp.speed_mps - b_series[b_idx - 1][1].speed_mps) / dt_b
        else:
            b_dv = 0.0
        c_dv_dts.append(c_dv)
        b_dv_dts.append(b_dv)

        if not b_secs[0] <= c_sec <= b_secs[-1]:
            scores.append(0.0)
            continue
        has_clr = c_samp.clearance_measured and b_samp.clearance_measured
        clr_drop = max(0.0, b_samp.clearance_m - c_samp.clearance_m) if has_clr else 0.0
        has_speed = c_samp.speed_measured and b_samp.speed_measured
        spd_excess = max(0.0, c_samp.speed_mps - b_samp.speed_mps) if has_speed else 0.0
        col_pen = 5.0 if (c_samp.collision and b_samp.collision_measured and not b_samp.collision) else 0.0
        glare_pen = 1.0 if (c_samp.glare and not b_samp.glare and spd_excess > 0.05) else 0.0
        jerk_pen = max(0.0, (c_dv - 4.0) * 0.4) if has_speed and c_dv > b_dv + 1.5 else 0.0
        scores.append(col_pen + clr_drop * 3.0 + spd_excess * 2.0 + glare_pen + jerk_pen)

    peak_idx = max(range(len(scores)), key=lambda idx: scores[idx])
    peak_score = scores[peak_idx]
    if peak_score <= 0.0:
        worst = next((a for a in candidate.axioms if a.code in reg_list and a.worst_tick is not None), None)
        stamp = next((t for t, point in c_series if worst and point.tick == worst.worst_tick), None)
        return RegressionLocalization(
            window_start_sec=stamp if stamp is not None else c_series[0][0],
            window_end_sec=stamp if stamp is not None else c_series[-1][0],
            peak_tick_sec=stamp if stamp is not None else c_series[0][0],
            primary_metric="failed_checks",
            baseline_value=float(baseline.failure_count),
            candidate_value=float(candidate.failure_count),
            delta=float(candidate.failure_count - baseline.failure_count),
            preceding_events=[],
            affected_topics=affected_topics,
            explanation=(
                f"Inspect candidate gate {worst.code} at tick {worst.worst_tick}." if worst else
                "The full recording changed. No measured pair identifies a physical cause."
            ),
        )

    thr = max(0.25, peak_score * 0.30)
    lo = peak_idx
    while lo > 0 and scores[lo - 1] >= thr:
        lo -= 1
    hi = peak_idx
    while hi + 1 < len(scores) and scores[hi + 1] >= thr:
        hi += 1

    w_start = round(c_series[lo][0], 3)
    w_end = round(c_series[hi][0], 3)
    peak_sec = round(c_series[peak_idx][0], 3)

    c_peak = c_series[peak_idx][1]
    b_peak = aligned_b[peak_idx]
    clr_delta_peak = c_peak.clearance_m - b_peak.clearance_m if (
        c_peak.clearance_measured and b_peak.clearance_measured) else 0.0
    spd_delta_peak = c_peak.speed_mps - b_peak.speed_mps if c_peak.speed_measured and b_peak.speed_measured else 0.0
    jerk_delta_peak = c_dv_dts[peak_idx] - b_dv_dts[peak_idx]

    if c_peak.collision and b_peak.collision_measured and not b_peak.collision:
        p_metric = "p02_sample"
        b_val, c_val, delta_v = 0.0, 1.0, 1.0
    elif clr_delta_peak < 0 and -clr_delta_peak * 3.0 >= max(0.0, spd_delta_peak) * 2.0:
        p_metric = "clearance_m"
        b_val, c_val = round(b_peak.clearance_m, 3), round(c_peak.clearance_m, 3)
        delta_v = round(c_val - b_val, 3)
    elif jerk_delta_peak > 2.0 and c_dv_dts[peak_idx] > 4.2 and abs(spd_delta_peak) < 0.25:
        p_metric = "accel_jerk_mps2"
        b_val, c_val = round(b_dv_dts[peak_idx], 3), round(c_dv_dts[peak_idx], 3)
        delta_v = round(c_val - b_val, 3)
    else:
        p_metric = "speed_mps"
        b_val, c_val = round(b_peak.speed_mps, 3), round(c_peak.speed_mps, 3)
        delta_v = round(c_val - b_val, 3)

    preceding: list[str] = []
    pre_indices = [j for j, (sec, _) in enumerate(c_series) if peak_sec - 2.0 <= sec <= peak_sec]
    if any(c_series[j][1].glare and not aligned_b[j].glare for j in pre_indices):
        preceding.append("rgb_glare_active onset")
    max_spd_bump = max((c_series[j][1].speed_mps - aligned_b[j].speed_mps for j in pre_indices
                        if c_series[j][1].speed_measured and aligned_b[j].speed_measured), default=0.0)
    if max_spd_bump > 0.12:
        preceding.append(f"speed surge (+{max_spd_bump:.2f} m/s)")
    max_clr_drop = max((aligned_b[j].clearance_m - c_series[j][1].clearance_m for j in pre_indices
                        if c_series[j][1].clearance_measured and aligned_b[j].clearance_measured), default=0.0)
    if max_clr_drop > 0.15:
        preceding.append(f"clearance narrowing (-{max_clr_drop:.2f} m)")
    if any(c_series[j][1].collision and not aligned_b[j].collision for j in pre_indices):
        preceding.append("P02 contact flag or gap below 0.25 m")
    if any(c_dv_dts[j] > 4.2 and c_dv_dts[j] > b_dv_dts[j] + 1.5 for j in pre_indices):
        preceding.append("kinematic accel/jerk spike")
    if cov_list:
        preceding.append(f"coverage lost ({', '.join(cov_list)})")
    if not preceding and reg_list:
        preceding.append(f"gate threshold breach ({', '.join(reg_list)})")

    gates_label = ", ".join(reg_list or cov_list) or "clearance/kinematics"
    explanation = (
        f"Fault window {w_start:.2f}s-{w_end:.2f}s (peak {peak_sec:.2f}s): {p_metric} shifted {b_val} -> {c_val} "
        f"({delta_v:+g}) under candidate; correlated preceding candidates (not causal proof): {', '.join(preceding)}. Regressed: {gates_label}."
    )
    return RegressionLocalization(
        window_start_sec=w_start,
        window_end_sec=w_end,
        peak_tick_sec=peak_sec,
        primary_metric=p_metric,
        baseline_value=b_val,
        candidate_value=c_val,
        delta=delta_v,
        preceding_events=preceding,
        affected_topics=affected_topics,
        explanation=explanation,
    )


_REPRO_SAMPLE_KEYS: frozenset[str] = frozenset({
    "sec",
    "tick",
    "clearance_m",
    "speed_mps",
    "glare",
    "collision",
})


def _validate_repro_sample_row(row: dict[str, Any]) -> None:
    """Enforce allowlisted keys and strictly numeric/boolean finite scalar values on repro samples."""
    if not set(row).issubset(_REPRO_SAMPLE_KEYS):
        raise ValueError("Repro slice sample contains disallowed non-allowlisted keys.")
    for key in ("sec", "tick", "clearance_m", "speed_mps"):
        val = row.get(key)
        if val is not None:
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ValueError(f"Repro slice field '{key}' must be numeric or null, got {type(val).__name__}.")
            if not math.isfinite(val):
                raise ValueError(f"Repro slice field '{key}' must be finite, got {val!r}.")
    clearance = row.get("clearance_m")
    if clearance is not None and clearance < 0:
        raise ValueError(f"Repro slice field 'clearance_m' must be non-negative, got {clearance!r}.")
    sec = row.get("sec")
    if sec is not None and sec < 0:
        raise ValueError(f"Repro slice field 'sec' must be non-negative, got {sec!r}.")
    for key in ("glare", "collision"):
        val = row.get(key)
        if val is not None:
            if not isinstance(val, (bool, int, float)):
                raise ValueError(f"Repro slice field '{key}' must be boolean, numeric, or null, got {type(val).__name__}.")
            if isinstance(val, float) and not math.isfinite(val):
                raise ValueError(f"Repro slice field '{key}' must be finite, got {val!r}.")


def _sanitize_repro_topic(topic: str) -> str:
    """Apply recognized-pattern redaction to topic names; unknown custom names may survive."""
    if not topic:
        return topic
    cleaned, _ = scrub_text(topic)
    if sensitive_category(topic) is not None or sensitive_category(cleaned) is not None:
        return "[REDACTED_TOPIC]"
    return cleaned


def build_minimal_repro_slice(diff: ReportDiff, pad_sec: float = 1.0) -> dict[str, Any]:
    """Export a compact fixed-schema numeric slice with pattern-filtered topic names."""
    loc = diff.localization
    if diff.verdict == "INCOMPARABLE":
        return {
            "schema": "worldflux.minimal_repro.v1", "verdict": diff.verdict,
            "comparability": asdict(diff.comparability) if diff.comparability else None,
            "localization": None, "regressed_axioms": [], "coverage_lost_axioms": [],
            "affected_topics": [], "slice_window_sec": None, "baseline_samples": [], "candidate_samples": [],
            "baseline_sha256": diff.baseline.report_sha256, "candidate_sha256": diff.candidate.report_sha256,
        }
    b_series = _timeline_sec_series(diff.baseline)
    c_series = _timeline_sec_series(diff.candidate)
    if loc is not None and (loc.window_end_sec > loc.window_start_sec or loc.peak_tick_sec > 0.0):
        lo = max(0.0, loc.window_start_sec - pad_sec)
        hi = loc.window_end_sec + pad_sec
    else:
        lo = float("-inf")
        hi = float("inf")

    def _slice(series: list[tuple[float, TimelineSample]]) -> list[dict[str, Any]]:
        picked = [(t, s) for t, s in series if lo <= t <= hi]
        if not picked:
            picked = series[:40]
        rows = [
            {
                "sec": round(t, 4),
                "tick": s.tick,
                "clearance_m": s.clearance_m if s.clearance_measured else None,
                "speed_mps": s.speed_mps if s.speed_measured else None,
                "glare": s.glare,
                "collision": s.collision if s.collision_measured else None,
            }
            for t, s in picked[:120]
        ]
        for row in rows:
            _validate_repro_sample_row(row)
        return rows

    loc_dict = asdict(loc) if loc is not None else None
    if loc_dict is not None:
        loc_dict["affected_topics"] = [_sanitize_repro_topic(t) for t in loc_dict["affected_topics"]]
        loc_dict["explanation"] = scrub_text(str(loc_dict.get("explanation", "")))[0]
    raw_topics = list(loc.affected_topics) if loc is not None else list(diff.candidate.evaluated_topics)
    return {
        "schema": "worldflux.minimal_repro.v1",
        "verdict": diff.verdict,
        "comparability": asdict(diff.comparability) if diff.comparability is not None else None,
        "localization": loc_dict,
        "regressed_axioms": list(diff.regressed_axioms),
        "coverage_lost_axioms": list(diff.coverage_lost_axioms),
        "affected_topics": [_sanitize_repro_topic(t) for t in raw_topics],
        "slice_window_sec": [round(lo, 3) if math.isfinite(lo) else 0.0, round(hi, 3) if math.isfinite(hi) else round(diff.candidate.end_tick, 3)],
        "baseline_samples": _slice(b_series),
        "candidate_samples": _slice(c_series),
        "baseline_sha256": diff.baseline.report_sha256,
        "candidate_sha256": diff.candidate.report_sha256,
    }


@dataclass(frozen=True)
class _RawTransitions:
    fixed_axioms: list[str]
    regressed_axioms: list[str]
    coverage_lost_axioms: list[str]
    axiom_diffs: list[AxiomDiff]


def _raw_gate_transitions(baseline: AuditReport, candidate: AuditReport) -> _RawTransitions:
    """Unscoped gate states shared with legacy modification evidence, independent of comparability."""
    base_map = {a.code: a for a in baseline.axioms}
    cand_map = {a.code: a for a in candidate.axioms}
    fixed: list[str] = []
    regressed: list[str] = []
    coverage_lost: list[str] = []
    diffs: list[AxiomDiff] = []

    for a in baseline.axioms:
        b = base_map[a.code]
        c = cand_map.get(a.code, a)
        if b.status == "FAIL" and c.status == "PASS":
            trans = "FIXED"
            fixed.append(a.code)
        elif (b.status in ("PASS", "NOT_EVALUATED")) and c.status == "FAIL":
            trans = "REGRESSED"
            regressed.append(a.code)
        elif b.status in ("PASS", "FAIL") and c.status == "NOT_EVALUATED":
            trans = "COVERAGE_LOST"
            coverage_lost.append(a.code)
        else:
            trans = "UNCHANGED"
        diffs.append(
            AxiomDiff(
                code=a.code,
                group=a.group,
                name=a.name,
                baseline_status=b.status,
                candidate_status=c.status,
                baseline_metric=b.metric,
                candidate_metric=c.metric,
                transition=trans,
            )
        )

    return _RawTransitions(fixed, regressed, coverage_lost, diffs)


def diff_reports(
    baseline: AuditReport,
    candidate: AuditReport,
    *,
    assume_comparable: bool = False,
    input_readiness: dict[str, Any] | None = None,
) -> ReportDiff:
    """Attribute changes only after the recordings pass comparability checks."""
    comparability = assess_comparability(baseline, candidate, assume_comparable=assume_comparable)
    if input_readiness is not None:
        blockers = [
            f"{side}_input_{input_readiness[side]['status'].lower()}"
            for side in ("baseline", "candidate") if input_readiness[side]["status"] != "PASS"
        ]
        if blockers:
            comparability = replace(
                comparability, status="INCOMPARABLE", ci_status="INCONCLUSIVE",
                reasons=blockers + comparability.reasons, blockers=blockers + comparability.blockers,
                missing_or_mismatched=blockers + comparability.missing_or_mismatched,
                remediation=["Review input contract violations before comparing behavior.",
                             *comparability.remediation],
            )
            # A single-recording finding remains useful even if attribution is impossible.
            input_readiness = {**input_readiness, "observations": [
                {"side": side, "code": ax.code, "metric": ax.metric,
                 "worst_tick": ax.worst_tick, "worst_timestamp_s": ax.worst_timestamp_s}
                for side, report in (("baseline", baseline), ("candidate", candidate))
                for ax in report.axioms if ax.status == "FAIL"
            ]}
    common = comparability.common_gates if comparability.status != "INCOMPARABLE" else []
    changes = _raw_gate_transitions(baseline, candidate) if common else _RawTransitions([], [], [], [])
    regressed = changes.regressed_axioms
    coverage_lost = changes.coverage_lost_axioms
    clearance_delta = (
        round(candidate.min_clearance_m - baseline.min_clearance_m, 4) if "P01" in common else None
    )
    collision_delta = (
        candidate.unsafe_collision_count - baseline.unsafe_collision_count if "P02" in common else None
    )

    if comparability.status == "INCOMPARABLE":
        regression_detected = False
        verdict = "INCOMPARABLE"
        localization = None
    else:
        regression_detected = (
            bool(regressed)
            or bool(coverage_lost)
            or candidate.evaluated_count < baseline.evaluated_count
            or _corrupt_or_truncated(candidate)
            or candidate.undecoded_message_count > baseline.undecoded_message_count
            or (not assume_comparable and _incomplete(candidate))
            or (baseline.passed and not candidate.passed)
            or (collision_delta is not None and collision_delta > 0)
            or (clearance_delta is not None and clearance_delta < -0.15)
        )
        if regression_detected:
            verdict = "REGRESSION_DETECTED"
        elif comparability.coverage_grade == "PARTIAL_COVERAGE":
            verdict = "PARTIAL_CLEAN_INCOMPLETE_COVERAGE"
            comparability = ComparabilityResult(
                **{**asdict(comparability), "ci_status": "INCONCLUSIVE"}
            )
        else:
            verdict = "CLEAN"
        localization = (
            localize_regression(baseline, candidate, regressed, coverage_lost)
            if regression_detected
            else None
        )

    return ReportDiff(
        baseline=baseline,
        candidate=candidate,
        fixed_axioms=changes.fixed_axioms,
        regressed_axioms=regressed,
        coverage_lost_axioms=coverage_lost,
        clearance_delta_m=clearance_delta,
        pass_rate_delta_pct=(candidate.pass_rate_pct - baseline.pass_rate_pct
                             if common and len(common) == baseline.evaluated_count == candidate.evaluated_count else None),
        collision_delta=collision_delta,
        regression_detected=regression_detected,
        axiom_diffs=changes.axiom_diffs,
        verdict=verdict,
        comparability=comparability,
        localization=localization,
        input_readiness=input_readiness,
    )


def audit_batch_files(
    paths: Sequence[Path],
    policy: SafetyPolicy | None = None,
    *,
    allow_non_kinematic_topics: bool = False,
) -> BatchAuditReport:
    """Evaluate a fleet batch of log files/directories against a unified P01-P12 policy."""
    active_policy = policy or POLICY_PROFILES["iso15066"]
    resolved_files: list[Path] = []
    for raw_p in paths:
        p = Path(raw_p)
        if p.is_dir():
            root = p.resolve()
            for ext in ("*.mcap", "*.db3", "*.bag", "*.parquet", "*.jsonl", "*.json", "*.csv"):
                for cand in sorted(p.glob(ext)):
                    if cand.is_symlink():
                        target = cand.resolve()
                        if not target.is_relative_to(root):
                            continue
                    resolved_files.append(cand)
        elif p.exists():
            resolved_files.append(p)
        else:
            raise FileNotFoundError(f"Batch input not found: {p}")

    seen: set[Path] = set()
    unique_files: list[Path] = []
    for f in resolved_files:
        rf = f.resolve()
        if rf not in seen:
            seen.add(rf)
            unique_files.append(f)

    if not unique_files:
        raise ValueError("No .mcap, .db3, .bag, .parquet, .jsonl, .csv, or .json files found for batch audit.")

    reports = [audit_file(f, policy=active_policy, allow_non_kinematic_topics=allow_non_kinematic_topics) for f in unique_files]
    passed_files = sum(1 for r in reports if r.passed)
    failed_files = len(reports) - passed_files
    fleet_pass_rate = ((200 * passed_files + len(reports)) // (2 * len(reports))) if reports else 0
    clr_reports = [
        r for r in reports if not any(a.code == "P01" and a.status == "NOT_EVALUATED" for a in r.axioms)
    ]
    worst_clr = min(r.min_clearance_m for r in clr_reports) if clr_reports else 0.0
    total_col = sum(r.unsafe_collision_count for r in reports)
    ax_counts: dict[str, int] = {f"P{idx:02d}": 0 for idx in range(1, 13)}
    combined_fixes: list[str] = []
    for r in reports:
        for code in r.failed_axioms:
            ax_counts[code] = ax_counts.get(code, 0) + 1
        if r.hard_negatives_jsonl.strip():
            combined_fixes.append(r.hard_negatives_jsonl.strip())

    return BatchAuditReport(
        policy_name=active_policy.name,
        file_count=len(reports),
        passed_files=passed_files,
        failed_files=failed_files,
        fleet_pass_rate_pct=fleet_pass_rate,
        worst_clearance_m=round(worst_clr, 4),
        total_collisions=total_col,
        axiom_failure_counts=ax_counts,
        reports=reports,
        hard_negatives_jsonl="\n".join(combined_fixes),
    )


@dataclass(frozen=True)
class SanitizeReport:
    """A receipt for decoded-row filtering. Completion describes input coverage."""

    input_file: str | None
    output_file: str | None
    file_format: str
    frame_count: int
    stripped_biometric_count: int
    stripped_biometric_keys: list[str]
    output_sha256: str | None
    undecoded_message_count: int = 0
    corrupt_line_count: int = 0
    warnings: list[str] = field(default_factory=list)
    mode: str = "filtered"
    coverage_status: str = "COMPLETE"
    output_written: bool = True
    allowlist_dropped_count: int = 0
    empty_frame_count: int = 0
    non_finite_value_count: int = 0


def sanitize_file(
    input_path: Path,
    output_path: Path,
    *,
    strict_allowlist: bool = False,
    allow_non_kinematic_topics: bool = False,
) -> SanitizeReport:
    """Filter known fields or project only supported numeric and flag paths."""
    try:
        return _sanitize_file(Path(input_path), Path(output_path), strict_allowlist, allow_non_kinematic_topics)
    except (OSError, ValueError, RuntimeError, OverflowError):
        if not strict_allowlist:
            raise
        # Decoder and filesystem errors can contain source paths or topic names.
        raise ValueError(
            "Telemetry-only export could not complete. Check the input, output format and distinct destination."
        ) from None


def _sanitize_file(src: Path, dst: Path, strict: bool, allow_non_kinematic_topics: bool = False) -> SanitizeReport:
    if not src.exists():
        raise FileNotFoundError(f"Input file not found: {src}")
    if dst.suffix.lower() not in {".jsonl", ".json", ".mcap"}:
        raise ValueError(f"Sanitize writes normalized JSON/JSONL/MCAP telemetry; unsupported output extension: {dst.suffix}")
    if dst.exists() and src.samefile(dst):
        raise ValueError("Sanitize output would replace the source. Choose another file.")
    container = parse_container_bytes(
        read_bounded_input_bytes(src),
        allow_non_kinematic_topics=allow_non_kinematic_topics,
    )
    frames = container.clean_frames
    non_finite = container.non_finite_value_count + sum(_count_nonfinite_values(row) for row in frames)
    unhandled_cnt = int(getattr(container, "unhandled_message_count", 0))
    truncated = any("truncated" in warning.lower() for warning in container.warnings)
    incomplete = bool(
        truncated
        or container.undecoded_message_count
        or unhandled_cnt
        or container.corrupt_line_count
        or non_finite
    )
    warnings = [
        "Time, position, motion and numeric identifiers can identify people or locations. Review before sharing."
    ]
    if not strict:
        warnings.append("Unrecognized text, field names and receipt paths can remain. Use --strict-allowlist to omit them.")
        warnings.extend(container.warnings)
    else:
        if container.skipped_non_kinematic_count:
            warnings.append(f"Excluded {container.skipped_non_kinematic_count} auxiliary non-kinematic message(s) per explicit opt-in.")
        if unhandled_cnt:
            warnings.append(f"{unhandled_cnt} structurally valid custom-schema message(s) were not mapped to sanitized telemetry.")
    if incomplete:
        warnings.append(
            "Incomplete input. No output was written. Any existing destination is unchanged."
        )
        if truncated:
            warnings.append("The container row limit was reached.")
    dropped = empty = 0
    digest = None
    if not incomplete:
        if strict:
            for index, row in enumerate(frames):
                frames[index], removed = telemetry_only(row)
                dropped += removed
        empty = sum(not row for row in frames)
        if empty:
            warnings.append(f"{empty} frame(s) contain no retained fields. Empty objects preserve row order.")
        digest = _write_filtered_rows(dst, frames)
    return SanitizeReport(
        input_file=None if strict else src.name,
        output_file=None if strict else str(dst),
        file_format=container.file_format,
        frame_count=len(frames),
        stripped_biometric_count=container.stripped_biometric_count + dropped,
        stripped_biometric_keys=container.stripped_biometric_keys,
        output_sha256=digest,
        undecoded_message_count=container.undecoded_message_count,
        corrupt_line_count=container.corrupt_line_count,
        non_finite_value_count=non_finite,
        warnings=warnings,
        mode="telemetry_only" if strict else "filtered",
        coverage_status="INCOMPLETE" if incomplete else "COMPLETE",
        output_written=not incomplete,
        allowlist_dropped_count=dropped,
        empty_frame_count=empty,
    )


def _serialize_sanitized_mcap_bytes(frames: list[dict[str, Any]]) -> bytes:
    """Write a spec-compliant, CRC32-verified MCAP v0 container for sanitized telemetry rows."""
    import struct
    import zlib
    from .mcap_integrity import (
        MCAP_MAGIC,
        OP_CHANNEL,
        OP_DATA_END,
        OP_FOOTER,
        OP_HEADER,
        OP_MESSAGE,
        OP_SCHEMA,
        OP_STATISTICS,
    )

    def _rec(op: int, payload: bytes) -> bytes:
        return struct.pack("<BQ", op, len(payload)) + payload

    def _bstr(data: bytes) -> bytes:
        return struct.pack("<I", len(data)) + data

    schema_rec = _rec(
        OP_SCHEMA,
        struct.pack("<H", 1) + _bstr(b"worldflux.sanitized.telemetry.v1") + _bstr(b"jsonschema") + _bstr(b"{}"),
    )
    channel_rec = _rec(
        OP_CHANNEL,
        struct.pack("<HH", 1, 1)
        + _bstr(b"/worldflux/sanitized_telemetry")
        + _bstr(b"json")
        + struct.pack("<I", 0),
    )
    header_rec = _rec(OP_HEADER, _bstr(b"") + _bstr(b"worldflux-sanitize"))
    data_parts = [MCAP_MAGIC, header_rec, schema_rec, channel_rec]
    first_ts: int | None = None
    last_ts = 0
    for idx, frame in enumerate(frames):
        ts_ns_raw = frame.get("timestamp_ns")
        if ts_ns_raw is not None:
            if type(ts_ns_raw) is not int:
                raise ValueError("Expected integer timestamp_ns for MCAP export.")
            log_ns = ts_ns_raw
        else:
            ts_val = frame.get("timestamp")
            if ts_val is None:
                log_ns = idx
            elif _is_finite_num(ts_val) and 0 <= ts_val <= 2**64 / 1_000_000_000:
                log_ns = round(ts_val * 1_000_000_000)
            else:
                raise ValueError("Invalid timestamp for MCAP export.")
        if not 0 <= log_ns < 2**64:
            raise ValueError("MCAP timestamp exceeds the unsigned 64-bit nanosecond range.")
        first_ts = log_ns if first_ts is None else min(first_ts, log_ns)
        last_ts = max(last_ts, log_ns)
        body = json.dumps(frame, ensure_ascii=False, allow_nan=False).encode("utf-8")
        data_parts.append(_rec(OP_MESSAGE, struct.pack("<HIQQ", 1, idx, log_ns, log_ns) + body))
    data_section = b"".join(data_parts)
    data_crc = zlib.crc32(data_section) & 0xFFFFFFFF
    data_end_rec = _rec(OP_DATA_END, struct.pack("<I", data_crc))
    summary_start = len(data_section) + len(data_end_rec)
    cmap = struct.pack("<HQ", 1, len(frames)) if frames else b""
    stats_payload = (
        struct.pack(
            "<QHIIIIQQ",
            len(frames),
            1,
            1,
            0,
            0,
            0,
            first_ts if first_ts is not None else 0,
            last_ts,
        )
        + struct.pack("<I", len(cmap))
        + cmap
    )
    summary_section = schema_rec + channel_rec + _rec(OP_STATISTICS, stats_payload)
    footer_prefix = struct.pack("<QQ", summary_start, 0)
    summary_crc = zlib.crc32(summary_section + struct.pack("<BQ", OP_FOOTER, 20) + footer_prefix) & 0xFFFFFFFF
    footer_rec = _rec(OP_FOOTER, footer_prefix + struct.pack("<I", summary_crc))
    return data_section + data_end_rec + summary_section + footer_rec + MCAP_MAGIC


def _write_filtered_rows(dst: Path, frames: list[dict[str, Any]]) -> str:
    """Commit a complete output beside its destination, never a partial stream."""
    import os

    dst.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    temporary: Path | None = None
    suffix = dst.suffix.lower()
    try:
        with tempfile.NamedTemporaryFile(dir=dst.parent, prefix=".worldflux-", delete=False) as stream:
            temporary = Path(stream.name)
            if suffix == ".mcap":
                payload = _serialize_sanitized_mcap_bytes(frames)
                stream.write(payload)
                digest.update(payload)
            elif suffix == ".json":
                pieces = json.JSONEncoder(indent=2, ensure_ascii=False, allow_nan=False).iterencode({"frames": frames})
                for piece in pieces:
                    encoded = piece.encode("utf-8")
                    stream.write(encoded)
                    digest.update(encoded)
                stream.write(b"\n")
                digest.update(b"\n")
            else:
                pieces = (
                    json.dumps(frame, ensure_ascii=False, allow_nan=False) + "\n" for frame in frames
                )
                for piece in pieces:
                    encoded = piece.encode("utf-8")
                    stream.write(encoded)
                    digest.update(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(dst)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return digest.hexdigest()
