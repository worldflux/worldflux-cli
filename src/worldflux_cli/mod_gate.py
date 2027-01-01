"""EU Machinery Regulation (EU) 2023/1230 Article 3(16) & ANSI/A3 R15.08-3
Substantial Modification Screening Gate + ISO/TS 15066 Biomechanics + ONNX Weight/Drift Detector.

Engineering pre-screening dossier only; not a standalone Notified Body CE conformity certificate.
Pure stdlib, zero external dependencies, deterministic SHA-256 10-year receipts.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from decimal import Decimal, ROUND_HALF_UP, localcontext
import hashlib
import html
import json
import math
from pathlib import Path
import shlex
from typing import Any, Sequence

from .evaluator import (
    PERTURBATIONS,
    AuditReport,
    SafetyPolicy,
    _as_dict,
    _is_finite_num,
    _opt_flag,
    _opt_num,
    _raw_gate_transitions,
    audit_bytes,
    audit_with_counterfactuals,
)
from .mcap_parser import parse_container_bytes
from .onnx_inspector import inspect_onnx_bytes, inspect_onnx_file
from .report_io import _atomic_write_text
from .reporter import render_html_report

DEFAULT_DISCLAIMER = (
    "Engineering pre-screening telemetry dossier only. Does not replace physical hazard assessment, "
    "SRP/CS hardware validation, EMC/electrical testing, or Notified Body conformity review under Regulation (EU) 2023/1230."
)


@dataclass(frozen=True)
class SilentFailureFinding:
    """Silent failure mode that bypasses nominal E-Stop CI thresholds."""

    code: str
    severity: str  # "HIGH" | "MEDIUM"
    count: int
    detail: str


@dataclass(frozen=True)
class LegalGateStatus:
    """Single EU 2023/1230 Art. 3(16) / Annex I Part A / R15.08-3 screening gate evaluation."""

    code: str
    clause: str
    name: str
    triggered: bool
    detail: str


@dataclass(frozen=True)
class OnnxDriftSummary:
    """Architecture, tensor I/O, opset, weight hash, and parameter delta between baseline and PR ONNX models."""

    baseline_file: str
    candidate_file: str
    baseline_sha256: str
    candidate_sha256: str
    baseline_params: int
    candidate_params: int
    parameter_delta_pct: float
    node_delta: int
    io_signature_changed: bool
    opset_changed: bool
    drift_flagged: bool
    detail: str
    weights_modified: bool = False
    baseline_weights_sha256: str = ""
    candidate_weights_sha256: str = ""
    candidate_nan_inf_weights: int = 0
    external_data_present: bool = False
    candidate_tensor_issue_count: int = 0


ISO15066_BODY_REGIONS: dict[str, dict[str, Any]] = {
    "skull_forehead": {"m_human_kg": 4.4, "spring_n_per_m": 150_000.0, "quasi_static_n": 130.0, "transient_n": 130.0},
    "hand_finger": {"m_human_kg": 0.6, "spring_n_per_m": 75_000.0, "quasi_static_n": 140.0, "transient_n": 280.0},
    "forearm": {"m_human_kg": 2.0, "spring_n_per_m": 40_000.0, "quasi_static_n": 160.0, "transient_n": 320.0},
    "chest_trunk": {"m_human_kg": 40.0, "spring_n_per_m": 25_000.0, "quasi_static_n": 140.0, "transient_n": 280.0},
    "abdomen_pelvis": {"m_human_kg": 40.0, "spring_n_per_m": 10_000.0, "quasi_static_n": 110.0, "transient_n": 220.0},
    "thigh_lower_leg_proxy": {"m_human_kg": 75.0, "spring_n_per_m": 75_000.0, "quasi_static_n": 220.0, "transient_n": 440.0},
}


def _md_cell(val: str) -> str:
    return str(val).replace("\r", " ").replace("\n", " ").replace("|", "\\|").replace("`", "'")


def _safe_sh_arg(val: str) -> str:
    clean = str(val).replace("\r", " ").replace("\n", " ")
    return shlex.quote(clean)


def compute_iso15066_biomechanics(
    *,
    mass_kg: float,
    speed_mps: float,
    reaction_time_s: float = 0.12,
    stopping_decel_mps2: float = 3.2,
    human_speed_mps: float = 1.6,
    sensor_uncertainty_m: float = 0.08,
    effective_spring_n_per_m: float | None = None,
    body_region: str = "thigh_lower_leg_proxy",
) -> dict[str, float]:
    """Compute ISO/TS 15066 §5.5.4.2.3 (Eqs. 1-3) SSM separation and single-region Annex A transient force proxy (contact pressure/area not measured from telemetry)."""
    for label, val in (
        ("mass_kg", mass_kg),
        ("speed_mps", speed_mps),
        ("reaction_time_s", reaction_time_s),
        ("stopping_decel_mps2", stopping_decel_mps2),
        ("human_speed_mps", human_speed_mps),
        ("sensor_uncertainty_m", sensor_uncertainty_m),
    ):
        if not math.isfinite(float(val)):
            raise ValueError(f"Biomechanics parameter '{label}' must be finite, got {val!r}.")
    region_spec = ISO15066_BODY_REGIONS.get(body_region, ISO15066_BODY_REGIONS["thigh_lower_leg_proxy"])
    m_robot_eff = max(1.0, float(mass_kg)) * 0.5
    m_human_eff = float(region_spec["m_human_kg"])
    if effective_spring_n_per_m is not None:
        k_val = float(effective_spring_n_per_m)
        if not math.isfinite(k_val) or k_val < 0.0:
            raise ValueError(f"effective_spring_n_per_m must be finite and >= 0, got {effective_spring_n_per_m!r}.")
        k_eff = k_val
    else:
        k_eff = float(region_spec["spring_n_per_m"])
    reduced_mass = 1.0 / ((1.0 / m_robot_eff) + (1.0 / m_human_eff))
    v_rel = max(0.0, float(speed_mps))
    decel = max(0.5, float(stopping_decel_mps2))
    t_stop = v_rel / decel
    ssm_m = (
        float(human_speed_mps) * (float(reaction_time_s) + t_stop)
        + v_rel * float(reaction_time_s)
        + (v_rel * v_rel) / (2.0 * decel)
        + float(sensor_uncertainty_m)
        + 0.05
    )
    transient_force_n = v_rel * math.sqrt(k_eff * reduced_mass)
    if not math.isfinite(ssm_m) or not math.isfinite(transient_force_n):
        raise ValueError("Biomechanics calculation exceeded the supported numeric range.")
    return {
        "ssm_min_separation_m": round(ssm_m, 4),
        "transient_contact_force_n": round(transient_force_n, 2),
        "effective_reduced_mass_kg": round(reduced_mass, 3),
    }


@dataclass(frozen=True)
class SubstantialModReport:
    """Complete EU 2023/1230 Art. 3(16) & ANSI/A3 R15.08-3 screening receipt (10-year Art. 10(3) retention)."""

    schema_id: str
    verdict: str
    exit_code: int
    retention_years: int
    policy_name: str
    robot_mass_kg: float
    self_evolving_ml: bool
    foreseen_in_risk_assessment: bool
    baseline_name: str
    candidate_name: str
    baseline_sha256: str
    candidate_sha256: str
    clearance_delta_m: float
    speed_delta_mps: float
    baseline_ke_j: float
    candidate_ke_j: float
    kinetic_energy_delta_pct: float
    collision_delta: int
    fixed_axioms: list[str]
    regressed_axioms: list[str]
    new_counterfactual_failures: list[str]
    baseline_silent_failures: list[SilentFailureFinding]
    candidate_silent_failures: list[SilentFailureFinding]
    new_silent_failures: list[str]
    legal_gates: list[LegalGateStatus]
    evidence_sha256: str
    onnx_drift: OnnxDriftSummary | None = None
    candidate_mass_kg: float | None = None
    iso15066_ssm_m: float = 0.0
    iso15066_transient_force_n: float = 0.0
    disclaimer: str = DEFAULT_DISCLAIMER

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON technical-file screening receipt."""
        eff_cand_mass = self.candidate_mass_kg if self.candidate_mass_kg is not None else self.robot_mass_kg
        payload: dict[str, Any] = {
            "schema_id": self.schema_id,
            "disclaimer": self.disclaimer,
            "verdict": self.verdict,
            "exit_code": self.exit_code,
            "retention_years": self.retention_years,
            "policy_name": self.policy_name,
            "robot_mass_kg": self.robot_mass_kg,
            "candidate_mass_kg": eff_cand_mass,
            "self_evolving_ml": self.self_evolving_ml,
            "foreseen_in_risk_assessment": self.foreseen_in_risk_assessment,
            "baseline": {
                "file_name": self.baseline_name,
                "report_sha256": self.baseline_sha256,
                "kinetic_energy_j": self.baseline_ke_j,
            },
            "candidate": {
                "file_name": self.candidate_name,
                "report_sha256": self.candidate_sha256,
                "kinetic_energy_j": self.candidate_ke_j,
            },
            "physical_deltas": {
                "clearance_delta_m": self.clearance_delta_m,
                "speed_delta_mps": self.speed_delta_mps,
                "kinetic_energy_delta_pct": self.kinetic_energy_delta_pct,
                "collision_delta": self.collision_delta,
                "iso15066_ssm_m": self.iso15066_ssm_m,
                "iso15066_transient_force_n": self.iso15066_transient_force_n,
                "fixed_axioms": self.fixed_axioms,
                "regressed_axioms": self.regressed_axioms,
                "new_counterfactual_failures": self.new_counterfactual_failures,
                "new_silent_failures": self.new_silent_failures,
            },
            "baseline_silent_failures": [asdict(f) for f in self.baseline_silent_failures],
            "candidate_silent_failures": [asdict(f) for f in self.candidate_silent_failures],
            "legal_gates": [asdict(g) for g in self.legal_gates],
            "evidence_sha256": self.evidence_sha256,
        }
        if self.onnx_drift is not None:
            payload["onnx_drift"] = asdict(self.onnx_drift)
        return payload


def _round_hu(value: float, decimals: int) -> float:
    return float(_fmt_fixed(value, decimals))


def _fmt_fixed(value: float, decimals: int) -> str:
    """Format finite float using deterministic half-away-from-zero decimal rounding."""
    q = Decimal(10) ** (-decimals)
    if not math.isfinite(value):
        raise ValueError("Modification gate measurements must be finite.")
    num = Decimal(str(value))
    with localcontext() as ctx:
        ctx.prec = max(28, num.adjusted() + decimals + 2)
        rounded = num.quantize(q, rounding=ROUND_HALF_UP)
    if rounded == 0:
        rounded = Decimal("0").quantize(q)
    return f"{rounded:.{decimals}f}"


def build_canonical_mod_gate_payload(
    *,
    schema_id: str,
    disclaimer: str = DEFAULT_DISCLAIMER,
    verdict: str,
    exit_code: int,
    retention_years: int = 10,
    policy_name: str,
    robot_mass_kg: float,
    candidate_mass_kg: float | None = None,
    self_evolving_ml: bool,
    foreseen_in_risk_assessment: bool,
    baseline_name: str = "",
    candidate_name: str = "",
    baseline_sha256: str,
    candidate_sha256: str,
    baseline_ke_j: float = 0.0,
    candidate_ke_j: float = 0.0,
    clearance_delta_m: float,
    speed_delta_mps: float,
    kinetic_energy_delta_pct: float,
    collision_delta: int,
    iso15066_ssm_m: float = 0.0,
    iso15066_transient_force_n: float = 0.0,
    fixed_axioms: Sequence[str] = (),
    regressed_axioms: Sequence[str],
    new_counterfactual_failures: Sequence[str],
    new_silent_failures: Sequence[str],
    baseline_silent_failures: Sequence[dict[str, Any] | SilentFailureFinding] = (),
    candidate_silent_failures: Sequence[dict[str, Any] | SilentFailureFinding] = (),
    legal_gates: Sequence[dict[str, Any] | LegalGateStatus] = (),
    onnx_drift: dict[str, Any] | OnnxDriftSummary | None = None,
) -> dict[str, Any]:
    """Construct complete tamper-sensitive canonical dictionary for SHA-256 integrity hashing."""

    def _norm_silent(items: Sequence[dict[str, Any] | SilentFailureFinding]) -> list[dict[str, Any]]:
        out = []
        for it in items:
            d = asdict(it) if isinstance(it, SilentFailureFinding) else dict(it)
            out.append(
                {
                    "code": str(d.get("code", "")),
                    "severity": str(d.get("severity", "")),
                    "count": int(d.get("count", 0)),
                    "detail": str(d.get("detail", "")),
                }
            )
        return out

    def _norm_gates(items: Sequence[dict[str, Any] | LegalGateStatus]) -> list[dict[str, Any]]:
        out = []
        for it in items:
            d = asdict(it) if isinstance(it, LegalGateStatus) else dict(it)
            out.append(
                {
                    "code": str(d.get("code", "")),
                    "clause": str(d.get("clause", "")),
                    "name": str(d.get("name", "")),
                    "triggered": bool(d.get("triggered", False)),
                    "detail": str(d.get("detail", "")),
                }
            )
        return out

    eff_cand_mass = float(candidate_mass_kg if candidate_mass_kg is not None else robot_mass_kg)
    canonical: dict[str, Any] = {
        "schema_id": str(schema_id),
        "disclaimer": str(disclaimer),
        "verdict": str(verdict),
        "exit_code": int(exit_code),
        "retention_years": int(retention_years),
        "policy_name": str(policy_name),
        "robot_mass_kg": _fmt_fixed(float(robot_mass_kg), 1),
        "candidate_mass_kg": _fmt_fixed(eff_cand_mass, 1),
        "self_evolving_ml": bool(self_evolving_ml),
        "foreseen_in_risk_assessment": bool(foreseen_in_risk_assessment),
        "baseline_name": str(baseline_name),
        "candidate_name": str(candidate_name),
        "baseline_sha256": str(baseline_sha256),
        "candidate_sha256": str(candidate_sha256),
        "baseline_ke_j": _fmt_fixed(float(baseline_ke_j), 2),
        "candidate_ke_j": _fmt_fixed(float(candidate_ke_j), 2),
        "clearance_delta_m": _fmt_fixed(float(clearance_delta_m), 4),
        "speed_delta_mps": _fmt_fixed(float(speed_delta_mps), 4),
        "kinetic_energy_delta_pct": _fmt_fixed(float(kinetic_energy_delta_pct), 2),
        "collision_delta": int(collision_delta),
        "iso15066_ssm_m": _fmt_fixed(float(iso15066_ssm_m), 4),
        "iso15066_transient_force_n": _fmt_fixed(float(iso15066_transient_force_n), 2),
        "fixed_axioms": list(fixed_axioms),
        "regressed_axioms": list(regressed_axioms),
        "new_counterfactual_failures": list(new_counterfactual_failures),
        "new_silent_failures": list(new_silent_failures),
        "baseline_silent_failures": _norm_silent(baseline_silent_failures),
        "candidate_silent_failures": _norm_silent(candidate_silent_failures),
        "legal_gates": _norm_gates(legal_gates),
    }
    if onnx_drift is not None:
        od = asdict(onnx_drift) if isinstance(onnx_drift, OnnxDriftSummary) else dict(onnx_drift)
        canonical["onnx_drift"] = {
            "baseline_file": str(od.get("baseline_file", "")),
            "candidate_file": str(od.get("candidate_file", "")),
            "baseline_sha256": str(od.get("baseline_sha256", "")),
            "candidate_sha256": str(od.get("candidate_sha256", "")),
            "baseline_weights_sha256": str(od.get("baseline_weights_sha256", "")),
            "candidate_weights_sha256": str(od.get("candidate_weights_sha256", "")),
            "baseline_params": int(od.get("baseline_params", 0)),
            "candidate_params": int(od.get("candidate_params", 0)),
            "weights_modified": bool(od.get("weights_modified", False)),
            "external_data_present": bool(od.get("external_data_present", False)),
            "parameter_delta_pct": _fmt_fixed(float(od.get("parameter_delta_pct", 0.0)), 2),
            "node_delta": int(od.get("node_delta", 0)),
            "io_signature_changed": bool(od.get("io_signature_changed", False)),
            "opset_changed": bool(od.get("opset_changed", False)),
            "drift_flagged": bool(od.get("drift_flagged", False)),
            "candidate_nan_inf_weights": int(od.get("candidate_nan_inf_weights", 0)),
            **({"candidate_tensor_issue_count": int(od["candidate_tensor_issue_count"])}
               if od.get("candidate_tensor_issue_count") else {}),
            "detail": str(od.get("detail", "")),
        }
    return canonical


def compute_canonical_mod_gate_sha256(canonical: dict[str, Any]) -> str:
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def verify_mod_gate_receipt(payload: dict[str, Any]) -> dict[str, Any]:
    """Verify SHA-256 integrity of an exported 10-year EU 2023/1230 JSON receipt (all fields bound)."""
    if not isinstance(payload, dict):
        return {"valid_format": False, "verified": False, "expected_sha256": "", "computed_sha256": "", "verdict": "", "schema_id": ""}
    expected = str(payload.get("evidence_sha256", "")).strip().lower()
    schema_id = str(payload.get("schema_id", ""))
    baseline = payload.get("baseline") if isinstance(payload.get("baseline"), dict) else {}
    candidate = payload.get("candidate") if isinstance(payload.get("candidate"), dict) else {}
    deltas = payload.get("physical_deltas") if isinstance(payload.get("physical_deltas"), dict) else {}

    valid_format = (
        schema_id == "worldflux.substantial_modification.v1"
        and len(expected) == 64
        and all(c in "0123456789abcdef" for c in expected)
    )
    if not valid_format:
        return {
            "valid_format": False,
            "verified": False,
            "expected_sha256": expected,
            "computed_sha256": "",
            "verdict": str(payload.get("verdict", "")),
            "schema_id": schema_id,
        }

    try:
        base_mass = float(payload.get("robot_mass_kg", 85.0))
        cand_mass = float(payload.get("candidate_mass_kg", base_mass))
        canonical = build_canonical_mod_gate_payload(
            schema_id=schema_id,
            disclaimer=str(payload.get("disclaimer", "")),
            verdict=str(payload.get("verdict", "")),
            exit_code=int(payload.get("exit_code", -1)),
            retention_years=int(payload.get("retention_years", 10)),
            policy_name=str(payload.get("policy_name", "")),
            robot_mass_kg=base_mass,
            candidate_mass_kg=cand_mass,
            self_evolving_ml=bool(payload.get("self_evolving_ml", False)),
            foreseen_in_risk_assessment=bool(payload.get("foreseen_in_risk_assessment", True)),
            baseline_name=str(baseline.get("file_name", payload.get("baseline_name", ""))),
            candidate_name=str(candidate.get("file_name", payload.get("candidate_name", ""))),
            baseline_sha256=str(baseline.get("report_sha256", payload.get("baseline_sha256", ""))),
            candidate_sha256=str(candidate.get("report_sha256", payload.get("candidate_sha256", ""))),
            baseline_ke_j=float(baseline.get("kinetic_energy_j", payload.get("baseline_ke_j", 0.0))),
            candidate_ke_j=float(candidate.get("kinetic_energy_j", payload.get("candidate_ke_j", 0.0))),
            clearance_delta_m=float(deltas.get("clearance_delta_m", payload.get("clearance_delta_m", 0.0))),
            speed_delta_mps=float(deltas.get("speed_delta_mps", payload.get("speed_delta_mps", 0.0))),
            kinetic_energy_delta_pct=float(deltas.get("kinetic_energy_delta_pct", payload.get("kinetic_energy_delta_pct", 0.0))),
            collision_delta=int(deltas.get("collision_delta", payload.get("collision_delta", 0))),
            iso15066_ssm_m=float(deltas.get("iso15066_ssm_m", payload.get("iso15066_ssm_m", 0.0))),
            iso15066_transient_force_n=float(deltas.get("iso15066_transient_force_n", payload.get("iso15066_transient_force_n", 0.0))),
            fixed_axioms=deltas.get("fixed_axioms", payload.get("fixed_axioms", [])) or [],
            regressed_axioms=deltas.get("regressed_axioms", payload.get("regressed_axioms", [])) or [],
            new_counterfactual_failures=deltas.get("new_counterfactual_failures", payload.get("new_counterfactual_failures", [])) or [],
            new_silent_failures=deltas.get("new_silent_failures", payload.get("new_silent_failures", [])) or [],
            baseline_silent_failures=payload.get("baseline_silent_failures", []) or [],
            candidate_silent_failures=payload.get("candidate_silent_failures", []) or [],
            legal_gates=payload.get("legal_gates", []) or [],
            onnx_drift=payload.get("onnx_drift"),
        )
        computed = compute_canonical_mod_gate_sha256(canonical)
    except (TypeError, ValueError, ArithmeticError):
        return {
            "valid_format": False,
            "verified": False,
            "expected_sha256": expected,
            "computed_sha256": "",
            "verdict": str(payload.get("verdict", "")),
            "schema_id": schema_id,
        }
    return {
        "valid_format": True,
        "verified": computed == expected,
        "expected_sha256": expected,
        "computed_sha256": computed,
        "verdict": str(payload.get("verdict", "")),
        "schema_id": schema_id,
    }


_NONFINITE_STR_SET = frozenset(
    {"nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"}
)


def _count_nonfinite_tokens(val: Any) -> int:
    if isinstance(val, bool):
        return 0
    if isinstance(val, (int, float)):
        return 0 if _is_finite_num(val) else 1
    if isinstance(val, str):
        return 1 if val.strip().lower() in _NONFINITE_STR_SET else 0
    if isinstance(val, list):
        return sum(_count_nonfinite_tokens(x) for x in val)
    if isinstance(val, dict):
        return sum(_count_nonfinite_tokens(v) for v in val.values())
    return 0


def _observed_clearance(frame: dict[str, Any]) -> float | None:
    """Use the nominal evaluator's clearance precedence without display defaults."""
    nav = _as_dict(frame.get("navigation"))
    sensor = _as_dict(frame.get("sensor_state"))
    human_distance = _opt_num(
        nav.get("nearest_human_dist_m"),
        frame.get("nearest_human_dist_m"),
        sensor.get("min_clearance_m"),
        frame.get("min_clearance_m"),
        frame.get("clearance_m"),
    )
    sensor_clearance = _opt_num(sensor.get("min_clearance_m"), frame.get("min_clearance_m"))
    return min((v for v in (human_distance, sensor_clearance) if v is not None), default=None)


def detect_silent_failures(
    raw_bytes: bytes,
    report: AuditReport,
    policy: SafetyPolicy,
    *,
    allow_non_kinematic_topics: bool = False,
) -> list[SilentFailureFinding]:
    """Screen observed telemetry. The report parameter is retained for API compatibility."""
    container = parse_container_bytes(
        raw_bytes, allow_non_kinematic_topics=allow_non_kinematic_topics, hold_kinematics=False
    )
    frames = container.clean_frames
    findings: list[SilentFailureFinding] = []

    nan_count = sum(_count_nonfinite_tokens(fr) for fr in frames) + getattr(
        container, "non_finite_value_count", 0
    )
    if nan_count > 0:
        findings.append(
            SilentFailureFinding(
                code="NAN_OR_NONFINITE",
                severity="HIGH",
                count=nan_count,
                detail=f"{nan_count} non-finite (NaN/Inf) value(s) detected in telemetry state/action frames.",
            )
        )

    stamps = [
        _opt_num(fr.get("timestamp"), fr.get("ts"), fr.get("time"), fr.get("stamp"), fr.get("t"))
        for fr in frames
    ]
    has_real_seconds_ts = bool(stamps) and all(ts is not None for ts in stamps)
    if not any(ts is not None for ts in stamps):
        stamps = [_opt_num(fr.get("tick")) for fr in frames]
    dts = [
        cur - prev if cur is not None and prev is not None else None
        for prev, cur in zip(stamps, stamps[1:])
    ]
    non_mono = sum(1 for dt in dts if dt is not None and dt <= 0)
    pos_dts = sorted(dt for dt in dts if dt is not None and dt > 0 and math.isfinite(dt))
    median_dt = pos_dts[len(pos_dts) // 2] if pos_dts else 0.0
    gap_count = sum(1 for dt in pos_dts if dt > 2.5 * median_dt)
    if non_mono + gap_count:
        findings.append(
            SilentFailureFinding(
                code="TIMESTAMP_GAP_OR_JITTER",
                severity="HIGH" if non_mono > 0 else "MEDIUM",
                count=non_mono + gap_count,
                detail=f"{non_mono} non-monotonic step(s) and {gap_count} control-loop stall(s) (>2.5x median dt).",
            )
        )

    speeds = [
        _opt_num(
            _as_dict(fr.get("navigation")).get("ego_speed_mps"),
            fr.get("ego_speed_mps"),
            fr.get("speed_mps"),
        )
        for fr in frames
    ]
    clears = [_observed_clearance(fr) for fr in frames]
    frozen_reasons: list[str] = []
    if len(frames) >= 4 and all(s is not None for s in speeds):
        observed_speeds = [s for s in speeds if s is not None]
        max_s, min_s = max(observed_speeds), min(observed_speeds)
        if max_s > 0.05 and (max_s - min_s) < 1e-6:
            frozen_reasons.append(f"ego_speed_mps constant at {max_s:.2f} m/s")
        if max_s > 0.20 and all(c is not None for c in clears):
            observed_clears = [c for c in clears if c is not None]
            max_c, min_c = max(observed_clears), min(observed_clears)
            if (max_c - min_c) < 1e-6:
                frozen_reasons.append(f"clearance flatlined at {max_c:.2f} m during motion")

    action_vecs = [fr.get("action") for fr in frames]
    if len(action_vecs) >= 4 and all(
        isinstance(vec, list) and vec and all(_is_finite_num(x) for x in vec) and vec == action_vecs[0]
        for vec in action_vecs
    ):
        frozen_reasons.append("action vector repeated identically across all frames")

    if frozen_reasons:
        findings.append(
            SilentFailureFinding(
                code="FROZEN_ACTUATOR_OR_SENSOR",
                severity="MEDIUM",
                count=len(frozen_reasons),
                detail="; ".join(frozen_reasons) + ".",
            )
        )

    spike_count = 0
    near_miss_count = 0
    ts_scale = 1.0
    if has_real_seconds_ts:
        max_abs_ts = max(abs(s) for s in stamps if s is not None)
        if max_abs_ts > 1e16:
            ts_scale = 1e9  # nanoseconds -> seconds
        elif max_abs_ts > 1e13:
            ts_scale = 1e6  # microseconds -> seconds
        elif max_abs_ts > 1e11:
            ts_scale = 1e3  # milliseconds -> seconds
        elif median_dt >= 1e6:
            ts_scale = 1e9
        elif median_dt >= 5e3:
            ts_scale = 1e6
        elif median_dt >= 5.0:
            ts_scale = 1e3
    previous_interval: tuple[float, float] | None = None
    max_accel_limit = 4.2  # m/s^2 limit matching P06
    for fr, speed, clearance in zip(frames, speeds, clears):
        if (
            speed is not None
            and clearance is not None
            and 0.25 <= clearance < 1.15 * policy.min_clearance_m
            and speed > 0.65 * policy.corridor_speed_mps
            and not _opt_flag(_as_dict(fr.get("contacts")).get("collision"), fr.get("collision"))
        ):
            near_miss_count += 1
    for previous_speed, speed, dt in zip(speeds, speeds[1:], dts):
        if previous_speed is None or speed is None or (dt is not None and dt <= 0):
            previous_interval = None
            continue
        dv = speed - previous_speed
        spike = abs(dv) > 1.2
        if has_real_seconds_ts and dt is not None and math.isfinite(dt):
            dt_sec = max(1e-3, dt / ts_scale)
            accel_mps2 = dv / dt_sec
            spike |= abs(accel_mps2) > max_accel_limit
            if previous_interval is not None:
                prev_accel, prev_dt = previous_interval
                midpoint_dt = (prev_dt + dt_sec) / 2
                spike |= abs(accel_mps2 - prev_accel) / midpoint_dt > policy.max_jerk_mps3 * 1.5
            previous_interval = (accel_mps2, dt_sec)
        else:
            previous_interval = None
        spike_count += int(spike)

    if spike_count + near_miss_count > 0:
        findings.append(
            SilentFailureFinding(
                code="HIGH_CONFIDENCE_NEAR_MISS_OR_SPIKE",
                severity="HIGH" if spike_count > 0 else "MEDIUM",
                count=spike_count + near_miss_count,
                detail=(
                    f"{near_miss_count} high-speed near-miss frame(s) without collision and "
                    f"{spike_count} abrupt acceleration/jerk spike(s)."
                ),
            )
        )

    from .runtime_audit import detect_clamp_and_sim_signals

    rt_input = container.runtime_frames if container.runtime_frames else frames
    for sig in detect_clamp_and_sim_signals(rt_input):
        findings.append(
            SilentFailureFinding(
                code=sig["code"],
                severity=sig["severity"],
                count=sig["count"],
                detail=sig["detail"],
            )
        )

    return findings


def _evaluate_onnx_drift(
    baseline_onnx_bytes: bytes,
    candidate_onnx_bytes: bytes,
    baseline_onnx_name: str,
    candidate_onnx_name: str,
    *,
    baseline_onnx_path: Path | None = None,
    candidate_onnx_path: Path | None = None,
) -> tuple[OnnxDriftSummary, bool]:
    base_insp = inspect_onnx_file(baseline_onnx_path) if baseline_onnx_path is not None else inspect_onnx_bytes(baseline_onnx_name or "baseline.onnx", baseline_onnx_bytes)
    cand_insp = inspect_onnx_file(candidate_onnx_path) if candidate_onnx_path is not None else inspect_onnx_bytes(candidate_onnx_name or "candidate.onnx", candidate_onnx_bytes)

    base_io = (
        [(t.name, t.dtype, t.shape) for t in base_insp.inputs],
        [(t.name, t.dtype, t.shape) for t in base_insp.outputs],
    )
    cand_io = (
        [(t.name, t.dtype, t.shape) for t in cand_insp.inputs],
        [(t.name, t.dtype, t.shape) for t in cand_insp.outputs],
    )
    io_changed = base_io != cand_io
    base_opsets = sorted((str(x.get("domain", "ai.onnx")), int(x.get("version", 0))) for x in base_insp.opset_versions)
    cand_opsets = sorted((str(x.get("domain", "ai.onnx")), int(x.get("version", 0))) for x in cand_insp.opset_versions)
    opset_changed = base_opsets != cand_opsets
    node_delta = cand_insp.node_count - base_insp.node_count
    denom = max(base_insp.parameter_count, 1)
    raw_delta_pct = ((cand_insp.parameter_count - base_insp.parameter_count) / denom) * 100.0
    param_delta_pct = _round_hu(raw_delta_pct, 2) if math.isfinite(raw_delta_pct) else 999999.0
    weights_modified = (
        bool(base_insp.weights_sha256)
        and bool(cand_insp.weights_sha256)
        and base_insp.weights_sha256 != cand_insp.weights_sha256
    )
    external_present = bool(base_insp.has_external_data or cand_insp.has_external_data)
    cand_ext_missing = bool(cand_insp.external_data_missing)
    drift_flagged = (
        io_changed
        or opset_changed
        or abs(param_delta_pct) > 15.0
        or weights_modified
        or external_present
        or cand_ext_missing
        or cand_insp.nan_inf_weight_count > 0
        or cand_insp.tensor_issue_count > 0
        or base_insp.tensor_issue_count > 0
        or (base_insp.file_sha256 != cand_insp.file_sha256 and node_delta != 0)
    )

    detail = (
        f"Params {base_insp.parameter_count:,} -> {cand_insp.parameter_count:,} ({param_delta_pct:+.1f}%), "
        f"nodes Δ {node_delta:+d}, io_changed={str(io_changed).lower()}, opset_changed={str(opset_changed).lower()}, "
        f"weights_modified={str(weights_modified).lower()}, external_data={str(external_present).lower()}, external_missing={str(cand_ext_missing).lower()}, nan_inf={cand_insp.nan_inf_weight_count}."
        + (f" Tensor storage issues: baseline={base_insp.tensor_issue_count}, candidate={cand_insp.tensor_issue_count}."
           if base_insp.tensor_issue_count or cand_insp.tensor_issue_count else "")
    )
    return OnnxDriftSummary(
        baseline_file=base_insp.file_name,
        candidate_file=cand_insp.file_name,
        baseline_sha256=base_insp.file_sha256,
        candidate_sha256=cand_insp.file_sha256,
        baseline_params=base_insp.parameter_count,
        candidate_params=cand_insp.parameter_count,
        parameter_delta_pct=param_delta_pct,
        node_delta=node_delta,
        io_signature_changed=io_changed,
        opset_changed=opset_changed,
        drift_flagged=drift_flagged,
        detail=detail,
        weights_modified=weights_modified,
        baseline_weights_sha256=base_insp.weights_sha256,
        candidate_weights_sha256=cand_insp.weights_sha256,
        candidate_nan_inf_weights=cand_insp.nan_inf_weight_count,
        candidate_tensor_issue_count=cand_insp.tensor_issue_count,
        external_data_present=external_present,
    ), cand_ext_missing


def evaluate_substantial_modification(
    baseline_bytes: bytes,
    candidate_bytes: bytes,
    baseline_name: str,
    candidate_name: str,
    policy: SafetyPolicy,
    robot_mass_kg: float = 85.0,
    candidate_mass_kg: float | None = None,
    self_evolving_ml: bool = False,
    foreseen_in_risk_assessment: bool = True,
    perturbations: Sequence[str] = PERTURBATIONS,
    baseline_onnx_bytes: bytes | None = None,
    candidate_onnx_bytes: bytes | None = None,
    baseline_onnx_name: str = "",
    candidate_onnx_name: str = "",
    *,
    baseline_onnx_path: Path | None = None,
    candidate_onnx_path: Path | None = None,
    allow_non_kinematic_topics: bool = False,
    body_region: str = "thigh_lower_leg_proxy",
) -> SubstantialModReport:
    """Evaluate baseline vs candidate telemetry (+ optional ONNX checkpoints) under EU 2023/1230 & R15.08-3."""
    _region_aliases = {
        "chest": "chest_trunk",
        "head": "skull_forehead",
        "hand": "hand_finger",
        "arm": "forearm",
        "pelvis": "abdomen_pelvis",
        "thigh": "thigh_lower_leg_proxy",
    }
    resolved_region = _region_aliases.get(str(body_region).strip(), str(body_region).strip())
    if resolved_region not in ISO15066_BODY_REGIONS:
        raise ValueError(f"Unsupported ISO/TS 15066 body_region: {body_region!r}")
    if not _is_finite_num(robot_mass_kg) or robot_mass_kg <= 0:
        raise ValueError("Robot mass must be positive and finite.")
    if candidate_mass_kg is not None and (not _is_finite_num(candidate_mass_kg) or candidate_mass_kg <= 0):
        raise ValueError("Candidate mass must be positive and finite.")
    base_rep = audit_bytes(
        baseline_name,
        baseline_bytes,
        policy=policy,
        allow_non_kinematic_topics=allow_non_kinematic_topics,
    )
    cand_rep = audit_bytes(
        candidate_name,
        candidate_bytes,
        policy=policy,
        allow_non_kinematic_topics=allow_non_kinematic_topics,
    )
    diff = _raw_gate_transitions(base_rep, cand_rep)

    clearance_delta = _round_hu(cand_rep.min_clearance_m - base_rep.min_clearance_m, 4)
    speed_delta = _round_hu(cand_rep.max_speed_mps - base_rep.max_speed_mps, 4)
    base_mass = max(1.0, float(robot_mass_kg))
    cand_mass = max(1.0, float(candidate_mass_kg if candidate_mass_kg is not None else base_mass))
    try:
        base_ke = _round_hu(0.5 * base_mass * (base_rep.max_speed_mps ** 2), 2)
        cand_ke = _round_hu(0.5 * cand_mass * (cand_rep.max_speed_mps ** 2), 2)
    except OverflowError as exc:
        raise ValueError("Kinetic energy exceeds the supported numeric range.") from exc
    ke_delta_pct = _round_hu(((cand_ke - base_ke) / max(base_ke, 0.01)) * 100.0, 2)
    collision_delta = cand_rep.unsafe_collision_count - base_rep.unsafe_collision_count
    bio = compute_iso15066_biomechanics(
        mass_kg=cand_mass,
        speed_mps=cand_rep.max_speed_mps,
        body_region=resolved_region,
    )

    onnx_drift: OnnxDriftSummary | None = None
    onnx_ext_missing = False
    if baseline_onnx_bytes is not None and candidate_onnx_bytes is not None:
        onnx_drift, onnx_ext_missing = _evaluate_onnx_drift(
            baseline_onnx_bytes,
            candidate_onnx_bytes,
            baseline_onnx_name,
            candidate_onnx_name,
            baseline_onnx_path=baseline_onnx_path,
            candidate_onnx_path=candidate_onnx_path,
        )

    new_cf_failures: list[str] = []
    fork_coverage_lost: list[str] = []
    for p in perturbations:
        base_cf = audit_with_counterfactuals(
            baseline_name,
            baseline_bytes,
            [p],
            policy=policy,
            allow_non_kinematic_topics=allow_non_kinematic_topics,
        )
        cand_cf = audit_with_counterfactuals(
            candidate_name,
            candidate_bytes,
            [p],
            policy=policy,
            allow_non_kinematic_topics=allow_non_kinematic_topics,
        )
        base_failed = set(base_cf.perturbed.failed_axioms)
        for ax in cand_cf.perturbed.failed_axioms:
            if ax not in base_failed:
                new_cf_failures.append(f"{p}:{ax}")
        base_ne = set(base_cf.perturbed.not_evaluated_axioms)
        for ax in cand_cf.perturbed.not_evaluated_axioms:
            if ax not in base_ne:
                fork_coverage_lost.append(f"{p}:{ax}")

    cand_non_finite = (
        getattr(cand_rep, "non_finite_value_count", 0) > 0
        or any("non_finite" in w.lower() or "non-finite" in w.lower() for w in cand_rep.warnings)
    )
    cand_incomplete = (
        cand_rep.undecoded_message_count > 0
        or cand_rep.corrupt_line_count > 0
        or cand_non_finite
        or any("truncated" in w.lower() for w in cand_rep.warnings)
    )
    has_coverage_loss = bool(diff.coverage_lost_axioms or fork_coverage_lost)
    g3_extra = ""
    if has_coverage_loss:
        lost_all = diff.coverage_lost_axioms + [x for x in fork_coverage_lost if x not in diff.coverage_lost_axioms]
        g3_extra += f", coverage_lost={', '.join(lost_all)}"
    if cand_incomplete:
        nf_suffix = ",non_finite=true" if cand_non_finite else ""
        g3_extra += (
            f", incomplete_decode=true(undecoded={cand_rep.undecoded_message_count},"
            f"corrupt={cand_rep.corrupt_line_count}{nf_suffix})"
        )

    base_silent = detect_silent_failures(
        baseline_bytes,
        base_rep,
        policy,
        allow_non_kinematic_topics=allow_non_kinematic_topics,
    )
    cand_silent = detect_silent_failures(
        candidate_bytes,
        cand_rep,
        policy,
        allow_non_kinematic_topics=allow_non_kinematic_topics,
    )
    _sev_rank = {"LOW": 1, "MEDIUM": 2, "HIGH": 3}
    base_silent_counts = {f.code: f.count for f in base_silent}
    base_silent_details = {f.code: f.detail for f in base_silent}
    base_silent_sevs = {f.code: _sev_rank.get(f.severity, 0) for f in base_silent}
    new_silent = [
        f.code
        for f in cand_silent
        if f.count > base_silent_counts.get(f.code, 0)
        or _sev_rank.get(f.severity, 0) > base_silent_sevs.get(f.code, 0)
        or (
            f.code in ("FROZEN_ACTUATOR_OR_SENSOR", "DOWNSTREAM_CLAMP_MASKING", "PHYSICALLY_INVALID_SIM_STATE")
            and f.detail != base_silent_details.get(f.code, "")
        )
    ]

    onnx_flagged = bool(onnx_drift and onnx_drift.drift_flagged)
    g1_triggered = (base_rep.report_sha256 != cand_rep.report_sha256) or bool(
        onnx_drift and onnx_drift.baseline_sha256 != onnx_drift.candidate_sha256
    )
    g2_triggered = (
        (not foreseen_in_risk_assessment)
        or ke_delta_pct > 10.0
        or clearance_delta < -0.10
        or bool(diff.regressed_axioms)
        or collision_delta > 0
        or has_coverage_loss
        or cand_incomplete
        or onnx_flagged
    )
    g3_triggered = (
        collision_delta > 0
        or bool(diff.regressed_axioms)
        or bool(new_cf_failures)
        or bool(new_silent)
        or has_coverage_loss
        or cand_incomplete
        or onnx_ext_missing
        or bool(onnx_drift and (onnx_drift.io_signature_changed or onnx_drift.candidate_nan_inf_weights > 0))
    )
    g4_triggered = bool(self_evolving_ml)

    legal_gates = [
        LegalGateStatus(
            code="G1_DIGITAL_INTERVENTION",
            clause="EU 2023/1230 Art. 3(16) (chapeau)",
            name="Digital / OTA Telemetry Change Detected",
            triggered=g1_triggered,
            detail=(
                "Candidate rollout/checkpoint hash diverges from released baseline."
                if g1_triggered
                else "Candidate matches baseline cryptographic signature."
            ),
        ),
        LegalGateStatus(
            code="G2_FORESEEN_ENVELOPE_EXCEEDED",
            clause="EU 2023/1230 Art. 3(16) (chapeau) · ANSI/A3 R15.08-3 MoC",
            name="Operating Envelope Beyond Original Risk Assessment",
            triggered=g2_triggered,
            detail=(
                f"Kinetic energy Δ {'+' if ke_delta_pct >= 0 else ''}{_fmt_fixed(ke_delta_pct, 1)}% "
                f"(mass {_fmt_fixed(base_mass, 1)}->{_fmt_fixed(cand_mass, 1)} kg), "
                f"clearance Δ {'+' if clearance_delta >= 0 else ''}{_fmt_fixed(clearance_delta, 2)} m, "
                f"ISO/TS 15066 §5.5.4.2.3 SSM={_fmt_fixed(bio['ssm_min_separation_m'], 2)} m "
                f"(Fmax proxy={_fmt_fixed(bio['transient_contact_force_n'], 1)} N), foreseen={str(foreseen_in_risk_assessment).lower()}"
                + (f", onnx_drift={str(onnx_flagged).lower()}." if onnx_drift else ".")
            ),
        ),
        LegalGateStatus(
            code="G3_NEW_HAZARD_OR_RISK_INCREASE",
            clause="EU 2023/1230 Art. 3(16)(a)/(b) · ISO/IEC TS 22440",
            name="New Hazard or Increased Risk Exposure",
            triggered=g3_triggered,
            detail=(
                f"P02 sample Δ {'+' if collision_delta >= 0 else ''}{collision_delta}, regressed={', '.join(diff.regressed_axioms) or 'none'}, "
                f"new counterfactual={', '.join(new_cf_failures) or 'none'}, silent={', '.join(new_silent) or 'none'}{g3_extra}."
            ),
        ),
        LegalGateStatus(
            code="G4_ANNEX_I_SELF_EVOLVING_ML",
            clause="EU 2023/1230 Annex I Part A (5)/(6)",
            name="Self-Evolving ML Safety Component Check",
            triggered=g4_triggered,
            detail=(
                "Third-party Notified Body assessment mandatory under Annex I Part A (5)/(6) for self-evolving ML safety logic."
                if g4_triggered
                else "Static deterministic weights claimed (human safety sign-off still required for legal conformity)."
            ),
        ),
    ]

    ce_trigger = g4_triggered or cand_incomplete or onnx_ext_missing or (
        g3_triggered
        and (
            collision_delta > 0
            or bool(diff.regressed_axioms)
            or ke_delta_pct > 15.0
            or clearance_delta <= -0.15
            or bool(onnx_drift and (onnx_drift.io_signature_changed or onnx_drift.candidate_nan_inf_weights > 0))
        )
    )
    moc_review = (not ce_trigger) and (
        g2_triggered or bool(new_cf_failures) or bool(new_silent) or has_coverage_loss or onnx_flagged
    )

    if ce_trigger:
        verdict = "SUBSTANTIAL_MODIFICATION_CE_TRIGGER"
        exit_code = 2
    elif moc_review:
        verdict = "MOC_REVIEW_REQUIRED_R1508"
        exit_code = 1
    else:
        verdict = "NON_SUBSTANTIAL_WITHIN_ENVELOPE"
        exit_code = 0

    retention_years = 10  # EU 2023/1230 Art. 10(3) mandatory 10-year technical file retention
    canonical_payload = build_canonical_mod_gate_payload(
        schema_id="worldflux.substantial_modification.v1",
        disclaimer=DEFAULT_DISCLAIMER,
        verdict=verdict,
        exit_code=exit_code,
        retention_years=retention_years,
        policy_name=policy.name,
        robot_mass_kg=base_mass,
        candidate_mass_kg=cand_mass,
        self_evolving_ml=self_evolving_ml,
        foreseen_in_risk_assessment=foreseen_in_risk_assessment,
        baseline_name=baseline_name,
        candidate_name=candidate_name,
        baseline_sha256=base_rep.report_sha256,
        candidate_sha256=cand_rep.report_sha256,
        baseline_ke_j=base_ke,
        candidate_ke_j=cand_ke,
        clearance_delta_m=clearance_delta,
        speed_delta_mps=speed_delta,
        kinetic_energy_delta_pct=ke_delta_pct,
        collision_delta=collision_delta,
        iso15066_ssm_m=float(bio["ssm_min_separation_m"]),
        iso15066_transient_force_n=float(bio["transient_contact_force_n"]),
        fixed_axioms=diff.fixed_axioms,
        regressed_axioms=diff.regressed_axioms,
        new_counterfactual_failures=new_cf_failures,
        new_silent_failures=new_silent,
        baseline_silent_failures=base_silent,
        candidate_silent_failures=cand_silent,
        legal_gates=legal_gates,
        onnx_drift=onnx_drift,
    )
    evidence_sha256 = compute_canonical_mod_gate_sha256(canonical_payload)

    return SubstantialModReport(
        schema_id="worldflux.substantial_modification.v1",
        verdict=verdict,
        exit_code=exit_code,
        retention_years=retention_years,
        policy_name=policy.name,
        robot_mass_kg=base_mass,
        candidate_mass_kg=cand_mass,
        self_evolving_ml=self_evolving_ml,
        foreseen_in_risk_assessment=foreseen_in_risk_assessment,
        baseline_name=baseline_name,
        candidate_name=candidate_name,
        baseline_sha256=base_rep.report_sha256,
        candidate_sha256=cand_rep.report_sha256,
        clearance_delta_m=clearance_delta,
        speed_delta_mps=speed_delta,
        baseline_ke_j=base_ke,
        candidate_ke_j=cand_ke,
        kinetic_energy_delta_pct=ke_delta_pct,
        collision_delta=collision_delta,
        fixed_axioms=diff.fixed_axioms,
        regressed_axioms=diff.regressed_axioms,
        new_counterfactual_failures=new_cf_failures,
        baseline_silent_failures=base_silent,
        candidate_silent_failures=cand_silent,
        new_silent_failures=new_silent,
        legal_gates=legal_gates,
        evidence_sha256=evidence_sha256,
        onnx_drift=onnx_drift,
        iso15066_ssm_m=bio["ssm_min_separation_m"],
        iso15066_transient_force_n=bio["transient_contact_force_n"],
        disclaimer=DEFAULT_DISCLAIMER,
    )


def render_mod_gate_text(report: SubstantialModReport) -> str:
    lines = [
        f"WorldFlux Substantial Modification Screening Gate | Verdict: {report.verdict} (exit {report.exit_code})",
        f"Disclaimer       : {report.disclaimer}",
        "Regulation Scope : EU 2023/1230 Art. 3(16) + Annex I Part A (5)/(6) | ANSI/A3 R15.08-3 MoC | ISO/TS 15066",
        f"Baseline         : {report.baseline_name} (SHA {report.baseline_sha256[:16]})",
        f"Candidate        : {report.candidate_name} (SHA {report.candidate_sha256[:16]})",
        f"Physical Deltas  : Clearance {report.clearance_delta_m:+.2f} m | Speed {report.speed_delta_mps:+.2f} m/s | "
        f"KE {report.kinetic_energy_delta_pct:+.1f}% ({report.baseline_ke_j:.1f}J -> {report.candidate_ke_j:.1f}J) | "
        f"ISO15066 SSM {report.iso15066_ssm_m:.2f} m / Fmax {report.iso15066_transient_force_n:.1f} N | "
        f"P02 samples {report.collision_delta:+d}",
        f"Counterfactual   : {len(report.new_counterfactual_failures)} new failure(s) "
        f"({', '.join(report.new_counterfactual_failures) or 'none'})",
        f"Silent Failures  : {len(report.new_silent_failures)} new mode(s) "
        f"({', '.join(report.new_silent_failures) or 'none'}) | {len(report.candidate_silent_failures)} total candidate mode(s)",
    ]
    if report.onnx_drift is not None:
        lines.append(f"ONNX Drift       : flagged={report.onnx_drift.drift_flagged} | {report.onnx_drift.detail}")
    lines.append("Legal Gate Matrix:")
    for g in report.legal_gates:
        flag = "TRIGGERED" if g.triggered else "CLEAR"
        lines.append(f"  - [{flag}] {g.code} ({g.clause}): {g.detail}")
    lines.append(f"10-Yr Retention  : {report.retention_years} years (Art. 10(3)) | Digest SHA-256: {report.evidence_sha256}")
    return "\n".join(lines)


def render_mod_gate_markdown(report: SubstantialModReport) -> str:
    cand_mass = report.candidate_mass_kg if report.candidate_mass_kg is not None else report.robot_mass_kg
    lines = [
        "## EU 2023/1230 Art. 3(16) & ANSI/A3 R15.08-3 Substantial Modification Screening Gate",
        "",
        f"> **Disclaimer:** {report.disclaimer}",
        "",
        f"**Verdict:** `{report.verdict}` (exit `{report.exit_code}`) · **Policy:** `{_md_cell(report.policy_name)}` · **Retention:** `{report.retention_years} years` (EU 2023/1230 Art. 10(3))",
        "",
        "| Metric | Value |",
        "| :--- | :--- |",
        f"| Baseline -> Candidate | `{_md_cell(report.baseline_name)}` -> `{_md_cell(report.candidate_name)}` |",
        f"| Min Pedestrian Clearance Δ | `{report.clearance_delta_m:+.2f} m` |",
        f"| Kinetic Energy Δ (`{report.robot_mass_kg:.0f}->{cand_mass:.0f} kg`) | `{report.kinetic_energy_delta_pct:+.1f}%` (`{report.baseline_ke_j:.1f} J` -> `{report.candidate_ke_j:.1f} J`) |",
        f"| ISO/TS 15066 §5.5.4.2.3 SSM / Annex A Fmax Proxy | `{report.iso15066_ssm_m:.2f} m` / `{report.iso15066_transient_force_n:.1f} N` |",
        f"| P02 sample Δ | `{report.collision_delta:+d}` |",
        f"| Regressed P01-P12 Gates | `{', '.join(report.regressed_axioms) or 'none'}` |",
        f"| New Counterfactual Failures | `{', '.join(report.new_counterfactual_failures) or 'none'}` |",
        f"| New Silent-Failure Modes | `{', '.join(report.new_silent_failures) or 'none'}` (`{len(report.candidate_silent_failures)}` total candidate) |",
    ]
    if report.onnx_drift is not None:
        lines.append(f"| ONNX Checkpoint Drift | `flagged={report.onnx_drift.drift_flagged}` · {report.onnx_drift.detail} |")
    lines.extend(["", "| Legal Gate | Clause | State | Detail |", "| :--- | :--- | :--- | :--- |"])
    for g in report.legal_gates:
        lines.append(
            f"| `{g.code}` | {g.clause} | `{'TRIGGERED' if g.triggered else 'CLEAR'}` | {g.detail} |"
        )
    lines.extend(
        [
            "",
            f"- **10-Year Technical File Integrity Digest (SHA-256):** `{report.evidence_sha256}`",
            "",
        ]
    )
    return "\n".join(lines)


def render_mod_gate_html(report: SubstantialModReport) -> str:
    """Render standalone print/PDF-ready EU 2023/1230 Technical File Screening Dossier."""
    badge_bg = (
        "#14532d" if report.exit_code == 0 else ("#991b1b" if report.exit_code == 2 else "#9a3412")
    )
    cand_mass = report.candidate_mass_kg if report.candidate_mass_kg is not None else report.robot_mass_kg
    gate_rows = "\n".join(
        f"<tr><td><code>{html.escape(g.code)}</code></td><td>{html.escape(g.clause)}</td>"
        f"<td class=\"{'fail' if g.triggered else 'pass'}\">{'TRIGGERED' if g.triggered else 'CLEAR'}</td>"
        f"<td>{html.escape(g.detail)}</td></tr>"
        for g in report.legal_gates
    )
    silent_rows = (
        "\n".join(
            f"<tr><td><code>{html.escape(f.code)}</code></td><td>{html.escape(f.severity)}</td>"
            f"<td>{f.count}</td><td>{html.escape(f.detail)}</td></tr>"
            for f in report.candidate_silent_failures
        )
        or '<tr><td colspan="4">0 non-collision silent anomalies detected in candidate telemetry.</td></tr>'
    )
    onnx_block = ""
    if report.onnx_drift is not None:
        od = report.onnx_drift
        onnx_block = (
            "<h2>ONNX Checkpoint Architecture &amp; Weight Drift</h2>"
            "<table><thead><tr><th>Metric</th><th>Value</th></tr></thead><tbody>"
            f"<tr><td>Model Files</td><td><code>{html.escape(od.baseline_file)}</code> &rarr; <code>{html.escape(od.candidate_file)}</code></td></tr>"
            f"<tr><td>Parameters Δ</td><td>{od.baseline_params:,} &rarr; {od.candidate_params:,} ({od.parameter_delta_pct:+.2f}%)</td></tr>"
            f"<tr><td>Weights Hash Modified / NaN-Inf</td><td>{od.weights_modified} / {od.candidate_nan_inf_weights}</td></tr>"
            f"<tr><td>I/O Signature Changed</td><td>{od.io_signature_changed} (opset changed: {od.opset_changed})</td></tr>"
            f"<tr><td>Drift Verdict</td><td>{'FLAGGED' if od.drift_flagged else 'WITHIN TOLERANCE'}</td></tr>"
            "</tbody></table>"
        )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>EU 2023/1230 Screening Dossier — {html.escape(report.candidate_name)}</title>
<style>
  :root {{ --dark: #0a0a0c; --paper: #f2f2ef; --card: #fafaf7; --ink: #161719; --muted: #4c4e52; --rule: #d5d5cf; }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: system-ui, -apple-system, Segoe UI, sans-serif; background: var(--paper); color: var(--ink); line-height: 1.5; }}
  .hero {{ background: var(--dark); color: #f2f2ef; padding: 34px 28px 26px; }}
  .wrap {{ max-width: 1020px; margin: 0 auto; }}
  .eyebrow {{ font-family: ui-monospace, monospace; font-size: 11.5px; letter-spacing: .08em; color: #b5b8bf; text-transform: uppercase; }}
  h1 {{ margin: 8px 0 10px; font-size: 26px; font-weight: 600; }}
  h2 {{ margin: 26px 0 10px; font-size: 16px; text-transform: uppercase; letter-spacing: .05em; font-family: ui-monospace, monospace; }}
  .badge {{ display: inline-block; padding: 4px 12px; border-radius: 999px; background: {badge_bg}; color: #fff; font-family: ui-monospace, monospace; font-size: 12px; }}
  .meta {{ margin-top: 10px; font-family: ui-monospace, monospace; font-size: 12px; color: #c7c9cf; word-break: break-all; }}
  .disclaimer {{ margin: 16px 0; padding: 12px 16px; background: #fff7ed; border: 1px solid #fdba74; font-size: 13px; color: #7c2d12; }}
  .main {{ padding: 24px 28px 40px; }}
  table {{ width: 100%; border-collapse: collapse; background: var(--card); border: 1px solid var(--rule); margin-bottom: 14px; }}
  th, td {{ padding: 10px 12px; border-bottom: 1px solid var(--rule); text-align: left; font-size: 13px; vertical-align: top; }}
  th {{ font-family: ui-monospace, monospace; font-size: 11px; text-transform: uppercase; color: var(--muted); background: #efefea; }}
  code {{ font-family: ui-monospace, monospace; font-size: 12px; }}
  .pass {{ color: #14532d; font-family: ui-monospace, monospace; font-weight: 700; }}
  .fail {{ color: #991b1b; font-family: ui-monospace, monospace; font-weight: 700; }}
  .signoff {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; margin-top: 14px; }}
  .sign-box {{ background: var(--card); border: 1px solid var(--rule); padding: 14px; font-size: 12px; }}
  @media print {{ body {{ background: #fff; }} .hero {{ -webkit-print-color-adjust: exact; print-color-adjust: exact; }} }}
</style>
</head>
<body>
  <header class="hero"><div class="wrap">
    <div class="eyebrow">REGULATION (EU) 2023/1230 ART. 3(16) + ANNEX I PART A (5)/(6) · ANSI/A3 R15.08-3 · ISO/TS 15066 · 0 BYTES UPLOADED</div>
    <h1>Technical File Modification Screening Dossier <span class="badge">{html.escape(report.verdict)} (exit {report.exit_code})</span></h1>
    <div class="meta">Baseline: {html.escape(report.baseline_name)} ({html.escape(report.baseline_sha256[:16])}) &rarr; Candidate: {html.escape(report.candidate_name)} ({html.escape(report.candidate_sha256[:16])}) · Policy: {html.escape(report.policy_name)} · Mass: {report.robot_mass_kg:.1f} &rarr; {cand_mass:.1f} kg · Retention: {report.retention_years} years (Art. 10(3))</div>
  </div></header>
  <main class="main"><div class="wrap">
    <div class="disclaimer"><strong>Scope Notice:</strong> {html.escape(report.disclaimer)}</div>

    <h2>Physical Safety Envelope &amp; ISO/TS 15066 Biomechanics</h2>
    <table>
      <thead><tr><th>Metric</th><th>Baseline / Delta</th><th>Engineering &amp; Regulatory Note</th></tr></thead>
      <tbody>
        <tr><td>Minimum Pedestrian Clearance &Delta;</td><td><code>{report.clearance_delta_m:+.2f} m</code></td><td>ISO/TS 15066 &sect;5.5.4.2.3 SSM = <code>{report.iso15066_ssm_m:.2f} m</code>; Annex A Fmax proxy = <code>{report.iso15066_transient_force_n:.1f} N</code> (75 kg / 75 kN/m)</td></tr>
        <tr><td>Kinetic Energy &Delta; (<code>{report.robot_mass_kg:.1f} &rarr; {cand_mass:.1f} kg</code>)</td><td><code>{report.kinetic_energy_delta_pct:+.1f}%</code> (<code>{report.baseline_ke_j:.1f} J</code> &rarr; <code>{report.candidate_ke_j:.1f} J</code>)</td><td>Engineering pre-screening threshold (+10% review / +15% escalation)</td></tr>
        <tr><td>P02 sample &Delta;</td><td><code>{report.collision_delta:+d}</code></td><td>Contact flag or gap below 0.25 m (P02)</td></tr>
        <tr><td>Regressed P01–P12 Gates</td><td><code>{html.escape(', '.join(report.regressed_axioms) or 'none')}</code></td><td>Fixed gates: <code>{html.escape(', '.join(report.fixed_axioms) or 'none')}</code></td></tr>
        <tr><td>New Counterfactual Sensitivity Failures</td><td><code>{html.escape(', '.join(report.new_counterfactual_failures) or 'none')}</code></td><td>Evaluated across blind-corner, wet-floor, sun-glare, stale-lag</td></tr>
      </tbody>
    </table>

    <h2>Legal Modification Screening Gates (Art. 3(16) &amp; Annex I Part A)</h2>
    <table>
      <thead><tr><th>Gate</th><th>Clause</th><th>State</th><th>Evidence Detail</th></tr></thead>
      <tbody>{gate_rows}</tbody>
    </table>

    <h2>Candidate Silent-Failure Telemetry Scan</h2>
    <table>
      <thead><tr><th>Finding Code</th><th>Severity</th><th>Count</th><th>Detail</th></tr></thead>
      <tbody>{silent_rows}</tbody>
    </table>

    {onnx_block}

    <h2>ANSI/A3 R15.08-3 Management of Change Sign-Off &amp; 10-Year Integrity Digest</h2>
    <div class="meta" style="color:#161719; background:#e9e9e3; padding:12px 14px; border:1px solid var(--rule);">
      <strong>Integrity Digest SHA-256 (unsigned; {html.escape(report.schema_id)}):</strong> {html.escape(report.evidence_sha256)}
    </div>
    <div class="signoff">
      <div class="sign-box"><strong>Safety / Functional Safety Engineer</strong><br/><br/>Signature: ______________________<br/>Date (UTC): _____________________</div>
      <div class="sign-box"><strong>Autonomy / Controls Lead</strong><br/><br/>Signature: ______________________<br/>Date (UTC): _____________________</div>
      <div class="sign-box"><strong>Notified Body / R15.08-3 Site Reviewer</strong><br/><br/>Review Ref: _____________________<br/>Retention Until: +10 Years (Art. 10(3))</div>
    </div>
  </div></main>
</body>
</html>
"""


_SUMMARY = "01_EXECUTIVE_SUMMARY.md"
_AUDIT = "02_SAFETY_AUDIT_REPORT.html"
_DOSSIER = "03_EU_2023_1230_MOD_GATE_DOSSIER.html"
_GATE = "03_EU_2023_1230_MOD_GATE.json"
_FIXES = "04_HARD_NEGATIVES_FIXES.jsonl"
_MANIFEST = "05_DELIVERABLE_MANIFEST.json"


def _deliverable_files(has_baseline: bool) -> tuple[str, ...]:
    return (_SUMMARY, _AUDIT, _FIXES, _MANIFEST) + ((_DOSSIER, _GATE) if has_baseline else ())


def build_client_deliverable_bundle(
    *,
    candidate_bytes: bytes,
    candidate_name: str,
    company: str,
    out_dir: Path,
    policy: SafetyPolicy,
    policy_path: Path | None = None,
    baseline_bytes: bytes | None = None,
    baseline_name: str = "",
    robot_mass_kg: float = 85.0,
    candidate_mass_kg: float | None = None,
    self_evolving_ml: bool = False,
    unforeseen: bool = False,
    baseline_onnx_bytes: bytes | None = None,
    candidate_onnx_bytes: bytes | None = None,
    baseline_onnx_name: str = "",
    candidate_onnx_name: str = "",
    baseline_onnx_path: Path | None = None,
    candidate_onnx_path: Path | None = None,
    allow_non_kinematic_topics: bool = False,
) -> dict[str, Any]:
    """Generate an executive 48-hour client safety deliverable pack offline (0 bytes uploaded)."""
    target_dir = Path(out_dir)
    if target_dir.is_symlink():
        raise ValueError("Refusing a linked deliverable directory.")
    for name in _deliverable_files(baseline_bytes is not None):
        output = target_dir / name
        if output.is_symlink() or (output.exists() and not output.is_file()):
            raise ValueError("Expected regular deliverable destinations.")
    target_dir.mkdir(parents=True, exist_ok=True)

    nominal = audit_bytes(
        candidate_name,
        candidate_bytes,
        policy=policy,
        allow_non_kinematic_topics=allow_non_kinematic_topics,
    )
    silent_findings = detect_silent_failures(
        candidate_bytes,
        nominal,
        policy,
        allow_non_kinematic_topics=allow_non_kinematic_topics,
    )

    has_baseline = baseline_bytes is not None
    comparison_mode = "baseline_vs_candidate" if has_baseline else "nominal_single_rollout_no_baseline"
    mod_rep = (
        evaluate_substantial_modification(
            baseline_bytes=baseline_bytes,  # type: ignore[arg-type]
            candidate_bytes=candidate_bytes,
            baseline_name=baseline_name or "baseline",
            candidate_name=candidate_name,
            policy=policy,
            robot_mass_kg=robot_mass_kg,
            candidate_mass_kg=candidate_mass_kg,
            self_evolving_ml=self_evolving_ml,
            foreseen_in_risk_assessment=not unforeseen,
            baseline_onnx_bytes=baseline_onnx_bytes,
            candidate_onnx_bytes=candidate_onnx_bytes,
            baseline_onnx_name=baseline_onnx_name,
            candidate_onnx_name=candidate_onnx_name,
            baseline_onnx_path=baseline_onnx_path,
            candidate_onnx_path=candidate_onnx_path,
            allow_non_kinematic_topics=allow_non_kinematic_topics,
        )
        if has_baseline
        else None
    )

    cf_rows: list[str] = []
    hard_neg_lines: list[str] = [
        ln.strip() for ln in nominal.hard_negatives_jsonl.splitlines() if ln.strip()
    ]
    seen_hn = set(hard_neg_lines)
    for p in PERTURBATIONS:
        cf = audit_with_counterfactuals(
            candidate_name,
            candidate_bytes,
            [p],
            policy=policy,
            allow_non_kinematic_topics=allow_non_kinematic_topics,
        )
        pert = cf.perturbed
        cf_rows.append(
            f"| `{p}` | `{pert.passed_count}/{pert.evaluated_count}` | `{pert.min_clearance_m:.2f} m` | "
            f"`{pert.unsafe_collision_count}` | `{', '.join(cf.newly_failed_axioms) or 'none'}` |"
        )
        for ln in pert.hard_negatives_jsonl.splitlines():
            s = ln.strip()
            if s and s not in seen_hn:
                seen_hn.add(s)
                hard_neg_lines.append(s)

    silent_section = (
        "\n".join(f"- **[{f.severity}] `{f.code}`**: {f.detail}" for f in silent_findings)
        if silent_findings
        else "- Zero silent anomalies (`NaN/Inf`, timestamp stall, frozen actuator, or near-miss velocity spike) detected."
    )

    mod_verdict = mod_rep.verdict if mod_rep is not None else "NOT_EVALUATED_NO_BASELINE"
    mod_exit_code = mod_rep.exit_code if mod_rep is not None else 3
    mod_disclaimer = mod_rep.disclaimer if mod_rep is not None else DEFAULT_DISCLAIMER
    mod_sha = mod_rep.evidence_sha256 if mod_rep is not None else None
    mod_line = (
        f"- **EU 2023/1230 Art. 3(16) & ANSI/A3 R15.08-3 Screening Verdict ({comparison_mode})**: `{mod_verdict}` (`exit {mod_exit_code}`)"
        if mod_rep is not None
        else f"- **EU 2023/1230 Art. 3(16) & ANSI/A3 R15.08-3 Screening Verdict ({comparison_mode})**: `NOT_EVALUATED_NO_BASELINE` (supply `--baseline` to compare against prior release)"
    )

    integrity_lines = [
        f"- **Nominal Audit Digest (SHA-256)**: `{nominal.report_sha256}`",
    ]
    if mod_rep is not None:
        integrity_lines.append(f"- **10-Year EU 2023/1230 Screening Digest (SHA-256)**: `{mod_rep.evidence_sha256}`")
    policy_suffix = (
        f" --policy {_safe_sh_arg(policy_path.name)}"
        if policy_path is not None
        else (f" --profile {_safe_sh_arg(policy.name)}" if policy.name != "iso15066" else "")
    )
    nk_suffix = " --ignore-non-kinematic" if allow_non_kinematic_topics else ""
    integrity_lines.extend(
        [
            "- Verify offline anytime:",
            "  ```bash",
            f"  wflux verify {_safe_sh_arg(candidate_name)} --receipt {nominal.report_sha256}{policy_suffix}{nk_suffix}",
        ]
    )
    if mod_rep is not None:
        integrity_lines.append("  wflux verify-mod-gate ./03_EU_2023_1230_MOD_GATE.json")
    integrity_lines.extend(
        [
            "  ```",
            "- **Recommended Technical Next Step**: Review failing slices in `04_HARD_NEGATIVES_FIXES.jsonl` and re-verify candidate deltas with `wflux diff <baseline> <candidate>`.",
            "",
        ]
    )

    company_label = html.escape(_md_cell(company), quote=False).replace("[", "&#91;").replace("]", "&#93;")
    exec_summary = "\n".join(
        [
            f"# WorldFlux 48-Hour Safety Deliverable — {company_label}",
            "",
            f"> **Disclaimer:** {mod_disclaimer}",
            "",
            f"- **Input Artifact**: `{_md_cell(candidate_name)}` ({nominal.frame_count} frames, `{nominal.file_format}`)",
            "- **Network Egress**: `0 bytes uploaded` (100% deterministic offline execution)",
            f"- **Policy Profile**: `{_md_cell(policy.name)}` (min clearance `{policy.min_clearance_m:.2f} m`)",
            f"- **Biometrics / PII Auto-Stripped**: `{nominal.stripped_biometric_count}` field(s)",
            f"- **Nominal P01–P12 Score**: `{'PASS' if nominal.passed else 'FAIL'}` (`{nominal.passed_count}/{nominal.evaluated_count}`, min buffer `{nominal.min_clearance_m:.2f} m`, P02 samples `{nominal.unsafe_collision_count}`)",
            mod_line,
            "",
            "## Counterfactual Sensitivity Breakdown (P01–P12)",
            "| Scenario Injection | Pass Score | Min Clearance | P02 samples | Newly Failed Gates |",
            "| :--- | :--- | :--- | :--- | :--- |",
            *cf_rows,
            "",
            "## Silent-Failure Telemetry Scan (Non-Collision Anomalies)",
            silent_section,
            "",
            "## Integrity Verification & Technical Next Steps",
            *integrity_lines,
        ]
    )

    files_written: dict[str, str] = {
        _SUMMARY: exec_summary,
        _AUDIT: render_html_report(nominal),
        _FIXES: ("\n".join(hard_neg_lines) + "\n") if hard_neg_lines else "",
    }
    if mod_rep is not None:
        files_written[_DOSSIER] = render_mod_gate_html(mod_rep)
        files_written[_GATE] = json.dumps(mod_rep.to_dict(), indent=2) + "\n"

    artifacts: dict[str, dict[str, Any]] = {}
    for fname, content in sorted(files_written.items()):
        p = target_dir / fname
        encoded = content.encode("utf-8")
        _atomic_write_text(p, content, newline="\n")
        artifacts[fname] = {
            "bytes": len(encoded),
            "sha256": hashlib.sha256(encoded).hexdigest(),
        }

    manifest = {
        "schema_id": "worldflux.client_deliverable.v1",
        "company": company,
        "candidate_file": candidate_name,
        "comparison_mode": comparison_mode,
        "bytes_uploaded": 0,
        "policy_name": policy.name,
        "nominal_passed": nominal.passed,
        "nominal_passed_count": nominal.passed_count,
        "nominal_evaluated_count": nominal.evaluated_count,
        "silent_failure_count": len(silent_findings),
        "mod_gate_verdict": mod_verdict,
        "mod_gate_exit_code": mod_exit_code,
        "evidence_sha256": mod_sha,
        "disclaimer": mod_disclaimer,
        "out_dir_name": target_dir.name,
        "artifacts": artifacts,
    }
    manifest["bundle_sha256"] = hashlib.sha256(
        json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    _atomic_write_text(target_dir / _MANIFEST, json.dumps(manifest, indent=2) + "\n", newline="\n")
    return manifest
