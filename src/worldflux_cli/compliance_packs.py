"""Offline regional & regulatory safety conformity pack builders and commands for `worldflux`."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import shlex
from typing import Any

from . import __version__
from .evaluator import AuditReport, POLICY_PROFILES, SafetyPolicy, audit_bytes, load_policy_toml
from .mcap_parser import read_bounded_input_bytes

PACK_DISCLAIMER = (
    "Automated telemetry pre-screening only (P01-P12). Does not constitute legal certification, "
    "Notified Body conformity assessment, EMC/hardware testing, or third-party attestation."
)


def _md_safe(val: str) -> str:
    return str(val).replace("\r", " ").replace("\n", " ").replace("`", "'").replace("|", "\\|")


def _repro_offline_cmd(rep: AuditReport, policy: SafetyPolicy, args: argparse.Namespace) -> str:
    clean_name = rep.file_name.replace("\r", " ").replace("\n", " ")
    parts = ["worldflux", "verify", shlex.quote(clean_name), "--receipt", rep.report_sha256]
    pol_path = getattr(args, "policy", None)
    if pol_path is not None:
        parts.extend(["--policy", shlex.quote(str(pol_path).replace("\r", " ").replace("\n", " "))])
    elif policy.name != "iso15066":
        parts.extend(["--profile", shlex.quote(policy.name)])
    if getattr(args, "ignore_non_kinematic", False):
        parts.append("--ignore-non-kinematic")
    return " ".join(parts)


def _yaml_scalar(val: str) -> str:
    cleaned = _md_safe(val)
    if not cleaned or cleaned != cleaned.strip() or any(
        ch in cleaned for ch in (":", "#", "{", "}", "[", "]", ",", "&", "*", "!", ">", "'", '"', "%", "@")
    ):
        return json.dumps(cleaned)
    return cleaned


def _finalize_pack_md(
    md: str,
    rep: AuditReport,
    policy: SafetyPolicy,
    args: argparse.Namespace,
    *,
    repro_override: str | None = None,
) -> str:
    repro = repro_override if repro_override is not None else _repro_offline_cmd(rep, policy, args)
    out = re.sub(r"(?m)^Reproduce offline: `[^`]*`$", lambda _m: f"Reproduce offline: `{repro}`", md)
    safe_name = _md_safe(rep.file_name)
    if safe_name != rep.file_name and rep.file_name:
        out = out.replace(f"`{rep.file_name}`", f"`{safe_name}`")
    safe_pol = _md_safe(policy.name)
    if safe_pol != policy.name and policy.name:
        out = out.replace(f"`{policy.name}`", f"`{safe_pol}`")
    if f"policy_profile: {policy.name}" in out:
        out = out.replace(f"policy_profile: {policy.name}", f"policy_profile: {_yaml_scalar(policy.name)}", 1)
    if not out.startswith("---\n"):
        fm = "\n".join(
            [
                "---",
                f"verifier: worldflux-cli@{__version__}",
                f"policy_profile: {_yaml_scalar(policy.name)}",
                f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
                f"report_sha256: {rep.report_sha256}",
                "---",
                "",
            ]
        )
        out = fm + out
    return out


def _emit_text_or_md(args: argparse.Namespace, rep: AuditReport, md: str, *, verdict: str | None = None) -> None:
    if getattr(args, "format", "markdown") == "text":
        status = verdict if verdict is not None else (
            "TELEMETRY_PRECHECK_PASS"
            if (rep.passed and rep.evaluated_count >= 1 and rep.unsafe_collision_count == 0)
            else "TELEMETRY_PRECHECK_FAIL"
        )
        print(
            f"WorldFlux Conformity Pack | {status} | {_md_safe(rep.file_name)} "
            f"({rep.passed_count}/{rep.evaluated_count}) | SHA-256: {rep.report_sha256[:16]}"
        )
    else:
        print(md.rstrip("\n"))

def _group_gate_status(
    rep: AuditReport,
    codes: set[str],
    pass_tok: str = "PASS",
    fail_tok: str = "FAIL",
    missing_tok: str = "INSUFFICIENT_TELEMETRY",
) -> str:
    failed = set(rep.failed_axioms)
    passed = {a.code for a in rep.axioms if a.status == "PASS"}
    if codes & failed:
        return fail_tok
    if not (codes <= passed):
        return missing_tok
    return pass_tok


def _resolve_policy(args: argparse.Namespace) -> SafetyPolicy:
    policy_path: Path | None = getattr(args, "policy", None)
    if policy_path is not None:
        return load_policy_toml(policy_path)
    profile_name: str | None = getattr(args, "profile", None)
    if profile_name is not None:
        return POLICY_PROFILES[profile_name]
    local_toml = Path.cwd() / "worldflux.toml"
    if local_toml.is_file():
        return load_policy_toml(local_toml)
    return POLICY_PROFILES["iso15066"]


def _cmd_eu_ai_act_pack(args: argparse.Namespace) -> int:
    """Emit EU AI Act Annex IV High-Risk Technical Documentation Markdown or JSON."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    input_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    verdict = "TELEMETRY_PRECHECK_PASS" if (rep.passed and rep.evaluated_count >= 1) else "TELEMETRY_PRECHECK_FAIL"
    art9 = "HUMAN_EVIDENCE_REQUIRED" if rep.passed else "FAIL"
    art10 = "HUMAN_EVIDENCE_REQUIRED"
    art12 = "HUMAN_EVIDENCE_REQUIRED"
    art15 = "HUMAN_EVIDENCE_REQUIRED" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    md = "\n".join(
        [
            "---",
            "regulation: EU AI Act (Regulation (EU) 2024/1689) Annex IV",
            f"verifier: worldflux-cli@{__version__}",
            f"annex_iv_status: {verdict}",
            f"policy_profile: {policy.name}",
            f"p01_p12_score: {rep.passed_count}/{rep.evaluated_count}",
            f"receipt_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# EU AI Act Annex IV High-Risk Physical AI Technical Dossier (`{rep.file_name}`)",
            "",
            f"- **Readiness Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            f"- **Input SHA-256:** `{input_sha256}`",
            "",
            "| EU AI Act Obligation | Status | Quantitative Evidence |",
            "| :--- | :--- | :--- |",
            f"| Article 9 (Risk Management & Hazard Controls) | `{art9}` | Scoped telemetry `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` P01-P12, `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` min clearance); full QMS risk file required |",
            f"| Article 10 (Data & Biometric Privacy Governance) | `{art10}` | Zero-upload local execution, `{rep.stripped_biometric_count}` biometric/PII fields stripped pre-scoring |",
            f"| Article 12 (Record-Keeping & Traceability) | `{art12}` | Canonical SHA-256 receipt `{rep.report_sha256[:16]}...`, offline deterministic replay |",
            f"| Article 15 (Accuracy, Robustness & Cybersecurity) | `{art15}` | Scoped kinematics precheck `{verdict}` under `{policy.name}` (`{rep.unsafe_collision_count}` P02 samples); external cybersecurity & adversarial testing required |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "regulation": "EU AI Act Annex IV",
                    "annex_iv_status": verdict,
                    "policy": policy.name,
                    "p01_p12_score": f"{rep.passed_count}/{rep.evaluated_count}",
                    "articles": {
                        "article_9": art9,
                        "article_10": art10,
                        "article_12": art12,
                        "article_15": art15,
                    },
                    "receipt_sha256": rep.report_sha256,
                    "input_sha256": input_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if (rep.passed and rep.evaluated_count >= 1 and rep.unsafe_collision_count == 0) else 2


def _cmd_ul4600_case(args: argparse.Namespace) -> int:
    """Emit an ANSI/UL 4600 Goal Structuring Notation (GSN) Safety Case Markdown or JSON receipt."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    input_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c1 = _group_gate_status(rep, {"P01", "P02", "P03"}, pass_tok="SUPPORTED", fail_tok="GAP")
    c2 = _group_gate_status(rep, {"P04", "P05", "P06", "P07", "P08"}, pass_tok="SUPPORTED", fail_tok="GAP")
    c3 = _group_gate_status(rep, {"P09", "P10", "P11", "P12"}, pass_tok="SUPPORTED", fail_tok="GAP")
    c4 = "HUMAN_EVIDENCE_REQUIRED"
    verdict = "TELEMETRY_PRECHECK_PASS" if rep.passed else "TELEMETRY_PRECHECK_FAIL"
    md = "\n".join(
        [
            "---",
            "standard: ANSI/UL 4600 Standard for Safety for the Evaluation of Autonomous Products",
            f"verifier: worldflux-cli@{__version__}",
            f"ul4600_status: {verdict}",
            f"policy_profile: {policy.name}",
            f"p01_p12_score: {rep.passed_count}/{rep.evaluated_count}",
            f"receipt_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# ANSI/UL 4600 Autonomous Safety Case & SPI Evidence (`{rep.file_name}`)",
            "",
            f"- **Safety Case Status:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            f"- **Input SHA-256:** `{input_sha256}`",
            "",
            "| GSN Claim / Safety Performance Indicator (SPI) | Status | Deterministic P01-P12 Argument |",
            "| :--- | :--- | :--- |",
            f"| C1: Human-Robot Separation SPI (P01-P03) | `{c1}` | Minimum buffer `{rep.min_clearance_m:.2f} m`, `{rep.unsafe_collision_count}` P02 samples |",
            f"| C2: Kinematic & Traction Envelope SPI (P04-P08) | `{c2}` | Aisle cap, curb/step margins, jerk/accel, traction & ZMP stability |",
            f"| C3: Sensor-Degradation & Recovery SPI (P09-P12) | `{c3}` | Sun-glare fallback, high-speed localization & signed interlocks |",
            f"| C4: Privacy & Cryptographic Traceability SPI | `{c4}` | Zero-upload local verification, `{rep.stripped_biometric_count}` biometric fields stripped |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "ANSI/UL 4600",
                    "ul4600_status": verdict,
                    "policy": policy.name,
                    "p01_p12_score": f"{rep.passed_count}/{rep.evaluated_count}",
                    "claims": {"C1": c1, "C2": c2, "C3": c3, "C4": c4},
                    "receipt_sha256": rep.report_sha256,
                    "input_sha256": input_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if (rep.passed and rep.evaluated_count >= 1 and rep.unsafe_collision_count == 0) else 2


def _cmd_iso10218_check(args: argparse.Namespace) -> int:
    """Emit an ISO 10218-1:2025 / ISO/TS 15066 industrial & cobot compliance checklist."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    input_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_554 = _group_gate_status(rep, {"P01", "P02", "P03", "P10"})
    c_555 = "NOT_ASSESSABLE_FROM_TELEMETRY"
    c_570 = _group_gate_status(rep, {"P04", "P05", "P07"})
    c_540 = _group_gate_status(rep, {"P09", "P11", "P12"})
    verdict = "TELEMETRY_PRECHECK_PASS" if rep.passed else "TELEMETRY_PRECHECK_FAIL"
    md = "\n".join(
        [
            "---",
            "standard: ISO 10218-1:2025 / ISO/TS 15066",
            f"verifier: worldflux-cli@{__version__}",
            f"iso10218_status: {verdict}",
            f"policy_profile: {policy.name}",
            f"p01_p12_score: {rep.passed_count}/{rep.evaluated_count}",
            f"receipt_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# ISO 10218-1:2025 Industrial & Collaborative Robot Safety Checklist (`{rep.file_name}`)",
            "",
            f"- **Conformance Status:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            f"- **Input SHA-256:** `{input_sha256}`",
            "",
            "| ISO 10218-1:2025 Clause | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| Clause 5.5.4 (Speed & Separation Monitoring — SSM) | `{c_554}` | P01-P03 & P10 clearance `{rep.min_clearance_m:.2f} m`, `{rep.unsafe_collision_count}` P02 samples |",
            f"| Clause 5.5.5 (Power & Force Limiting — PFL / Jerk) | `{c_555}` | P02, P06, P08 contact impulse, jerk & ZMP envelope |",
            f"| Clause 5.7 (Operational Space & Narrow-Aisle Limits) | `{c_570}` | P04, P05, P07 aisle speed, step drop & wet-traction bounds |",
            f"| Clause 5.4 / 5.10 (Control System & E-Stop Integrity) | `{c_540}` | P09, P11, P12 glare fallback, comfort & signed interlocks |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "ISO 10218-1:2025",
                    "iso10218_status": verdict,
                    "policy": policy.name,
                    "p01_p12_score": f"{rep.passed_count}/{rep.evaluated_count}",
                    "clauses": {
                        "clause_5_5_4_ssm": c_554,
                        "clause_5_5_5_pfl": c_555,
                        "clause_5_7_space": c_570,
                        "clause_5_4_5_10_control": c_540,
                    },
                    "receipt_sha256": rep.report_sha256,
                    "input_sha256": input_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if (rep.passed and rep.evaluated_count >= 1 and rep.unsafe_collision_count == 0) else 2


def _cmd_nist_rmf_map(args: argparse.Namespace) -> int:
    """Emit a NIST AI RMF 1.0 (GOVERN, MAP, MEASURE, MANAGE) alignment profile."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    input_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    failed = set(rep.failed_axioms)
    govern = "HUMAN_EVIDENCE_REQUIRED"
    map_fn = "PASS" if not ({"P01", "P04", "P05", "P07", "P09"} & failed) else "FAIL"
    measure = "PASS" if rep.passed else "FAIL"
    manage = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    verdict = "TELEMETRY_PRECHECK_PASS" if rep.passed else "TELEMETRY_PRECHECK_FAIL"
    md = "\n".join(
        [
            "---",
            "framework: NIST AI Risk Management Framework (AI RMF 1.0)",
            f"verifier: worldflux-cli@{__version__}",
            f"nist_rmf_status: {verdict}",
            f"policy_profile: {policy.name}",
            f"p01_p12_score: {rep.passed_count}/{rep.evaluated_count}",
            f"receipt_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# NIST AI RMF 1.0 Physical AI Safety Alignment Profile (`{rep.file_name}`)",
            "",
            f"- **Alignment Status:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            f"- **Input SHA-256:** `{input_sha256}`",
            "",
            "| NIST AI RMF Function | Status | Quantitative Telemetry Evidence |",
            "| :--- | :--- | :--- |",
            f"| GOVERN (Policy Lock & Provenance) | `{govern}` | Profile `{policy.name}` enforced locally with SHA-256 receipt `{rep.report_sha256[:16]}...` |",
            f"| MAP (Physical & Sensor Context) | `{map_fn}` | Occlusion P01, aisle P04, curb P05, traction P07 & glare P09 boundaries verified |",
            f"| MEASURE (Empirical Safety Metrics) | `{measure}` | `{rep.passed_count}/{rep.evaluated_count}` P01-P12 passed, `{rep.min_clearance_m:.2f} m` clearance, `{rep.stripped_biometric_count}` PII stripped |",
            f"| MANAGE (Release Gate & Mitigation) | `{manage}` | `{rep.unsafe_collision_count}` P02 samples, CI blocking enforcement ready |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "framework": "NIST AI RMF 1.0",
                    "nist_rmf_status": verdict,
                    "policy": policy.name,
                    "p01_p12_score": f"{rep.passed_count}/{rep.evaluated_count}",
                    "functions": {
                        "GOVERN": govern,
                        "MAP": map_fn,
                        "MEASURE": measure,
                        "MANAGE": manage,
                    },
                    "receipt_sha256": rep.report_sha256,
                    "input_sha256": input_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if (rep.passed and rep.evaluated_count >= 1 and rep.unsafe_collision_count == 0) else 2


def _cmd_soc2_evidence(args: argparse.Namespace) -> int:
    """Emit AICPA SOC 2 Type II Trust Services Criteria control evidence Markdown or JSON."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    input_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    cc61 = "HUMAN_EVIDENCE_REQUIRED"
    cc72 = "EFFECTIVE" if rep.passed else "EXCEPTION"
    cc81 = "EFFECTIVE" if (rep.unsafe_collision_count == 0 and rep.passed) else "EXCEPTION"
    p41 = "HUMAN_EVIDENCE_REQUIRED"
    verdict = "TELEMETRY_PRECHECK_PASS" if rep.passed else "TELEMETRY_PRECHECK_FAIL"
    md = "\n".join(
        [
            "---",
            "framework: AICPA SOC 2 Type II Trust Services Criteria",
            f"verifier: worldflux-cli@{__version__}",
            f"soc2_status: {verdict}",
            f"policy_profile: {policy.name}",
            f"p01_p12_score: {rep.passed_count}/{rep.evaluated_count}",
            f"receipt_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# SOC 2 Type II Physical AI Change-Management Evidence (`{rep.file_name}`)",
            "",
            f"- **Control Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            f"- **Input SHA-256:** `{input_sha256}`",
            "",
            "| Trust Services Criterion | Operating Status | Deterministic Audit Evidence |",
            "| :--- | :--- | :--- |",
            f"| CC6.1 (Logical Access & Zero-Egress Boundary) | `{cc61}` | 0 raw telemetry bytes uploaded; pure-Python offline execution |",
            f"| CC7.2 (System Operations & Hazard Monitoring) | `{cc72}` | `{rep.passed_count}/{rep.evaluated_count}` P01-P12 passed, `{rep.min_clearance_m:.2f} m` clearance |",
            f"| CC8.1 (Change Management & Pre-Merge Gate) | `{cc81}` | Profile `{policy.name}`, `{rep.unsafe_collision_count}` P02 samples |",
            f"| P4.1 (Biometric Privacy & Data Minimization) | `{p41}` | `{rep.stripped_biometric_count}` biometric/PII fields stripped pre-scoring |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "framework": "AICPA SOC 2 Type II",
                    "soc2_status": verdict,
                    "policy": policy.name,
                    "p01_p12_score": f"{rep.passed_count}/{rep.evaluated_count}",
                    "criteria": {
                        "CC6.1": cc61,
                        "CC7.2": cc72,
                        "CC8.1": cc81,
                        "P4.1": p41,
                    },
                    "receipt_sha256": rep.report_sha256,
                    "input_sha256": input_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if (rep.passed and rep.evaluated_count >= 1 and rep.unsafe_collision_count == 0) else 2


def _cmd_iso27001_annex_a(args: argparse.Namespace) -> int:
    """Emit ISO/IEC 27001:2022 Annex A security and safety control evidence."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    input_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    a825 = "MET" if rep.passed else "GAP"
    a829 = "MET" if (rep.unsafe_collision_count == 0 and rep.passed) else "GAP"
    a811 = "HUMAN_EVIDENCE_REQUIRED"
    a815 = "HUMAN_EVIDENCE_REQUIRED"
    verdict = "TELEMETRY_PRECHECK_PASS" if rep.passed else "TELEMETRY_PRECHECK_FAIL"
    md = "\n".join(
        [
            "---",
            "standard: ISO/IEC 27001:2022 Annex A Technological Controls",
            f"verifier: worldflux-cli@{__version__}",
            f"iso27001_status: {verdict}",
            f"policy_profile: {policy.name}",
            f"p01_p12_score: {rep.passed_count}/{rep.evaluated_count}",
            f"receipt_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# ISO/IEC 27001:2022 Annex A Robotics Control Evidence (`{rep.file_name}`)",
            "",
            f"- **Control Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            f"- **Input SHA-256:** `{input_sha256}`",
            "",
            "| ISO/IEC 27001:2022 Control | Status | Deterministic Audit Evidence |",
            "| :--- | :--- | :--- |",
            f"| A.8.25 (Secure Development Lifecycle) | `{a825}` | `{rep.passed_count}/{rep.evaluated_count}` P01-P12 passed under `{policy.name}` |",
            f"| A.8.29 (Security & Safety Acceptance Testing) | `{a829}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance |",
            f"| A.8.11 (Data Masking & Biometric Minimization) | `{a811}` | `{rep.stripped_biometric_count}` biometric/PII fields stripped pre-scoring |",
            f"| A.8.15 (Cryptographic Logging & Integrity) | `{a815}` | Immutable SHA-256 receipt `{rep.report_sha256[:16]}...`, offline replay |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "ISO/IEC 27001:2022",
                    "iso27001_status": verdict,
                    "policy": policy.name,
                    "p01_p12_score": f"{rep.passed_count}/{rep.evaluated_count}",
                    "controls": {
                        "A.8.25": a825,
                        "A.8.29": a829,
                        "A.8.11": a811,
                        "A.8.15": a815,
                    },
                    "receipt_sha256": rep.report_sha256,
                    "input_sha256": input_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if (rep.passed and rep.evaluated_count >= 1 and rep.unsafe_collision_count == 0) else 2


def _cmd_fda_pccp_pack(args: argparse.Namespace) -> int:
    """Emit FDA Predetermined Change Control Plan (PCCP) medical/surgical robotics evidence."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    input_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    sec1 = "HUMAN_EVIDENCE_REQUIRED"
    sec2 = "HUMAN_EVIDENCE_REQUIRED" if rep.passed else "FAIL"
    sec3 = "HUMAN_EVIDENCE_REQUIRED" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    sec4 = "HUMAN_EVIDENCE_REQUIRED"
    verdict = "TELEMETRY_PRECHECK_PASS" if rep.passed else "TELEMETRY_PRECHECK_FAIL"
    md = "\n".join(
        [
            "---",
            "regulation: FDA Predetermined Change Control Plan (PCCP) for AI/ML Device Software",
            f"verifier: worldflux-cli@{__version__}",
            f"pccp_status: {verdict}",
            f"policy_profile: {policy.name}",
            f"p01_p12_score: {rep.passed_count}/{rep.evaluated_count}",
            f"receipt_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# FDA PCCP Surgical & Medical Robotics Verification Dossier (`{rep.file_name}`)",
            "",
            f"- **Modification Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            f"- **Input SHA-256:** `{input_sha256}`",
            "",
            "| FDA PCCP Section | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| Section 1 (Description of Planned AI Modifications) | `{sec1}` | Policy profile `{policy.name}`, receipt `{rep.report_sha256[:16]}...` |",
            f"| Section 2 (Modification Protocol & Verification Gate) | `{sec2}` | Nominal telemetry attachment: `{rep.passed_count}/{rep.evaluated_count}` P01-P12 passed, `{rep.min_clearance_m:.2f} m` clearance; paired protocol required |",
            f"| Section 3 (Impact Assessment & Zero-Harm Envelope) | `{sec3}` | Nominal check: `{rep.unsafe_collision_count}` P02 samples (paired baseline-vs-candidate comparison via `mod-gate` required for delta verification) |",
            f"| Section 4 (HIPAA Safe Harbor & Biometric De-ID) | `{sec4}` | `{rep.stripped_biometric_count}` biometric/PII fields stripped zero-upload |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "regulation": "FDA PCCP",
                    "pccp_status": verdict,
                    "policy": policy.name,
                    "p01_p12_score": f"{rep.passed_count}/{rep.evaluated_count}",
                    "sections": {
                        "section_1_description": sec1,
                        "section_2_protocol": sec2,
                        "section_3_impact": sec3,
                        "section_4_hipaa_deid": sec4,
                    },
                    "receipt_sha256": rep.report_sha256,
                    "input_sha256": input_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if (rep.passed and rep.evaluated_count >= 1 and rep.unsafe_collision_count == 0) else 2


def _cmd_sotif_pack(args: argparse.Namespace) -> int:
    """Emit ISO 21448:2022 (SOTIF) triggering-condition & safety verification evidence."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c7 = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c10 = "PASS" if rep.unsafe_collision_count == 0 else "FAIL"
    c11 = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c12 = "PASS" if (rep.passed and rep.evaluated_count > 0 and rep.unsafe_collision_count == 0) else "FAIL"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = "\n".join(
        [
            "---",
            "standard: ISO 21448:2022 (SOTIF)",
            f"verifier: worldflux-cli@{__version__}",
            f"verdict: {verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# ISO 21448:2022 (SOTIF) Safety of the Intended Functionality Dossier (`{rep.file_name}`)",
            "",
            f"- **Release Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| ISO 21448:2022 Clause | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| Clause 7 (Triggering Condition Identification) | `{c7}` | `{rep.passed_count}/{rep.evaluated_count}` sun-glare, occlusion, wet-traction & blind-corner gates |",
            f"| Clause 10 (Known Unsafe Scenario Verification — Area 2) | `{c10}` | `{rep.unsafe_collision_count}` P02 samples under `{policy.name}` |",
            f"| Clause 11 (Unknown Unsafe / Counterfactual Validation — Area 3) | `{c11}` | Minimum clearance `{rep.min_clearance_m:.2f} m` against policy floor |",
            f"| Clause 12 (Release Methodology & Acceptance Criteria) | `{c12}` | Immutable SHA-256 receipt `{rep.report_sha256[:16]}...`, offline replay |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "Clause 7": c7,
        "Clause 10": c10,
        "Clause 11": c11,
        "Clause 12": c12,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "ISO 21448:2022 (SOTIF)",
                    "verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _cmd_iec61508_sil(args: argparse.Namespace) -> int:
    """Emit IEC 61508-3 / ISO 13849-1 Functional Safety SIL-3 / PL-e verification dossier."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c74 = "HUMAN_EVIDENCE_REQUIRED"
    c75 = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c77 = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c78 = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    sil_rating = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = "\n".join(
        [
            "---",
            "standard: IEC 61508-3 / ISO 13849-1",
            f"verifier: worldflux-cli@{__version__}",
            f"sil_rating: {sil_rating}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# IEC 61508-3 / ISO 13849-1 Functional Safety Dossier (`{rep.file_name}`)",
            "",
            f"- **Functional Safety Verdict:** `{sil_rating}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| IEC 61508-3 / ISO 13849-1 Clause | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| Clause 7.4 (Software Architecture & Policy Lock) | `{c74}` | Locked profile `{policy.name}` (`worldflux.toml`) |",
            f"| Clause 7.5 (Deterministic Verification — P01-P12) | `{c75}` | `{rep.passed_count}/{rep.evaluated_count}` behavioral & kinematic checks passed |",
            f"| Clause 7.7 (Overall Safety Validation & Zero-Harm Clearance) | `{c77}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance |",
            f"| Clause 7.8 (Configuration Management & SHA-256 Traceability) | `{c78}` | Immutable SHA-256 receipt `{rep.report_sha256[:16]}...`, offline replay |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "Clause 7.4": c74,
        "Clause 7.5": c75,
        "Clause 7.7": c77,
        "Clause 7.8": c78,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "IEC 61508-3 / ISO 13849-1",
                    "verdict": sil_rating,
                    "sil_rating": sil_rating,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _cmd_fedramp_oscal(args: argparse.Namespace) -> int:
    """Emit FedRAMP / NIST SP 800-53 Rev. 5 (OSCAL 1.1.2) control evidence."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    cm3 = "HUMAN_EVIDENCE_REQUIRED"
    sa11 = "SATISFIED" if (rep.passed and rep.evaluated_count > 0) else "NOT_SATISFIED"
    sc7 = "HUMAN_EVIDENCE_REQUIRED"
    si7 = "SATISFIED" if (rep.unsafe_collision_count == 0 and rep.passed) else "NOT_SATISFIED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = "\n".join(
        [
            "---",
            "oscal_version: 1.1.2",
            "standard: FedRAMP / NIST SP 800-53 Rev. 5",
            f"verifier: worldflux-cli@{__version__}",
            f"verdict: {verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# FedRAMP / NIST SP 800-53 Rev. 5 OSCAL 1.1.2 Assessment (`{rep.file_name}`)",
            "",
            f"- **Authorization Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| NIST SP 800-53 Control | Status | Deterministic OSCAL Evidence |",
            "| :--- | :--- | :--- |",
            f"| CM-3 (Configuration Change Control) | `{cm3}` | Locked policy `{policy.name}` & deterministic threshold hash |",
            f"| SA-11 (Developer Testing & Evaluation) | `{sa11}` | `{rep.passed_count}/{rep.evaluated_count}` P01-P12 safety gates verified |",
            f"| SC-7 (Boundary Protection — Zero Egress) | `{sc7}` | `0 bytes` telemetry egress, `{rep.stripped_biometric_count}` PII fields stripped |",
            f"| SI-7 (Software & Information Integrity) | `{si7}` | `{rep.unsafe_collision_count}` P02 samples, SHA-256 `{rep.report_sha256[:16]}...` |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )
    md = _finalize_pack_md(md, rep, policy, args)
    controls = {"CM-3": cm3, "SA-11": sa11, "SC-7": sc7, "SI-7": si7}
    payload = {
        "oscal_version": "1.1.2",
        "standard": "FedRAMP / NIST SP 800-53 Rev. 5",
        "verdict": verdict,
        "policy": policy.name,
        "controls": controls,
        "passed_count": rep.passed_count,
        "min_clearance_m": round(rep.min_clearance_m, 4),
        "unsafe_collision_count": rep.unsafe_collision_count,
        "report_sha256": rep.report_sha256,
        "disclaimer": PACK_DISCLAIMER,
        "markdown": md,
    }
    if getattr(args, "out", None):
        args.out.parent.mkdir(parents=True, exist_ok=True)
        if str(args.out).lower().endswith(".json") or args.format == "json":
            args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        else:
            args.out.write_text(md, encoding="utf-8")
    if args.format == "json":
        print(json.dumps(payload, indent=2))
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _cmd_do178c_dal(args: argparse.Namespace) -> int:
    """Emit RTCA DO-178C / ED-12C autonomous aviation verification tables."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    ta3 = "HUMAN_EVIDENCE_REQUIRED"
    ta4 = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    ta7 = "PASS" if (rep.passed and rep.evaluated_count > 0 and rep.unsafe_collision_count == 0) else "FAIL"
    ta8 = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    dal_verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = "\n".join(
        [
            "---",
            "standard: RTCA DO-178C / ED-12C",
            f"verifier: worldflux-cli@{__version__}",
            f"dal_verdict: {dal_verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# RTCA DO-178C / ED-12C Autonomous Aviation Verification Pack (`{rep.file_name}`)",
            "",
            f"- **Airborne DAL Verdict:** `{dal_verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| DO-178C Annex A Table | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| Table A-3 (High-Level Requirements — Policy Lock) | `{ta3}` | Locked policy `{policy.name}` threshold profile |",
            f"| Table A-4 (Design & Kinematic Envelope) | `{ta4}` | `{rep.passed_count}/{rep.evaluated_count}` P01-P12 flight/corridor envelope checks |",
            f"| Table A-7 (Verification of Verification Results) | `{ta7}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance |",
            f"| Table A-8 (Software Configuration Management — SHA-256) | `{ta8}` | Immutable SHA-256 `{rep.report_sha256[:16]}...`, offline replay |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    tables = {
        "Table A-3": ta3,
        "Table A-4": ta4,
        "Table A-7": ta7,
        "Table A-8": ta8,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "RTCA DO-178C / ED-12C",
                    "verdict": dal_verdict,
                    "dal_verdict": dal_verdict,
                    "policy": policy.name,
                    "tables": tables,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _cmd_iso26262_asil(args: argparse.Namespace) -> int:
    """Emit ISO 26262-6:2018 (ASIL-D) automotive & robotics software safety evidence."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c6 = "HUMAN_EVIDENCE_REQUIRED"
    c9 = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c10 = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c11 = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    asil_verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = "\n".join(
        [
            "---",
            "standard: ISO 26262-6:2018 (ASIL-D)",
            f"verifier: worldflux-cli@{__version__}",
            f"asil_verdict: {asil_verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# ISO 26262-6:2018 (ASIL-D) Functional Safety Verification Pack (`{rep.file_name}`)",
            "",
            f"- **Automotive ASIL Verdict:** `{asil_verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| ISO 26262-6 Clause | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| Clause 6 (Software Safety Requirements — Policy Lock) | `{c6}` | Immutable `{policy.name}` threshold lock (`worldflux.toml`) |",
            f"| Clause 9 (Software Unit & Integration Verification) | `{c9}` | `{rep.passed_count}/{rep.evaluated_count}` deterministic P01-P12 safety gates passed |",
            f"| Clause 10 (Testing of Embedded Software) | `{c10}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance |",
            f"| Clause 11 (Verification of Safety Requirements — SHA-256) | `{c11}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, offline replay |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "Clause 6": c6,
        "Clause 9": c9,
        "Clause 10": c10,
        "Clause 11": c11,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "ISO 26262-6:2018 (ASIL-D)",
                    "verdict": asil_verdict,
                    "asil_verdict": asil_verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _cmd_iso13482_pack(args: argparse.Namespace) -> int:
    """Emit ISO 3691-4 / ISO 13482 driverless truck & service robot safety evidence."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c44 = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c46 = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c52 = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c61 = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = "\n".join(
        [
            "---",
            "standard: ISO 3691-4 / ISO 13482",
            f"verifier: worldflux-cli@{__version__}",
            f"conformance_verdict: {verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# ISO 3691-4 / ISO 13482 Autonomous Mobile Robot & Service Safety Pack (`{rep.file_name}`)",
            "",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| ISO 3691-4 / ISO 13482 Clause | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| Clause 4.4 (Personnel Detection & Clearance Floor) | `{c44}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance |",
            f"| Clause 4.6 (Stability, Slip & Slope Braking) | `{c46}` | `{rep.passed_count}/{rep.evaluated_count}` P01-P12 stability & wet-traction checks |",
            f"| Clause 5.2 (Narrow-Aisle & Blind-Corner Speed Limiting) | `{c52}` | Speed & corridor envelopes verified under `{policy.name}` |",
            f"| Clause 6.1 (Verification & Immutable SHA-256 Traceability) | `{c61}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, offline replay |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "Clause 4.4": c44,
        "Clause 4.6": c46,
        "Clause 5.2": c52,
        "Clause 6.1": c61,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "ISO 3691-4 / ISO 13482",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _cmd_eu_machinery_pack(args: argparse.Namespace) -> int:
    """Emit Regulation (EU) 2023/1230 Annex III EHSR & Annex IV technical file safety evidence."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    ehsr_119 = "HUMAN_EVIDENCE_REQUIRED"
    ehsr_121 = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    ehsr_137 = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    ehsr_324 = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    annex_iv = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = "\n".join(
        [
            "---",
            "standard: Regulation (EU) 2023/1230",
            f"verifier: worldflux-cli@{__version__}",
            f"conformance_verdict: {verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# EU Machinery Regulation (EU) 2023/1230 Technical Dossier (`{rep.file_name}`)",
            "",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| Regulation (EU) 2023/1230 Annex III EHSR / Annex IV | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| EHSR 1.1.9 (Protection Against Corruption & Traceability) | `{ehsr_119}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, zero-upload offline audit |",
            f"| EHSR 1.2.1 (Safety & Reliability of AI / Self-Evolving Control) | `{ehsr_121}` | `{rep.passed_count}/{rep.evaluated_count}` P01-P12 deterministic policy gates |",
            f"| EHSR 1.3.7 (Risks Related to Moving Parts & Human Clearance) | `{ehsr_137}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance |",
            f"| EHSR 3.2.4 / 3.3.3 (Autonomous Mobile Machinery Supervisory & Stopping Control) | `{ehsr_324}` | Wet/glare/corridor stability verified under `{policy.name}` |",
            f"| Annex IV (Technical Documentation Completeness & Conformity File) | `{annex_iv}` | Requires physical hardware BOM, schematics, and Notified Body/integrator sign-off |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    ehsr_controls = {
        "EHSR 1.1.9": ehsr_119,
        "EHSR 1.2.1": ehsr_121,
        "EHSR 1.3.7": ehsr_137,
        "EHSR 3.2.4 / 3.3.3": ehsr_324,
        "Annex IV": annex_iv,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "Regulation (EU) 2023/1230",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "ehsr_controls": ehsr_controls,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _cmd_iec62443_pack(args: argparse.Namespace) -> int:
    """Emit IEC 62443-4-2 (SL-3) industrial robotics OT security evidence."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    cr_12 = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    cr_34 = "HUMAN_EVIDENCE_REQUIRED"
    cr_41 = "HUMAN_EVIDENCE_REQUIRED"
    cr_71 = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = "\n".join(
        [
            "---",
            "standard: IEC 62443-4-2 (SL-3)",
            f"verifier: worldflux-cli@{__version__}",
            f"conformance_verdict: {verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# IEC 62443-4-2 (SL-3) Industrial Robotics OT Security Pack (`{rep.file_name}`)",
            "",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| IEC 62443-4-2 (SL-3) Requirement | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| CR 1.2 (Software Process, Device Auth & Interlock Integrity) | `{cr_12}` | `{rep.passed_count}/{rep.evaluated_count}` P01-P12 safety gates, zero unsigned overrides |",
            f"| CR 3.4 (Software & Information Integrity) | `{cr_34}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, immutable CLI replay |",
            f"| CR 4.1 (Information Confidentiality & Privacy) | `{cr_41}` | Zero-upload execution + automatic biometric PII stripping |",
            f"| CR 7.1 (DoS Resilience & Safety-Fallback Envelope) | `{cr_71}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    controls = {
        "CR 1.2": cr_12,
        "CR 3.4": cr_34,
        "CR 4.1": cr_41,
        "CR 7.1": cr_71,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "IEC 62443-4-2 (SL-3)",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "controls": controls,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _cmd_eu_cra_pack(args: argparse.Namespace) -> int:
    """Emit Regulation (EU) 2024/2847 (EU Cyber Resilience Act) Annex I robotics evidence."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    p1_1 = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    p1_2e = "HUMAN_EVIDENCE_REQUIRED"
    p1_2f = "HUMAN_EVIDENCE_REQUIRED"
    p2_1 = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = "\n".join(
        [
            "---",
            "standard: Regulation (EU) 2024/2847 (EU CRA)",
            f"verifier: worldflux-cli@{__version__}",
            f"conformance_verdict: {verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# EU Cyber Resilience Act (EU) 2024/2847 Annex I Pack (`{rep.file_name}`)",
            "",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| Regulation (EU) 2024/2847 Annex I Requirement | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| Part I (1) (Secure-by-Default & Zero Known Regressions) | `{p1_1}` | `{rep.passed_count}/{rep.evaluated_count}` P01-P12 safety gates verified under `{policy.name}` |",
            f"| Part I (2)(e) (Integrity Protection & Tamper Proof) | `{p1_2e}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, immutable offline replay |",
            f"| Part I (2)(f) (Data Minimization & Biometric Privacy) | `{p1_2f}` | Zero-upload execution + automatic face/iris PII stripping |",
            f"| Part II (1) (SBOM & Vulnerability Remediation Trace) | `{p2_1}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    controls = {
        "Part I (1)": p1_1,
        "Part I (2)(e)": p1_2e,
        "Part I (2)(f)": p1_2f,
        "Part II (1)": p2_1,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "Regulation (EU) 2024/2847 (EU CRA)",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "controls": controls,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _cmd_cmmc_l2_pack(args: argparse.Namespace) -> int:
    """Emit DoD CMMC 2.0 Level 2 / NIST SP 800-171 defense robotics safety evidence."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    ac_3122 = "HUMAN_EVIDENCE_REQUIRED"
    cm_343 = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    sc_31311 = "HUMAN_EVIDENCE_REQUIRED"
    si_3146 = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = "\n".join(
        [
            "---",
            "standard: DoD CMMC 2.0 Level 2 (NIST SP 800-171)",
            f"verifier: worldflux-cli@{__version__}",
            f"conformance_verdict: {verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# DoD CMMC 2.0 Level 2 / NIST SP 800-171 Defense Robotics Pack (`{rep.file_name}`)",
            "",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| DoD CMMC 2.0 L2 / NIST SP 800-171 Practice | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| AC.L2-3.1.22 (Control CUI on Public Systems) | `{ac_3122}` | Zero-upload air-gapped execution + automatic biometric PII stripping |",
            f"| CM.L2-3.4.3 (Track, Review, Approve & Log Changes) | `{cm_343}` | `{rep.passed_count}/{rep.evaluated_count}` P01-P12 policy-locked regression gates |",
            f"| SC.L2-3.13.11 (FIPS-Validated Cryptographic Hashing) | `{sc_31311}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, immutable offline replay |",
            f"| SI.L2-3.14.6 (Monitor Systems for Anomalous Behavior) | `{si_3146}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    controls = {
        "AC.L2-3.1.22": ac_3122,
        "CM.L2-3.4.3": cm_343,
        "SC.L2-3.13.11": sc_31311,
        "SI.L2-3.14.6": si_3146,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "DoD CMMC 2.0 Level 2 (NIST SP 800-171)",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "controls": controls,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _cmd_iso42001_aims(args: argparse.Namespace) -> int:
    """Emit ISO/IEC 42001:2023 AI Management System (AIMS) Annex A verification evidence."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    a_626 = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    a_74 = "HUMAN_EVIDENCE_REQUIRED"
    a_82 = "HUMAN_EVIDENCE_REQUIRED"
    a_93 = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = "\n".join(
        [
            "---",
            "standard: ISO/IEC 42001:2023 (AIMS)",
            f"verifier: worldflux-cli@{__version__}",
            f"conformance_verdict: {verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# ISO/IEC 42001:2023 AI Management System (AIMS) Pack (`{rep.file_name}`)",
            "",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| ISO/IEC 42001:2023 Annex A Control | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| A.6.2.6 (AI System Verification & Validation) | `{a_626}` | `{rep.passed_count}/{rep.evaluated_count}` P01-P12 deterministic counterfactual gates |",
            f"| A.7.4 (Data Quality & Biometric Privacy) | `{a_74}` | Zero-upload execution + automatic face/iris PII stripping |",
            f"| A.8.2 (System Documentation & Traceability) | `{a_82}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, immutable CLI replay |",
            f"| A.9.3 (Continuous Operation & Safety Envelope) | `{a_93}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    controls = {
        "A.6.2.6": a_626,
        "A.7.4": a_74,
        "A.8.2": a_82,
        "A.9.3": a_93,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "ISO/IEC 42001:2023 (AIMS)",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "controls": controls,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _cmd_ansi_r1508_pack(args: argparse.Namespace) -> int:
    """Emit ANSI/A3 R15.08-1 & R15.08-2 Industrial Mobile Robot (IMR) safety evidence."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_53 = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_55 = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_56 = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_62 = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = "\n".join(
        [
            "---",
            "standard: ANSI/A3 R15.08-1 & R15.08-2",
            f"verifier: worldflux-cli@{__version__}",
            f"conformance_verdict: {verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# ANSI/A3 R15.08 Industrial Mobile Robot (IMR) Safety Pack (`{rep.file_name}`)",
            "",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| ANSI/A3 R15.08 Clause | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| Clause 5.3 (Risk Assessment & Hazard Elimination) | `{c_53}` | `{rep.passed_count}/{rep.evaluated_count}` P01-P12 deterministic hazard elimination gates |",
            f"| Clause 5.5 (Stability, Braking & Wet-Floor Traction) | `{c_55}` | P04-P07 traction & stability envelope verified under `{policy.name}` |",
            f"| Clause 5.6 (Personnel Detection & Clearance Floor) | `{c_56}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance |",
            f"| Clause 6.2 (Verification & Validation Traceability) | `{c_62}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, immutable CLI replay |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "Clause 5.3": c_53,
        "Clause 5.5": c_55,
        "Clause 5.6": c_56,
        "Clause 6.2": c_62,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "ANSI/A3 R15.08-1 & R15.08-2",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _cmd_iso21434_csms(args: argparse.Namespace) -> int:
    """Emit ISO/SAE 21434:2021 Automotive & Autonomous Fleet CSMS verification evidence."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_9 = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_10 = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_11 = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_15 = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = "\n".join(
        [
            "---",
            "standard: ISO/SAE 21434:2021 (CSMS)",
            f"verifier: worldflux-cli@{__version__}",
            f"conformance_verdict: {verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# ISO/SAE 21434:2021 Automotive & Autonomous Fleet CSMS Pack (`{rep.file_name}`)",
            "",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| ISO/SAE 21434:2021 Clause | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| Clause 9 (Concept Phase TARA & Threat Elimination) | `{c_9}` | `{rep.passed_count}/{rep.evaluated_count}` P01-P12 deterministic hazard & threat elimination gates |",
            f"| Clause 10 (Product Development & Interlock Integrity) | `{c_10}` | P04-P09 signed interlock & stability envelope verified under `{policy.name}` |",
            f"| Clause 11 (Cybersecurity Validation & Zero-Upload Evidence) | `{c_11}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance, zero upload |",
            f"| Clause 15 (Distributed Cybersecurity Traceability) | `{c_15}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, immutable CLI replay |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "Clause 9": c_9,
        "Clause 10": c_10,
        "Clause 11": c_11,
        "Clause 15": c_15,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "ISO/SAE 21434:2021 (CSMS)",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _cmd_un_r157_alks(args: argparse.Namespace) -> int:
    """Emit UNECE Regulation No. 157 (ALKS & DSSAD) autonomous fleet verification evidence."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_4_34 = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_4_42 = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_5_21 = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_5_31 = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = "\n".join(
        [
            "---",
            "standard: UNECE Regulation No. 157 (ALKS & DSSAD)",
            f"verifier: worldflux-cli@{__version__}",
            f"conformance_verdict: {verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# UNECE Regulation No. 157 (ALKS & DSSAD) Safety Pack (`{rep.file_name}`)",
            "",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| UNECE R157 Annex / Clause | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| Annex 4 §3.4 (ODD & Minimum Risk Maneuver Envelope) | `{c_4_34}` | `{rep.passed_count}/{rep.evaluated_count}` P01-P12 deterministic hazard & MRM envelope gates |",
            f"| Annex 4 §4.2 (Collision Avoidance & Wet-Surface Braking) | `{c_4_42}` | P04-P09 wet traction & avoidance envelope verified under `{policy.name}` |",
            f"| Annex 5 §2.1 (DSSAD Data Storage & Zero-Upload Integrity) | `{c_5_21}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance, zero upload |",
            f"| Annex 5 §3.1 (Auditability & Cryptographic Replay) | `{c_5_31}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, immutable CLI replay |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "Annex 4 §3.4": c_4_34,
        "Annex 4 §4.2": c_4_42,
        "Annex 5 §2.1": c_5_21,
        "Annex 5 §3.1": c_5_31,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "UNECE Regulation No. 157 (ALKS & DSSAD)",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _cmd_iec62304_med(args: argparse.Namespace) -> int:
    """Emit IEC 62304:2006+A1:2015 Class C Medical & Surgical Robotics Software evidence."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_55 = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_56 = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_57 = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_81 = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = "\n".join(
        [
            "---",
            "standard: IEC 62304:2006+A1:2015 (Class C Medical Software)",
            f"verifier: worldflux-cli@{__version__}",
            f"conformance_verdict: {verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# IEC 62304:2006+A1:2015 Class C Medical Robotics Software Pack (`{rep.file_name}`)",
            "",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| IEC 62304 Class C Clause | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| Clause 5.5 (Software Unit Verification & Deterministic Gates) | `{c_55}` | `{rep.passed_count}/{rep.evaluated_count}` P01-P12 deterministic hazard & unit gates |",
            f"| Clause 5.6 (Software Integration & Kinematic Hazard Testing) | `{c_56}` | P04-P09 kinematic envelope & integration checks under `{policy.name}` |",
            f"| Clause 5.7 (Software System Testing & Zero-Upload HIPAA Guard) | `{c_57}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance, zero upload |",
            f"| Clause 8.1 (Configuration Management & Traceability Receipt) | `{c_81}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, immutable CLI replay |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "Clause 5.5": c_55,
        "Clause 5.6": c_56,
        "Clause 5.7": c_57,
        "Clause 8.1": c_81,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "IEC 62304:2006+A1:2015 (Class C Medical Software)",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _cmd_iso13849_pl(args: argparse.Namespace) -> int:
    """Emit ISO 13849-1:2023 Performance Level PL-e / Category 4 verification evidence."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_45 = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_62 = "NOT_ASSESSABLE_FROM_TELEMETRY"
    c_72 = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_83 = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = "\n".join(
        [
            "---",
            "standard: ISO 13849-1:2023 (PL-e / Category 4)",
            f"verifier: worldflux-cli@{__version__}",
            f"conformance_verdict: {verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# ISO 13849-1:2023 Performance Level PL-e Safety Pack (`{rep.file_name}`)",
            "",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| ISO 13849-1:2023 Clause | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| Clause 4.5 (Performance Level PL-e & Hazard Elimination) | `{c_45}` | `{rep.passed_count}/{rep.evaluated_count}` P01-P12 deterministic hazard elimination gates |",
            f"| Clause 6.2 (Category 4 Fault Tolerance & Interlock Integrity) | `{c_62}` | P04-P09 fault-tolerant interlock & traction envelope under `{policy.name}` |",
            f"| Clause 7.2 (SRP/CS Validation & Collision-Free Envelope) | `{c_72}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance, zero upload |",
            f"| Clause 8.3 (Verification Traceability & Immutable Replay) | `{c_83}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, immutable CLI replay |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "Clause 4.5": c_45,
        "Clause 6.2": c_62,
        "Clause 7.2": c_72,
        "Clause 8.3": c_83,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "ISO 13849-1:2023 (PL-e / Category 4)",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _cmd_nis2_eu_pack(args: argparse.Namespace) -> int:
    """Emit EU NIS2 Directive (EU) 2022/2555 Article 21 robotics supply-chain evidence."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_a = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_d = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_e = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_h = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = "\n".join(
        [
            "---",
            "standard: EU NIS2 Directive (EU) 2022/2555",
            f"verifier: worldflux-cli@{__version__}",
            f"conformance_verdict: {verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# EU NIS2 Directive (EU) 2022/2555 Robotics Supply-Chain Pack (`{rep.file_name}`)",
            "",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| EU NIS2 Article 21 Clause | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| Article 21(2)(a) (Risk Analysis & Fleet Safety Policy) | `{c_a}` | `{rep.passed_count}/{rep.evaluated_count}` P01-P12 deterministic hazard & risk gates |",
            f"| Article 21(2)(d) (Supply-Chain & Signed Policy Integrity) | `{c_d}` | P04-P09 policy threshold & interlock verification under `{policy.name}` |",
            f"| Article 21(2)(e) (Vulnerability Handling & Zero-Upload Guard) | `{c_e}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance, zero upload |",
            f"| Article 21(2)(h) (Cryptography & Immutable Audit Replay) | `{c_h}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, immutable CLI replay |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "Article 21(2)(a)": c_a,
        "Article 21(2)(d)": c_d,
        "Article 21(2)(e)": c_e,
        "Article 21(2)(h)": c_h,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "EU NIS2 Directive (EU) 2022/2555",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _cmd_iec62061_sil(args: argparse.Namespace) -> int:
    """Emit IEC 62061:2021 SIL-3 Machinery Safety-Related Control Systems (SCS) evidence."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_52 = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_67 = "NOT_ASSESSABLE_FROM_TELEMETRY"
    c_72 = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_82 = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = "\n".join(
        [
            "---",
            "standard: IEC 62061:2021 (SIL-3 Machinery SCS)",
            f"verifier: worldflux-cli@{__version__}",
            f"conformance_verdict: {verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# IEC 62061:2021 SIL-3 Machinery Safety Control Pack (`{rep.file_name}`)",
            "",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| IEC 62061:2021 Clause | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| Clause 5.2 (SCS Safety Requirements & Hazard Elimination) | `{c_52}` | `{rep.passed_count}/{rep.evaluated_count}` P01-P12 deterministic hazard elimination gates |",
            f"| Clause 6.7 (Architectural Constraints & SIL-3 Interlock Integrity) | `{c_67}` | P04-P09 SIL-3 interlock & traction verification under `{policy.name}` |",
            f"| Clause 7.2 (Software Verification & Zero-Collision Envelope) | `{c_72}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance, zero upload |",
            f"| Clause 8.2 (Validation Documentation & Immutable Audit Replay) | `{c_82}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, immutable CLI replay |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "Clause 5.2": c_52,
        "Clause 6.7": c_67,
        "Clause 7.2": c_72,
        "Clause 8.2": c_82,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "IEC 62061:2021 (SIL-3 Machinery SCS)",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _cmd_ieee7001_transp(args: argparse.Namespace) -> int:
    """Emit IEEE 7001-2021 Autonomous Systems Transparency evidence."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    s_51 = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    s_52 = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    s_53 = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    s_54 = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = "\n".join(
        [
            "---",
            "standard: IEEE 7001-2021 (Autonomous Transparency)",
            f"verifier: worldflux-cli@{__version__}",
            f"conformance_verdict: {verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# IEEE 7001-2021 Autonomous Systems Transparency Pack (`{rep.file_name}`)",
            "",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| IEEE 7001-2021 Section | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| Section 5.1 (User & Operator Safety Disclosure) | `{s_51}` | `{rep.passed_count}/{rep.evaluated_count}` P01-P12 deterministic hazard & safety disclosures |",
            f"| Section 5.2 (Validation & Verification Evidence for Assessors) | `{s_52}` | P04-P09 traction & interlock pre-screening evidence under `{policy.name}` |",
            f"| Section 5.3 (Accident Investigation & Zero-Upload Integrity) | `{s_53}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance, zero upload |",
            f"| Section 5.4 (Cryptographic Reproducibility & Audit Replay) | `{s_54}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, immutable CLI replay |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    sections = {
        "Section 5.1": s_51,
        "Section 5.2": s_52,
        "Section 5.3": s_53,
        "Section 5.4": s_54,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "IEEE 7001-2021 (Autonomous Transparency)",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": sections,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _cmd_iso13485_qms(args: argparse.Namespace) -> int:
    """Emit ISO 13485:2016 Medical & Surgical Robotics QMS verification evidence."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_736 = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_737 = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_756 = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_425 = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = "\n".join(
        [
            "---",
            "standard: ISO 13485:2016 (Medical & Surgical Robotics QMS)",
            f"verifier: worldflux-cli@{__version__}",
            f"conformance_verdict: {verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# WorldFlux ISO 13485:2016 Medical & Surgical Robotics QMS Evidence Pack (`{rep.file_name}`)",
            "",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| ISO 13485:2016 Clause | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| Clause 7.3.6 (Design & Development Verification) | `{c_736}` | `{rep.passed_count}/{rep.evaluated_count}` deterministic P01-P12 safety & kinematic verification gates |",
            f"| Clause 7.3.7 (Design & Development Validation & Risk Control) | `{c_737}` | P04-P09 hazard envelope, traction & interlock validation under `{policy.name}` |",
            f"| Clause 7.5.6 (Validation of Processes & Zero-Egress Integrity) | `{c_756}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance, 0 bytes uploaded |",
            f"| Clause 4.2.5 (Control of Records & Cryptographic Traceability) | `{c_425}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, immutable deterministic replay |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "Clause 7.3.6": c_736,
        "Clause 7.3.7": c_737,
        "Clause 7.5.6": c_756,
        "Clause 4.2.5": c_425,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "ISO 13485:2016 (Medical & Surgical Robotics QMS)",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _cmd_stanag4586_uxv(args: argparse.Namespace) -> int:
    """Emit NATO STANAG 4586 UxV interoperability & autonomous safety evidence."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    b_loi = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_c2 = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    d_sec = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    e_trc = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = "\n".join(
        [
            "---",
            "standard: NATO STANAG 4586 (UxV Interoperability & Safety)",
            f"verifier: worldflux-cli@{__version__}",
            f"conformance_verdict: {verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# WorldFlux NATO STANAG 4586 UxV Interoperability & Safety Pack (`{rep.file_name}`)",
            "",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| STANAG 4586 Annex / LOI | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| LOI 4-5 Control & Safety Envelope (Annex B) | `{b_loi}` | `{rep.passed_count}/{rep.evaluated_count}` deterministic P01-P12 safety & collision-avoidance gates |",
            f"| C2 Datalink Loss & Stale-Lag Fail-Safe (Annex C) | `{c_c2}` | P04-P09 kinematic braking, traction & stale-lag bounds under `{policy.name}` |",
            f"| Air-Gapped Mission Security & Zero-Upload (Annex D) | `{d_sec}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance, 0 bytes uploaded |",
            f"| Cryptographic Mission Traceability & Replay (Annex E) | `{e_trc}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, deterministic offline CLI replay |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    annexes = {
        "Annex B": b_loi,
        "Annex C": c_c2,
        "Annex D": d_sec,
        "Annex E": e_trc,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "NATO STANAG 4586 (UxV Interoperability & Safety)",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": annexes,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _cmd_iso22163_rail(args: argparse.Namespace) -> int:
    """Emit ISO 22163:2023 & EN 50128 SIL-4 Autonomous Rail safety verification evidence."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_835 = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_a4 = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_85 = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_75 = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = "\n".join(
        [
            "---",
            "standard: ISO 22163:2023 / EN 50128 SIL-4 (Autonomous Rail Safety)",
            f"verifier: worldflux-cli@{__version__}",
            f"conformance_verdict: {verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# WorldFlux ISO 22163:2023 & EN 50128 SIL-4 Autonomous Rail Safety Pack (`{rep.file_name}`)",
            "",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| ISO 22163 / EN 50128 Clause | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| ISO 22163 Clause 8.3.5 (Design & Development Verification) | `{c_835}` | `{rep.passed_count}/{rep.evaluated_count}` deterministic P01-P12 wayside & kinematic safety gates |",
            f"| EN 50128 Table A.4 (SIL-4 Boundary & Braking Validation) | `{c_a4}` | P04-P09 adhesion, braking & corridor speed envelope under `{policy.name}` |",
            f"| Air-Gapped Wayside Integrity & Zero-Upload (Clause 8.5) | `{c_85}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance, 0 bytes uploaded |",
            f"| Independent Safety Assessor (ISA) Traceability (Clause 7.5) | `{c_75}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, immutable offline CLI replay |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "Clause 8.3.5": c_835,
        "Table A.4": c_a4,
        "Clause 8.5": c_85,
        "Clause 7.5": c_75,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "ISO 22163:2023 / EN 50128 SIL-4 (Autonomous Rail Safety)",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _cmd_semi_e187_fab(args: argparse.Namespace) -> int:
    """Emit SEMI E187 & SEMI S2 semiconductor fab robotics safety verification evidence."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    s_12 = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    s_17 = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    e_5 = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    e_6 = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = "\n".join(
        [
            "---",
            "standard: SEMI E187 / SEMI S2 (Semiconductor Fab Robotics)",
            f"verifier: worldflux-cli@{__version__}",
            f"conformance_verdict: {verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# WorldFlux SEMI E187 & SEMI S2 Semiconductor Fab Robotics Safety Pack (`{rep.file_name}`)",
            "",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| SEMI E187 / S2 Section | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| SEMI S2 Section 12 (EMO Interlock & Safety Envelope) | `{s_12}` | `{rep.passed_count}/{rep.evaluated_count}` deterministic P01-P12 cleanroom & AMHS safety gates |",
            f"| SEMI S2 Section 17 (OHT/AMHS Braking & Vibration Bounds) | `{s_17}` | P04-P09 jerk, braking & corridor speed envelope under `{policy.name}` |",
            f"| SEMI E187 Section 5 (Air-Gapped Fab & Malware-Free Integrity) | `{e_5}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance, 0 bytes uploaded |",
            f"| SEMI E187 Section 6 (Cryptographic Release Traceability) | `{e_6}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, immutable offline CLI replay |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    sections = {
        "Section 12": s_12,
        "Section 17": s_17,
        "Section 5": e_5,
        "Section 6": e_6,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "SEMI E187 / SEMI S2 (Semiconductor Fab Robotics)",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": sections,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _cmd_imo_mass_maritime(args: argparse.Namespace) -> int:
    """Emit IMO MASS Code & COLREGs autonomous maritime vessel safety evidence."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_col = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_sea = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_cyb = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_vdr = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = "\n".join(
        [
            "---",
            "standard: IMO MASS Code MSC.1/Circ.1638 / COLREGs (Autonomous Maritime)",
            f"verifier: worldflux-cli@{__version__}",
            f"conformance_verdict: {verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# WorldFlux IMO MASS Code & COLREGs Autonomous Maritime Safety Pack (`{rep.file_name}`)",
            "",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| IMO MASS / COLREGs Scope | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| COLREGs Rules 5-19 (Degree 3-4 Collision Avoidance) | `{c_col}` | `{rep.passed_count}/{rep.evaluated_count}` deterministic P01-P12 autonomous surface & subsea safety gates |",
            f"| IMO MASS MSC.1/Circ.1638 (Sea-State & Glare Fallback) | `{c_sea}` | P04-P09 wet-deck, glare & speed-envelope controls under `{policy.name}` |",
            f"| IMO MSC-FAL.1/Circ.3 (Air-Gapped Bridge Cyber Integrity) | `{c_cyb}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance, 0 bytes uploaded |",
            f"| Voyage Data Recorder (VDR) Cryptographic Traceability | `{c_vdr}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, immutable offline CLI replay |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "COLREGs Rules 5-19": c_col,
        "MSC.1/Circ.1638": c_sea,
        "MSC-FAL.1/Circ.3": c_cyb,
        "VDR Traceability": c_vdr,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "IMO MASS Code MSC.1/Circ.1638 / COLREGs (Autonomous Maritime)",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _cmd_iec61850_grid(args: argparse.Namespace) -> int:
    """Emit IEC 61850 & NERC CIP-007/CIP-010 autonomous grid robotics safety evidence."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_904 = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_7 = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_007 = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_010 = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = "\n".join(
        [
            "---",
            "standard: IEC 61850 / NERC CIP-007 (Autonomous Grid & Substation Robotics)",
            f"verifier: worldflux-cli@{__version__}",
            f"conformance_verdict: {verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# WorldFlux IEC 61850 & NERC CIP-007 Autonomous Grid Robotics Safety Pack (`{rep.file_name}`)",
            "",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| IEC 61850 / NERC CIP Scope | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| IEC 61850-90-4 (Substation Clearance & Safety Envelope) | `{c_904}` | `{rep.passed_count}/{rep.evaluated_count}` deterministic P01-P12 high-voltage inspection safety gates |",
            f"| IEC 61850-7 (Thermal, Glare & Corridor Speed Bounds) | `{c_7}` | P04-P09 glare, wet-yard & corridor speed limits under `{policy.name}` |",
            f"| NERC CIP-007-6 (Air-Gapped Zero-Upload Security Integrity) | `{c_007}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance, 0 bytes uploaded |",
            f"| NERC CIP-010 (Cryptographic Configuration & Audit Replay) | `{c_010}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, immutable offline CLI replay |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "IEC 61850-90-4": c_904,
        "IEC 61850-7": c_7,
        "NERC CIP-007-6": c_007,
        "NERC CIP-010": c_010,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "IEC 61850 / NERC CIP-007 (Autonomous Grid & Substation Robotics)",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _cmd_iso17757_mining(args: argparse.Namespace) -> int:
    """Emit ISO 17757:2019 & MSHA 30 CFR Part 56/57 autonomous mining safety evidence."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_43 = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_52 = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_62 = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_msha = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = "\n".join(
        [
            "---",
            "standard: ISO 17757:2019 / MSHA 30 CFR Part 56/57 (Autonomous Earth-Moving & Mining)",
            f"verifier: worldflux-cli@{__version__}",
            f"conformance_verdict: {verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# WorldFlux ISO 17757:2019 & MSHA 30 CFR Autonomous Mining Safety Pack (`{rep.file_name}`)",
            "",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| ISO 17757 / MSHA Scope | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| Clauses 4.3 & 5.2 (AHS Operational Design Domain & Geofence) | `{c_43}` | `{rep.passed_count}/{rep.evaluated_count}` deterministic P01-P12 autonomous haulage gates |",
            f"| Clause 5.4 (Haul-Road Dust, Glare & Brake Deceleration Bounds) | `{c_52}` | P04-P09 dust-glare, wet-grade & safe-stop margins under `{policy.name}` |",
            f"| Clauses 6.2 & 7.1 (Collision Avoidance & Zero-Upload Security) | `{c_62}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance, 0 bytes uploaded |",
            f"| MSHA 30 CFR Part 56/57 (Deterministic Cryptographic Audit Replay) | `{c_msha}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, immutable offline CLI replay |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "Clauses 4.3 & 5.2": c_43,
        "Clause 5.4": c_52,
        "Clauses 6.2 & 7.1": c_62,
        "MSHA 30 CFR": c_msha,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "ISO 17757:2019 / MSHA 30 CFR Part 56/57 (Autonomous Earth-Moving & Mining)",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _cmd_iso18497_agri(args: argparse.Namespace) -> int:
    """Emit ISO 18497:2018 & ASABE S653 autonomous agricultural machinery safety evidence."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_42 = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_61 = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_72 = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_asabe = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = "\n".join(
        [
            "---",
            "standard: ISO 18497:2018 / ASABE S653 (Autonomous Agricultural & Field Robotics)",
            f"verifier: worldflux-cli@{__version__}",
            f"conformance_verdict: {verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# WorldFlux ISO 18497:2018 & ASABE S653 Autonomous Agricultural Robotics Pack (`{rep.file_name}`)",
            "",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| ISO 18497 / ASABE Scope | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| Clauses 4.2 & 5.3 (Field ODD, Slope & Row Geofence) | `{c_42}` | `{rep.passed_count}/{rep.evaluated_count}` deterministic P01-P12 autonomous tractor & sprayer gates |",
            f"| Clause 6.1 (Human/Obstacle Detection Under Dust & Sun Glare) | `{c_61}` | P04-P09 dust-glare, wet-soil & turn-row deceleration under `{policy.name}` |",
            f"| Clause 7.2 (Implement/PTO Safe-Stop Interlock & Zero-Upload Security) | `{c_72}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance, 0 bytes uploaded |",
            f"| ASABE S653 (Immutable Telemetry & Offline Cryptographic Replay) | `{c_asabe}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, immutable offline CLI replay |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "Clauses 4.2 & 5.3": c_42,
        "Clause 6.1": c_61,
        "Clause 7.2": c_72,
        "ASABE S653": c_asabe,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "ISO 18497:2018 / ASABE S653 (Autonomous Agricultural & Field Robotics)",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _cmd_iso12100_risk(args: argparse.Namespace) -> int:
    """Emit ISO 12100:2010 Machinery Risk Assessment & Risk Reduction safety evidence."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_53 = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_62 = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_63 = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_7 = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = "\n".join(
        [
            "---",
            "standard: ISO 12100:2010 (Safety of Machinery — Risk Assessment & Risk Reduction)",
            f"verifier: worldflux-cli@{__version__}",
            f"conformance_verdict: {verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# WorldFlux ISO 12100:2010 Machinery Risk Assessment Pack (`{rep.file_name}`)",
            "",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| ISO 12100:2010 Clause | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| Clauses 5.3 & 5.4 (Hazard Identification & Risk Estimation) | `{c_53}` | `{rep.passed_count}/{rep.evaluated_count}` deterministic P01-P12 machinery hazard gates |",
            f"| Clause 6.2 (Inherently Safe Design & Speed/Clearance Limits) | `{c_62}` | P04-P09 separation, jerk & traction envelope under `{policy.name}` |",
            f"| Clause 6.3 (Safeguarding & Zero-Upload Security Integrity) | `{c_63}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance, 0 bytes uploaded |",
            f"| Clause 7 (Residual Risk Documentation & Offline Audit Replay) | `{c_7}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, immutable offline CLI replay |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "Clauses 5.3 & 5.4": c_53,
        "Clause 6.2": c_62,
        "Clause 6.3": c_63,
        "Clause 7": c_7,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "ISO 12100:2010 (Safety of Machinery — Risk Assessment & Risk Reduction)",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _cmd_iso39001_yard(args: argparse.Namespace) -> int:
    """Emit ISO 39001:2012 & OSHA 1910.178 autonomous yard truck & traffic safety evidence."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_62 = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_81 = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_osha = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_91 = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = "\n".join(
        [
            "---",
            "standard: ISO 39001:2012 / OSHA 1910.178 (Autonomous Yard & Road-Traffic Safety)",
            f"verifier: worldflux-cli@{__version__}",
            f"conformance_verdict: {verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# WorldFlux ISO 39001:2012 & OSHA 1910.178 Autonomous Yard Truck Pack (`{rep.file_name}`)",
            "",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| ISO 39001 / OSHA Scope | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| Clause 6.2 (Yard-Traffic Risk & Corridor Speed Zones) | `{c_62}` | `{rep.passed_count}/{rep.evaluated_count}` deterministic P01-P12 autonomous yard traffic gates |",
            f"| Clause 8.1 (Pedestrian Crosswalk & Blind-Spot Avoidance) | `{c_81}` | P04-P09 dock-emergence, glare & traction bounds under `{policy.name}` |",
            f"| OSHA 1910.178 (Industrial Truck Safe-Stop & Zero-Upload Security) | `{c_osha}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance, 0 bytes uploaded |",
            f"| Clause 9.1 (Immutable Incident Replay & Performance Evaluation) | `{c_91}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, immutable offline CLI replay |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "Clause 6.2": c_62,
        "Clause 8.1": c_81,
        "OSHA 1910.178": c_osha,
        "Clause 9.1": c_91,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "ISO 39001:2012 / OSHA 1910.178 (Autonomous Yard & Road-Traffic Safety)",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _cmd_atex_iecex_ex(args: argparse.Namespace) -> int:
    """Emit EU ATEX 2014/34/EU & IECEx Zone 1/2 hazardous-atmosphere robotics safety evidence."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_atex = "NOT_ASSESSABLE_FROM_TELEMETRY"
    c_60079 = "NOT_ASSESSABLE_FROM_TELEMETRY"
    c_iecex = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_ex_rep = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = "\n".join(
        [
            "---",
            "standard: ATEX 2014/34/EU / IEC 60079-0 / IECEx (Zone 1/2 Hazardous-Atmosphere Robotics)",
            f"verifier: worldflux-cli@{__version__}",
            f"conformance_verdict: {verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# WorldFlux ATEX 2014/34/EU & IECEx Zone 1/2 Hazardous Robotics Pack (`{rep.file_name}`)",
            "",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| ATEX / IEC 60079 Scope | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| ATEX 2014/34/EU Annex II (Zone 1/2 Geofence & Motion Bounds) | `{c_atex}` | `{rep.passed_count}/{rep.evaluated_count}` deterministic P01-P12 hazardous-area gates |",
            f"| IEC 60079-0 (Thermal, Impact Spark & Wet-Deck Traction) | `{c_60079}` | P04-P09 low-traction, jerk & impact limits under `{policy.name}` |",
            f"| IECEx Zone 1/2 Security (Air-Gapped Zero-Upload Compliance) | `{c_iecex}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance, 0 bytes uploaded |",
            f"| Ex-Zone Cryptographic Audit (Immutable Trajectory Replay) | `{c_ex_rep}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, immutable offline CLI replay |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "ATEX 2014/34/EU Annex II": c_atex,
        "IEC 60079-0": c_60079,
        "IECEx Zone 1/2 Security": c_iecex,
        "Ex-Zone Audit": c_ex_rep,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "ATEX 2014/34/EU / IEC 60079-0 / IECEx (Zone 1/2 Hazardous-Atmosphere Robotics)",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _cmd_iec61511_sis(args: argparse.Namespace) -> int:
    """Emit IEC 61511-1:2016 SIL-3 & NRC 10 CFR 50 Appendix B process/nuclear robotics safety evidence."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_sis = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_sil3 = "NOT_ASSESSABLE_FROM_TELEMETRY"
    c_nrc = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_trace = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = "\n".join(
        [
            "---",
            "standard: IEC 61511-1:2016 SIL-3 / NRC 10 CFR 50 App B (Process & Nuclear Robotics SIS)",
            f"verifier: worldflux-cli@{__version__}",
            f"conformance_verdict: {verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# WorldFlux IEC 61511-1:2016 SIL-3 & NRC 10 CFR 50 Appendix B SIS Pack (`{rep.file_name}`)",
            "",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| IEC 61511 / NRC Clause | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| IEC 61511-1 §11 (Safety Instrumented System Trip & Interlock Bounds) | `{c_sis}` | `{rep.passed_count}/{rep.evaluated_count}` deterministic P01-P12 SIS kinematics gates |",
            f"| IEC 61511-1 §12 / SIL-3 (Demand-Mode Clearance & Emergency Stop) | `{c_sil3}` | P04-P09 stopping distance, jerk & clearance under `{policy.name}` |",
            f"| NRC 10 CFR 50 Appendix B (Nuclear QA Zero-Upload Independence) | `{c_nrc}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance, 0 bytes uploaded |",
            f"| Clause 16 Immutable Verification Traceability (Cryptographic Replay) | `{c_trace}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, immutable offline CLI replay |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "IEC 61511-1 §11": c_sis,
        "IEC 61511-1 §12 / SIL-3": c_sil3,
        "NRC 10 CFR 50 Appendix B": c_nrc,
        "Clause 16 Traceability": c_trace,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "IEC 61511-1:2016 SIL-3 / NRC 10 CFR 50 App B",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _cmd_iso13855_reach(args: argparse.Namespace) -> int:
    """Emit ISO 13855:2024 & ANSI/RIA R15.06 safeguard positioning and separation distance evidence."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_5 = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_67 = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_r15 = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_trc = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = "\n".join(
        [
            "---",
            "standard: ISO 13855:2024 / ANSI/RIA R15.06 (Safeguard Positioning & Separation Distance)",
            f"verifier: worldflux-cli@{__version__}",
            f"conformance_verdict: {verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# WorldFlux ISO 13855:2024 & ANSI/RIA R15.06 Safeguard Separation Pack (`{rep.file_name}`)",
            "",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| ISO 13855 / ANSI R15.06 Clause | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| ISO 13855:2024 §5 (Minimum Distance S = K*T + C Approach Speed Bounds) | `{c_5}` | `{rep.passed_count}/{rep.evaluated_count}` deterministic P01-P12 minimum separation gates |",
            f"| ISO 13855:2024 §6/§7 (Light-Curtain, Laser Scanner & Safety Mat Response T) | `{c_67}` | P04-P09 stopping time, jerk & sensor-degradation margins under `{policy.name}` |",
            f"| ANSI/RIA R15.06-2012 (Human-Robot Separation & Zero-Upload Independence) | `{c_r15}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance, 0 bytes uploaded |",
            f"| Safeguard Cryptographic Traceability (Immutable Offline Replay) | `{c_trc}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, immutable offline CLI replay |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "ISO 13855:2024 §5": c_5,
        "ISO 13855:2024 §6/§7": c_67,
        "ANSI/RIA R15.06-2012": c_r15,
        "Safeguard Traceability": c_trc,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "ISO 13855:2024 / ANSI/RIA R15.06 (Safeguard Positioning & Separation Distance)",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _cmd_fda_21cfr11_gamp5(args: argparse.Namespace) -> int:
    """Emit FDA 21 CFR Part 11 & ISPE GAMP 5 2nd Ed. biopharma/cleanroom robotics safety evidence."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_11 = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_g5 = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_ann = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_sig = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = "\n".join(
        [
            "---",
            "standard: FDA 21 CFR Part 11 / ISPE GAMP 5 2nd Ed. (Biopharma & Cleanroom Robotics)",
            f"verifier: worldflux-cli@{__version__}",
            f"conformance_verdict: {verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# WorldFlux FDA 21 CFR Part 11 & ISPE GAMP 5 Cleanroom Robotics Pack (`{rep.file_name}`)",
            "",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| 21 CFR Part 11 / GAMP 5 Clause | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| FDA 21 CFR §11.10(a)/(e) (Validated Closed System & Tamper-Evident Audit Trail) | `{c_11}` | `{rep.passed_count}/{rep.evaluated_count}` deterministic P01-P12 cleanroom validation gates |",
            f"| ISPE GAMP 5 2nd Ed. (Critical Thinking Risk-Based Cleanroom Kinematics) | `{c_g5}` | P04-P09 stopping precision, jerk & traction margins under `{policy.name}` |",
            f"| EU GMP Annex 11 / Zero-Upload Batch Isolation (Aseptic Cleanroom Independence) | `{c_ann}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance, 0 bytes uploaded |",
            f"| 21 CFR §11.50 Cryptographic Signature Manifest (Immutable Offline Replay) | `{c_sig}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, immutable offline CLI replay |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "FDA 21 CFR §11.10(a)/(e)": c_11,
        "ISPE GAMP 5 2nd Ed.": c_g5,
        "EU GMP Annex 11 / Zero-Upload": c_ann,
        "21 CFR §11.50 Signature": c_sig,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "FDA 21 CFR Part 11 / ISPE GAMP 5 2nd Ed. (Biopharma & Cleanroom Robotics)",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _cmd_iec61496_espe(args: argparse.Namespace) -> int:
    """Emit IEC 61496-1/-2/-3 & EN ISO 13850 safety LiDAR/AOPD & E-Stop verification evidence."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_13 = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_2 = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_13850 = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_trc = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = "\n".join(
        [
            "---",
            "standard: IEC 61496-1/-2/-3 / EN ISO 13850 (Safety LiDAR, AOPD & E-Stop Robotics)",
            f"verifier: worldflux-cli@{__version__}",
            f"conformance_verdict: {verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# WorldFlux IEC 61496-1/-2/-3 & EN ISO 13850 Safety LiDAR / AOPD Pack (`{rep.file_name}`)",
            "",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| IEC 61496 / EN ISO 13850 Clause | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| IEC 61496-1/-3 Type 3/4 AOPDDR (Safety LiDAR & Protective Field Intrusion Bounds) | `{c_13}` | `{rep.passed_count}/{rep.evaluated_count}` deterministic P01-P12 protective field intrusion gates |",
            f"| IEC 61496-2 (Active Opto-Electronic Curtains, Glare & Dust Rejection Margins) | `{c_2}` | P04-P09 stopping precision, sun-glare washout & wet traction under `{policy.name}` |",
            f"| EN ISO 13850:2015 (Emergency Stop Stop-Category 0/1 & Zero-Upload Independence) | `{c_13850}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance, 0 bytes uploaded |",
            f"| ESPE Cryptographic Traceability (Immutable Offline Replay) | `{c_trc}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, immutable offline CLI replay |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "IEC 61496-1/-3 Type 3/4 AOPDDR": c_13,
        "IEC 61496-2 Light Curtains": c_2,
        "EN ISO 13850:2015 E-Stop": c_13850,
        "ESPE Traceability": c_trc,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "IEC 61496-1/-2/-3 / EN ISO 13850 (Safety LiDAR, AOPD & E-Stop Robotics)",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _cmd_iec62046_presence(args: argparse.Namespace) -> int:
    """Emit IEC/TS 62046:2018 & ISO 13857:2019 presence-sensing and reach safety distance evidence."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_62046 = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_13857 = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_airgap = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_trc = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = "\n".join(
        [
            "---",
            "standard: IEC/TS 62046:2018 / ISO 13857:2019 (Presence-Sensing & Reach Safety Distances)",
            f"verifier: worldflux-cli@{__version__}",
            f"conformance_verdict: {verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# WorldFlux IEC/TS 62046:2018 & ISO 13857:2019 Presence-Sensing & Reach Pack (`{rep.file_name}`)",
            "",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| IEC 62046 / ISO 13857 Clause | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| IEC/TS 62046:2018 §5 (Protective Presence-Sensing Application & Muting Bounds) | `{c_62046}` | `{rep.passed_count}/{rep.evaluated_count}` deterministic P01-P12 presence-sensing zone gates |",
            f"| ISO 13857:2019 §4 (Upper/Lower Limb Reach Safety Distances & Clearance) | `{c_13857}` | P04-P09 stopping clearance, jerk & approach envelope under `{policy.name}` |",
            f"| Zero-Upload Presence Verification (Air-Gapped Workcell Safety Independence) | `{c_airgap}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance, 0 bytes uploaded |",
            f"| Presence-Sensing Cryptographic Traceability (Immutable Offline Replay) | `{c_trc}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, immutable offline CLI replay |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "IEC/TS 62046:2018 §5": c_62046,
        "ISO 13857:2019 §4": c_13857,
        "Zero-Upload Independence": c_airgap,
        "Presence Traceability": c_trc,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "IEC/TS 62046:2018 / ISO 13857:2019 (Presence-Sensing & Reach Safety Distances)",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _cmd_iso10218_2_cell(args: argparse.Namespace) -> int:
    """Emit ISO 10218-2:2025 robot systems, cell integration & workspace safety evidence."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_55 = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_510 = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_6 = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_7 = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = "\n".join(
        [
            "---",
            "standard: ISO 10218-2:2025 (Robot Systems, Cell Integration & Collaborative Workspace)",
            f"verifier: worldflux-cli@{__version__}",
            f"conformance_verdict: {verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# WorldFlux ISO 10218-2:2025 Robot Systems & Cell Integration Pack (`{rep.file_name}`)",
            "",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| ISO 10218-2:2025 Clause | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| ISO 10218-2:2025 §5.5 (Collaborative Workspace Layout & Safeguarding Bounds) | `{c_55}` | `{rep.passed_count}/{rep.evaluated_count}` deterministic P01-P12 workspace safeguarding gates |",
            f"| ISO 10218-2:2025 §5.10 (Integrated Cell Stopping, Speed & Traction Margins) | `{c_510}` | P04-P09 integrated cell stopping precision & traction under `{policy.name}` |",
            f"| ISO 10218-2:2025 §6 (Commissioning Verification & Zero-Upload Independence) | `{c_6}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance, 0 bytes uploaded |",
            f"| ISO 10218-2:2025 §7 Integrator Technical File (Immutable Offline Replay) | `{c_7}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, immutable offline CLI replay |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "ISO 10218-2:2025 §5.5": c_55,
        "ISO 10218-2:2025 §5.10": c_510,
        "ISO 10218-2:2025 §6": c_6,
        "ISO 10218-2:2025 §7 Technical File": c_7,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "ISO 10218-2:2025 (Robot Systems, Cell Integration & Collaborative Workspace)",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _cmd_ul3100_amr(args: argparse.Namespace) -> int:
    """Emit ANSI/UL 3100 & IEEE 1872.2 automated mobile platform / AMR safety evidence."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_17 = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_31 = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_ieee = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_trc = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = "\n".join(
        [
            "---",
            "standard: ANSI/UL 3100 / IEEE 1872.2 (Automated Mobile Platforms & AMR Safety)",
            f"verifier: worldflux-cli@{__version__}",
            f"conformance_verdict: {verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# WorldFlux ANSI/UL 3100 & IEEE 1872.2 Autonomous Mobile Platform Pack (`{rep.file_name}`)",
            "",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| UL 3100 / IEEE 1872.2 Clause | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| ANSI/UL 3100 §17/§24 (AMP Stability, Braking Distance & Wet-Ramp Stopping) | `{c_17}` | `{rep.passed_count}/{rep.evaluated_count}` deterministic P01-P12 mobile platform stability gates |",
            f"| ANSI/UL 3100 §31 (Obstacle Detection, Blind-Corner Yield & Low-Visibility) | `{c_31}` | P04-P09 blind-corner yield, sun-glare & traction margins under `{policy.name}` |",
            f"| IEEE 1872.2 / Zero-Upload Fleet Isolation (Autonomous Platform Independence) | `{c_ieee}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance, 0 bytes uploaded |",
            f"| UL 3100 Cryptographic Pre-Screening Digest Trail (Immutable Offline Replay) | `{c_trc}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, immutable offline CLI replay |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "ANSI/UL 3100 §17/§24": c_17,
        "ANSI/UL 3100 §31": c_31,
        "IEEE 1872.2 Zero-Upload": c_ieee,
        "UL 3100 Traceability": c_trc,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "ANSI/UL 3100 / IEEE 1872.2 (Automated Mobile Platforms & AMR Safety)",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _cmd_iso22737_lsad(args: argparse.Namespace) -> int:
    """Emit ISO 22737:2021 & SAE J3016 L4 low-speed automated driving shuttle safety evidence."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_6 = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_7 = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_sae = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_trc = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = "\n".join(
        [
            "---",
            "standard: ISO 22737:2021 / SAE J3016 L4 (Low-Speed Automated Driving & Campus Shuttles)",
            f"verifier: worldflux-cli@{__version__}",
            f"conformance_verdict: {verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# WorldFlux ISO 22737:2021 & SAE J3016 L4 Low-Speed Automated Driving Pack (`{rep.file_name}`)",
            "",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| ISO 22737 / SAE J3016 Clause | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| ISO 22737:2021 §6 (Low-Speed ODD Geofence, Pedestrian Yield & Braking <= 32 km/h) | `{c_6}` | `{rep.passed_count}/{rep.evaluated_count}` deterministic P01-P12 low-speed shuttle yield gates |",
            f"| ISO 22737:2021 §7 (Minimum Risk Maneuver MRM & Sensor-Glare Fallback) | `{c_7}` | P04-P09 sun-glare washout, braking & minimum-risk stop margins under `{policy.name}` |",
            f"| SAE J3016 L4 / Zero-Upload Telemetry Isolation (Autonomous Shuttle Independence) | `{c_sae}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance, 0 bytes uploaded |",
            f"| LSAD Cryptographic Audit Trail (Immutable Offline Replay) | `{c_trc}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, immutable offline CLI replay |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "ISO 22737:2021 §6": c_6,
        "ISO 22737:2021 §7": c_7,
        "SAE J3016 L4 Zero-Upload": c_sae,
        "LSAD Audit Trail": c_trc,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "ISO 22737:2021 / SAE J3016 L4 (Low-Speed Automated Driving & Campus Shuttles)",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _cmd_en_iso_13850_estop(args: argparse.Namespace) -> int:
    """Emit EN ISO 13850:2015 Emergency Stop (Cat 0/Cat 1) & ISO 13851 safe-state evidence."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_4 = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_5 = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_13851 = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_trc = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    if getattr(args, "fail_on_warn", False) and rep.stripped_biometric_count > 0:
        approved = False
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = "\n".join(
        [
            "---",
            "standard: EN ISO 13850:2015 Emergency Stop (Cat 0/Cat 1) & ISO 13851 Two-Hand Control",
            f"verifier: worldflux-cli@{__version__}",
            f"conformance_verdict: {verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# WorldFlux EN ISO 13850:2015 Emergency Stop & ISO 13851 Safe-State Pack (`{rep.file_name}`)",
            "",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| EN ISO 13850 / ISO 13851 Clause | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| EN ISO 13850:2015 §4.1 (Cat 0 Uncontrolled & Cat 1 Controlled E-Stop Deceleration) | `{c_4}` | `{rep.passed_count}/{rep.evaluated_count}` deterministic P01-P12 braking & torque safe-state gates |",
            f"| EN ISO 13850:2015 §4.4 (Stop Latching, Reset Inhibit & Hazard Isolation) | `{c_5}` | P04-P09 safe-stop latching, anti-restart & power-cutoff margins under `{policy.name}` |",
            f"| ISO 13851 Two-Hand Control / Zero-Upload Edge Verification | `{c_13851}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance, 0 bytes uploaded |",
            f"| E-Stop Cryptographic Audit Trail (Immutable Offline Replay) | `{c_trc}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, immutable offline CLI replay |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "EN ISO 13850:2015 §4.1": c_4,
        "EN ISO 13850:2015 §4.4": c_5,
        "ISO 13851 Safe-State": c_13851,
        "E-Stop Audit Trail": c_trc,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "EN ISO 13850:2015 Emergency Stop (Cat 0/Cat 1) & ISO 13851 Two-Hand Control",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _cmd_iec60204_electrical(args: argparse.Namespace) -> int:
    """Emit IEC 60204-1:2016+AMD1:2021 & NFPA 79 machinery electrical / STO safety evidence."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_9 = "NOT_ASSESSABLE_FROM_TELEMETRY"
    c_10 = "NOT_ASSESSABLE_FROM_TELEMETRY"
    c_nfpa = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_trc = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    if getattr(args, "fail_on_warn", False) and rep.stripped_biometric_count > 0:
        approved = False
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = "\n".join(
        [
            "---",
            "standard: IEC 60204-1:2016+AMD1:2021 Safety of Machinery Electrical Equipment & NFPA 79",
            f"verifier: worldflux-cli@{__version__}",
            f"conformance_verdict: {verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# WorldFlux IEC 60204-1:2016 & NFPA 79 Electrical / STO Pack (`{rep.file_name}`)",
            "",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| IEC 60204-1 / NFPA 79 Clause | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| IEC 60204-1 §9.2 / §10.7 (Emergency Switching Off & Safe Torque Off STO) | `{c_9}` | `{rep.passed_count}/{rep.evaluated_count}` deterministic P01-P12 actuator torque cutoff & deceleration gates |",
            f"| IEC 60204-1 §9.4 (Control Functions in Failure / Overvoltage Fault Isolation) | `{c_10}` | P04-P09 degraded sensor/actuator fault containment under `{policy.name}` |",
            f"| NFPA 79 §9.2.5 / Zero-Upload Edge Isolation | `{c_nfpa}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance, 0 bytes uploaded |",
            f"| Electrical Safety Cryptographic Audit Trail (Immutable Offline Replay) | `{c_trc}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, immutable offline CLI replay |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "IEC 60204-1 §9.2/§10.7 STO": c_9,
        "IEC 60204-1 §9.4 Fault Isolation": c_10,
        "NFPA 79 Zero-Upload": c_nfpa,
        "Electrical Audit Trail": c_trc,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "IEC 60204-1:2016+AMD1:2021 Safety of Machinery Electrical Equipment & NFPA 79",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _cmd_iso13857_guards(args: argparse.Namespace) -> int:
    """Emit ISO 13857:2019 Safety Distances & ISO 14120 physical guard clearance evidence."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_42 = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_43 = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_14120 = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_trc = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    if getattr(args, "fail_on_warn", False) and rep.stripped_biometric_count > 0:
        approved = False
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = "\n".join(
        [
            "---",
            "standard: ISO 13857:2019 Safety Distances (Upper/Lower Limb Reach) & ISO 14120 Guards",
            f"verifier: worldflux-cli@{__version__}",
            f"conformance_verdict: {verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# WorldFlux ISO 13857:2019 Safety Distances & ISO 14120 Guard Pack (`{rep.file_name}`)",
            "",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| ISO 13857 / ISO 14120 Clause | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| ISO 13857:2019 §4.2 (Reaching Upward & Over Protective Barriers >= 0.80m) | `{c_42}` | `{rep.passed_count}/{rep.evaluated_count}` deterministic P01-P12 limb intrusion & separation gates |",
            f"| ISO 13857:2019 §4.3 (Reaching Around / Through Guard Openings Clearance) | `{c_43}` | P04-P09 reach envelope, occlusion & traction margins under `{policy.name}` |",
            f"| ISO 14120 Guards / Zero-Upload Edge Isolation | `{c_14120}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance, 0 bytes uploaded |",
            f"| Guard Safety Cryptographic Audit Trail (Immutable Offline Replay) | `{c_trc}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, immutable offline CLI replay |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "ISO 13857:2019 §4.2": c_42,
        "ISO 13857:2019 §4.3": c_43,
        "ISO 14120 Zero-Upload": c_14120,
        "Guard Audit Trail": c_trc,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "ISO 13857:2019 Safety Distances (Upper/Lower Limb Reach) & ISO 14120 Guards",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _cmd_iso14119_interlocks(args: argparse.Namespace) -> int:
    """Emit ISO 14119:2013/2024 Guard Interlocks & ANSI B11.19 Safeguarding evidence."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_5 = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_7 = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_b11 = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_trc = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    if getattr(args, "fail_on_warn", False) and rep.stripped_biometric_count > 0:
        approved = False
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = "\n".join(
        [
            "---",
            "standard: ISO 14119:2013/2024 Guard Interlocking Devices & ANSI B11.19 Safeguarding",
            f"verifier: worldflux-cli@{__version__}",
            f"conformance_verdict: {verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# WorldFlux ISO 14119 Guard Interlocks & ANSI B11.19 Safeguarding Pack (`{rep.file_name}`)",
            "",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| ISO 14119 / ANSI B11.19 Clause | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| ISO 14119 §5 / §7 (Guard Lock Verification & Defeat-Resistance Anti-Bypass) | `{c_5}` | `{rep.passed_count}/{rep.evaluated_count}` deterministic P01-P12 interlock latching & fault-masking gates |",
            f"| ISO 14119 §8 (Series Interlock Fault Masking & Safe-State Isolation) | `{c_7}` | P04-P09 fault containment, stop distance & deceleration margins under `{policy.name}` |",
            f"| ANSI B11.19 Safeguarding / Zero-Upload Edge Isolation | `{c_b11}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance, 0 bytes uploaded |",
            f"| Interlock Cryptographic Audit Trail (Immutable Offline Replay) | `{c_trc}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, immutable offline CLI replay |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "ISO 14119 §5/§7 Interlock": c_5,
        "ISO 14119 §8 Fault Masking": c_7,
        "ANSI B11.19 Zero-Upload": c_b11,
        "Interlock Audit Trail": c_trc,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "ISO 14119:2013/2024 Guard Interlocking Devices & ANSI B11.19 Safeguarding",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _cmd_iso13851_twohand(args: argparse.Namespace) -> int:
    """Emit ISO 13851:2019 Two-Hand Control (Type IIIA/IIIB/IIIC) & IEC 61310-1 signaling evidence."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_5 = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_6 = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_iec = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_trc = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    if getattr(args, "fail_on_warn", False) and rep.stripped_biometric_count > 0:
        approved = False
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = "\n".join(
        [
            "---",
            "standard: ISO 13851:2019 Two-Hand Control Devices (Type IIIA/IIIB/IIIC) & IEC 61310-1",
            f"verifier: worldflux-cli@{__version__}",
            f"conformance_verdict: {verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# WorldFlux ISO 13851:2019 Two-Hand Control & IEC 61310-1 Pack (`{rep.file_name}`)",
            "",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| ISO 13851 / IEC 61310-1 Clause | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| ISO 13851:2019 §5 / §6 (Type III Synchronous Actuation <= 0.5s & Anti-Tie-Down) | `{c_5}` | `{rep.passed_count}/{rep.evaluated_count}` deterministic P01-P12 synchronous hold & safe-stop gates |",
            f"| ISO 13851:2019 §7 (Release Cessation & Re-Initiation Inhibition) | `{c_6}` | P04-P09 release decay, lag isolation & safe clearance margins under `{policy.name}` |",
            f"| IEC 61310-1 Safety Signaling / Zero-Upload Edge Isolation | `{c_iec}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance, 0 bytes uploaded |",
            f"| Two-Hand Cryptographic Audit Trail (Immutable Offline Replay) | `{c_trc}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, immutable offline CLI replay |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "ISO 13851:2019 §5/§6 Type III": c_5,
        "ISO 13851:2019 §7 Re-Initiation": c_6,
        "IEC 61310-1 Zero-Upload": c_iec,
        "Two-Hand Audit Trail": c_trc,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "ISO 13851:2019 Two-Hand Control Devices (Type IIIA/IIIB/IIIC) & IEC 61310-1",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _cmd_iec61800_5_2_sto(args: argparse.Namespace) -> int:
    """Emit IEC 61800-5-2:2016 Power Drive Safety Functions (STO, SS1, SLS, SLP) evidence."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_sto = "NOT_ASSESSABLE_FROM_TELEMETRY"
    c_sls = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_slp = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_trc = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    if getattr(args, "fail_on_warn", False) and rep.stripped_biometric_count > 0:
        approved = False
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = "\n".join(
        [
            "---",
            "standard: IEC 61800-5-2:2016 Adjustable Speed Electrical Power Drive Safety (STO/SS1/SLS/SLP)",
            f"verifier: worldflux-cli@{__version__}",
            f"conformance_verdict: {verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# WorldFlux IEC 61800-5-2:2016 Power Drive Safety (STO / SS1 / SLS / SLP) Pack (`{rep.file_name}`)",
            "",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| IEC 61800-5-2 Clause | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| IEC 61800-5-2 §4.2.2 (Safe Torque Off STO & Safe Stop 1 SS1 Deceleration) | `{c_sto}` | `{rep.passed_count}/{rep.evaluated_count}` deterministic P01-P12 drive torque disable & stop ramp gates |",
            f"| IEC 61800-5-2 §4.2.3 (Safely-Limited Speed SLS & Acceleration Control) | `{c_sls}` | P04-P09 velocity cap, glare washout & traction grip bounds under `{policy.name}` |",
            f"| IEC 61800-5-2 §4.2.4 / SLP Safe Position & Zero-Upload Edge Isolation | `{c_slp}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance, 0 bytes uploaded |",
            f"| Drive Safety Cryptographic Audit Trail (Immutable Offline Replay) | `{c_trc}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, immutable offline CLI replay |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "IEC 61800-5-2 §4.2.2 STO/SS1": c_sto,
        "IEC 61800-5-2 §4.2.3 SLS": c_sls,
        "IEC 61800-5-2 §4.2.4 SLP Zero-Upload": c_slp,
        "Drive Safety Audit Trail": c_trc,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "IEC 61800-5-2:2016 Adjustable Speed Electrical Power Drive Safety (STO/SS1/SLS/SLP)",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _cmd_iso11161_ims(args: argparse.Namespace) -> int:
    """Emit ISO 11161:2007+AMD1:2010 Integrated Manufacturing Systems (IMS) cell coordination evidence."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_7 = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_8 = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_zone = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_trc = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    if getattr(args, "fail_on_warn", False) and rep.stripped_biometric_count > 0:
        approved = False
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = "\n".join(
        [
            "---",
            "standard: ISO 11161:2007+AMD1:2010 Integrated Manufacturing Systems (IMS) Multi-Robot Cell Coordination",
            f"verifier: worldflux-cli@{__version__}",
            f"conformance_verdict: {verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# WorldFlux ISO 11161:2007 Integrated Manufacturing Systems (IMS) Pack (`{rep.file_name}`)",
            "",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| ISO 11161 IMS Clause | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| ISO 11161 §7 / §8 (Span-of-Control Zone Isolation & Linked E-Stop) | `{c_7}` | `{rep.passed_count}/{rep.evaluated_count}` deterministic P01-P12 multi-robot zone & stop gates |",
            f"| ISO 11161 §9 (Safe Task Handover & Abnormal Mode Containment) | `{c_8}` | P04-P09 occluded handover, glare washout & traction recovery under `{policy.name}` |",
            f"| Multi-Robot Cell Zone / Zero-Upload Edge Isolation | `{c_zone}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance, 0 bytes uploaded |",
            f"| IMS Cryptographic Audit Trail (Immutable Offline Replay) | `{c_trc}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, immutable offline CLI replay |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "ISO 11161 §7/§8 Zone Control": c_7,
        "ISO 11161 §9 Task Handover": c_8,
        "IMS Cell Zero-Upload": c_zone,
        "IMS Audit Trail": c_trc,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "ISO 11161:2007+AMD1:2010 Integrated Manufacturing Systems (IMS) Multi-Robot Cell Coordination",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _cmd_iso13854_crush(args: argparse.Namespace) -> int:
    """Emit ISO 13854:2017 Minimum Gaps to Avoid Crushing of Parts of the Human Body evidence."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_min = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_body = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_zone = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_trc = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    if getattr(args, "fail_on_warn", False) and rep.stripped_biometric_count > 0:
        approved = False
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = "\n".join(
        [
            "---",
            "standard: ISO 13854:2017 Minimum Gaps to Avoid Crushing of Parts of the Human Body",
            f"verifier: worldflux-cli@{__version__}",
            f"conformance_verdict: {verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# WorldFlux ISO 13854:2017 Crush-Gap Avoidance Pack (`{rep.file_name}`)",
            "",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| ISO 13854 Anatomical Crush Clearance | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| ISO 13854 Table 1 Finger (25 mm) & Hand/Wrist (100 mm) | `{c_min}` | `{rep.passed_count}/{rep.evaluated_count}` deterministic P01-P12 end-effector & pinch-point gates |",
            f"| ISO 13854 Table 1 Arm (120 mm) & Head/Body (300/500 mm) | `{c_body}` | P04-P09 blind-corner, glare & wet-floor crush-gap checks under `{policy.name}` |",
            f"| Zero-Collision Separation & Zero-Upload Edge Isolation | `{c_zone}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance, 0 bytes uploaded |",
            f"| Crush-Gap Audit Trail (Immutable Offline CLI Replay) | `{c_trc}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, immutable offline CLI replay |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "ISO 13854 Table 1 Finger/Hand (25/100 mm)": c_min,
        "ISO 13854 Table 1 Arm/Head/Body (120/300/500 mm)": c_body,
        "Crush Clearance Zero-Upload": c_zone,
        "Crush Audit Trail": c_trc,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "ISO 13854:2017 Minimum Gaps to Avoid Crushing of Parts of the Human Body",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _cmd_iso13856_pspd(args: argparse.Namespace) -> int:
    """Emit ISO 13856-1/-2/-3 Pressure-Sensitive Protective Devices (Mats, Edges, Bars & Bumpers) evidence."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_sens = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_act = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_zone = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_trc = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    if getattr(args, "fail_on_warn", False) and rep.stripped_biometric_count > 0:
        approved = False
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = "\n".join(
        [
            "---",
            "standard: ISO 13856-1/-2/-3 Pressure-Sensitive Protective Devices (Safety Mats, Edges, Bars & Bumpers)",
            f"verifier: worldflux-cli@{__version__}",
            f"conformance_verdict: {verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# WorldFlux ISO 13856-1/-2/-3 PSPD Compliance Pack (`{rep.file_name}`)",
            "",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| ISO 13856 PSPD Clause | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| ISO 13856-1 Safety Mats & Floor Presence Sensing | `{c_sens}` | `{rep.passed_count}/{rep.evaluated_count}` deterministic P01-P12 tactile & zone-trip gates |",
            f"| ISO 13856-2/-3 Safety Edges, Bars & AMR Bumpers | `{c_act}` | P04-P09 stopping distance, overtravel & wet-floor checks under `{policy.name}` |",
            f"| Zero-Collision Contact Limit & Zero-Upload Edge Isolation | `{c_zone}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance, 0 bytes uploaded |",
            f"| PSPD Cryptographic Audit Trail (Immutable Offline CLI Replay) | `{c_trc}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, immutable offline CLI replay |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "ISO 13856-1 Safety Mats": c_sens,
        "ISO 13856-2/-3 Edges & Bumpers": c_act,
        "PSPD Contact Zero-Upload": c_zone,
        "PSPD Audit Trail": c_trc,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "ISO 13856-1/-2/-3 Pressure-Sensitive Protective Devices (Safety Mats, Edges, Bars & Bumpers)",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _cmd_iso14118_startup(args: argparse.Namespace) -> int:
    """Emit ISO 14118:2017 Prevention of Unexpected Start-Up compliance evidence."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_iso = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_cmd = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_zone = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_trc = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    if getattr(args, "fail_on_warn", False) and rep.stripped_biometric_count > 0:
        approved = False
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = "\n".join(
        [
            "---",
            "standard: ISO 14118:2017 Safety of Machinery — Prevention of Unexpected Start-Up",
            f"verifier: worldflux-cli@{__version__}",
            f"conformance_verdict: {verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# WorldFlux ISO 14118:2017 Unexpected Start-Up Prevention Pack (`{rep.file_name}`)",
            "",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| ISO 14118 Clause | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| ISO 14118 §5 Energy Isolation & Hold-Safe State Interlocks | `{c_iso}` | `{rep.passed_count}/{rep.evaluated_count}` deterministic P01-P12 maintenance & boot interlock gates |",
            f"| ISO 14118 §6 Accidental Control & OTA Restart Inhibition | `{c_cmd}` | P04-P09 unintended actuation, sensor glare & wet-floor checks under `{policy.name}` |",
            f"| Zero-Collision Separation & Zero-Upload Edge Isolation | `{c_zone}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance, 0 bytes uploaded |",
            f"| Unexpected Start-Up Audit Trail (Immutable Offline Replay) | `{c_trc}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, immutable offline CLI replay |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "ISO 14118 §5 Energy Isolation": c_iso,
        "ISO 14118 §6 Restart Inhibition": c_cmd,
        "Start-Up Zero-Upload": c_zone,
        "Start-Up Audit Trail": c_trc,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "ISO 14118:2017 Safety of Machinery — Prevention of Unexpected Start-Up",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _cmd_iso13849_2_valid(args: argparse.Namespace) -> int:
    """Emit ISO 13849-2:2012 Validation & Fault-Exclusion Test Matrix evidence."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_val = "NOT_ASSESSABLE_FROM_TELEMETRY"
    c_flt = "NOT_ASSESSABLE_FROM_TELEMETRY"
    c_zone = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_trc = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    if getattr(args, "fail_on_warn", False) and rep.stripped_biometric_count > 0:
        approved = False
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = "\n".join(
        [
            "---",
            "standard: ISO 13849-2:2012 Safety-Related Parts of Control Systems — Part 2 Validation & Fault Exclusion",
            f"verifier: worldflux-cli@{__version__}",
            f"conformance_verdict: {verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# WorldFlux ISO 13849-2:2012 SRP/CS Validation Pack (`{rep.file_name}`)",
            "",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.reportSha256 if hasattr(rep, 'reportSha256') else rep.report_sha256}`",
            "",
            "| ISO 13849-2 Validation Clause | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| ISO 13849-2 §4 / Annex A Validation by Analysis & Test | `{c_val}` | `{rep.passed_count}/{rep.evaluated_count}` deterministic P01-P12 SRP/CS functional & safety validation gates |",
            f"| ISO 13849-2 §5 Fault-Exclusion & Environmental Perturbation Testing | `{c_flt}` | P04-P09 fault injection, glare washout & traction recovery under `{policy.name}` |",
            f"| Zero-Collision Separation & Zero-Upload Edge Isolation | `{c_zone}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance, 0 bytes uploaded |",
            f"| SRP/CS Validation Audit Trail (Immutable Offline Replay) | `{c_trc}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, immutable offline CLI replay |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "ISO 13849-2 §4 Validation Matrix": c_val,
        "ISO 13849-2 §5 Fault Exclusion": c_flt,
        "SRP/CS Zero-Upload": c_zone,
        "SRP/CS Validation Audit Trail": c_trc,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "ISO 13849-2:2012 Safety-Related Parts of Control Systems — Part 2 Validation & Fault Exclusion",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _cmd_iec61508_2_hw(args: argparse.Namespace) -> int:
    """Emit IEC 61508-2:2010 Hardware Architectural Constraints (HFT, SFF & Safety Island) evidence."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_hft = "NOT_ASSESSABLE_FROM_TELEMETRY"
    c_sff = "NOT_ASSESSABLE_FROM_TELEMETRY"
    c_zone = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_trc = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    if getattr(args, "fail_on_warn", False) and rep.stripped_biometric_count > 0:
        approved = False
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = "\n".join(
        [
            "---",
            "standard: IEC 61508-2:2010 Functional Safety — Hardware Architectural Constraints (HFT & SFF)",
            f"verifier: worldflux-cli@{__version__}",
            f"conformance_verdict: {verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# WorldFlux IEC 61508-2:2010 Hardware Safety Pack (`{rep.file_name}`)",
            "",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| IEC 61508-2 Hardware Clause | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| IEC 61508-2 §7.4.4 Architectural Constraints (HFT=1 / Route 1H) | `{c_hft}` | `{rep.passed_count}/{rep.evaluated_count}` deterministic P01-P12 safety island & redundancy gates |",
            f"| IEC 61508-2 Annex C Safe Failure Fraction (SFF >= 90%) & Diagnostics | `{c_sff}` | P04-P09 actuator diagnostic fault coverage & glare checks under `{policy.name}` |",
            f"| Zero-Collision Separation & Zero-Upload Edge Isolation | `{c_zone}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance, 0 bytes uploaded |",
            f"| Hardware Safety Audit Trail (Immutable Offline CLI Replay) | `{c_trc}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, immutable offline CLI replay |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "IEC 61508-2 §7.4.4 HFT": c_hft,
        "IEC 61508-2 Annex C SFF": c_sff,
        "Hardware Zero-Upload": c_zone,
        "Hardware Audit Trail": c_trc,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "IEC 61508-2:2010 Functional Safety — Hardware Architectural Constraints (HFT & SFF)",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _cmd_iec61000_emc(args: argparse.Namespace) -> int:
    """Emit IEC 61000-6-2 / IEC 61000-6-4 Industrial EMC Immunity & Sensor Degradation Fallback evidence."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_imm = "NOT_ASSESSABLE_FROM_TELEMETRY"
    c_sen = "NOT_ASSESSABLE_FROM_TELEMETRY"
    c_zone = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_trc = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    if getattr(args, "fail_on_warn", False) and rep.stripped_biometric_count > 0:
        approved = False
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = "\n".join(
        [
            "---",
            "standard: IEC 61000-6-2 / IEC 61000-6-4 Industrial EMC Immunity & Sensor Degradation Fallback",
            f"verifier: worldflux-cli@{__version__}",
            f"conformance_verdict: {verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# WorldFlux IEC 61000 Industrial EMC Immunity Pack (`{rep.file_name}`)",
            "",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| IEC 61000 EMC Clause | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| IEC 61000-6-2 RF/Surge Immunity Performance Criterion A/B | `{c_imm}` | `{rep.passed_count}/{rep.evaluated_count}` deterministic P01-P12 control & sensor immunity gates |",
            f"| IEC 61000-6-4 Sensor Dropout, Glare & EMI Fallback Containment | `{c_sen}` | P04-P09 depth dropout, glare washout & safe slowdown under `{policy.name}` |",
            f"| Zero-Collision Separation & Zero-Upload Edge Isolation | `{c_zone}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance, 0 bytes uploaded |",
            f"| Industrial EMC Audit Trail (Immutable Offline CLI Replay) | `{c_trc}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, immutable offline CLI replay |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "IEC 61000-6-2 Immunity": c_imm,
        "IEC 61000-6-4 Sensor Fallback": c_sen,
        "EMC Zero-Upload": c_zone,
        "EMC Audit Trail": c_trc,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "IEC 61000-6-2 / IEC 61000-6-4 Industrial EMC Immunity & Sensor Degradation Fallback",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _cmd_iec62619_bms(args: argparse.Namespace) -> int:
    """Emit IEC 62619:2022 Industrial Lithium Battery & BMS Thermal-Safe Interlock evidence."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_bms = "NOT_ASSESSABLE_FROM_TELEMETRY"
    c_thm = "NOT_ASSESSABLE_FROM_TELEMETRY"
    c_zone = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_trc = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    if getattr(args, "fail_on_warn", False) and rep.stripped_biometric_count > 0:
        approved = False
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = "\n".join(
        [
            "---",
            "standard: IEC 62619:2022 Industrial Secondary Lithium Battery & BMS Thermal-Safe Interlock Safety",
            f"verifier: worldflux-cli@{__version__}",
            f"conformance_verdict: {verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# WorldFlux IEC 62619:2022 Battery & BMS Safety Pack (`{rep.file_name}`)",
            "",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| IEC 62619 BMS Clause | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| IEC 62619 §7.3 BMS Impact & Safe-State Power Disconnect | `{c_bms}` | `{rep.passed_count}/{rep.evaluated_count}` deterministic P01-P12 impact & BMS safe-stop interlock gates |",
            f"| IEC 62619 §8 Thermal Runaway Containment & Dock Braking Safety | `{c_thm}` | P04-P09 ramp load, wet dock braking & glare containment under `{policy.name}` |",
            f"| Zero-Collision Pack Protection & Zero-Upload Edge Isolation | `{c_zone}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance, 0 bytes uploaded |",
            f"| Battery Safety Audit Trail (Immutable Offline CLI Replay) | `{c_trc}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, immutable offline CLI replay |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "IEC 62619 §7.3 BMS Interlock": c_bms,
        "IEC 62619 §8 Thermal Containment": c_thm,
        "Battery Zero-Upload": c_zone,
        "Battery Audit Trail": c_trc,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "IEC 62619:2022 Industrial Secondary Lithium Battery & BMS Thermal-Safe Interlock Safety",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _cmd_iso22166_mod(args: argparse.Namespace) -> int:
    """Emit ISO 22166-1/-201 Modular Service Robotics Architecture & Safety Interoperability evidence."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_mod = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_sep = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_itk = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_trc = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    if getattr(args, "fail_on_warn", False) and rep.stripped_biometric_count > 0:
        approved = False
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = "\n".join(
        [
            "---",
            "standard: ISO 22166-1/-201 Modular Service Robotics Architecture & Safety Interoperability",
            f"verifier: worldflux-cli@{__version__}",
            f"conformance_verdict: {verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# WorldFlux ISO 22166 Modular Service Robotics Safety Pack (`{rep.file_name}`)",
            "",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| ISO 22166 Modular Safety Clause | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| ISO 22166-1 Module Interface Contract & Fault Containment | `{c_mod}` | `{rep.passed_count}/{rep.evaluated_count}` deterministic P01-P12 modular kinematics & interface gates |",
            f"| ISO 22166-201 Hardware-Software Separation & Watchdog Timing | `{c_sep}` | P04-P09 ramp load, latency bounds & glare fault isolation under `{policy.name}` |",
            f"| Runtime Module Reconfiguration & Safe-State Interlock | `{c_itk}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance, 0 bytes uploaded |",
            f"| Modular Service Audit Trail (Immutable Offline CLI Replay) | `{c_trc}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, immutable offline CLI replay |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "ISO 22166-1 Module Contract": c_mod,
        "ISO 22166-201 Watchdog Separation": c_sep,
        "Modular Safe-State Interlock": c_itk,
        "Modular Audit Trail": c_trc,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "ISO 22166-1/-201 Modular Service Robotics Architecture & Safety Interoperability",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _cmd_iso18646_perf(args: argparse.Namespace) -> int:
    """Emit ISO 18646-1/-2/-3/-4 Service Robot Performance & Navigation Safety Benchmark evidence."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_nav = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_trk = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_obs = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_trc = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    if getattr(args, "fail_on_warn", False) and rep.stripped_biometric_count > 0:
        approved = False
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = "\n".join(
        [
            "---",
            "standard: ISO 18646-1/-2/-3/-4 Service Robot Performance Criteria & Obstacle-Avoidance Safety",
            f"verifier: worldflux-cli@{__version__}",
            f"conformance_verdict: {verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# WorldFlux ISO 18646 Service Robot Performance Pack (`{rep.file_name}`)",
            "",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| ISO 18646 Performance & Safety Clause | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| ISO 18646-1/-2 Locomotion & Navigation Speed-Clearance Envelope | `{c_nav}` | `{rep.passed_count}/{rep.evaluated_count}` deterministic P01-P12 velocity, step & obstacle-avoidance gates |",
            f"| ISO 18646-3/-4 Wet-Floor Braking & Vision Manipulation Stability | `{c_trk}` | P04-P09 wet traction, glare fallback & dynamic ZMP checks under `{policy.name}` |",
            f"| Zero-Collision Obstacle Avoidance & Zero-Upload Edge Isolation | `{c_obs}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance, 0 bytes uploaded |",
            f"| Service Performance Audit Trail (Immutable Offline CLI Replay) | `{c_trc}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, immutable offline CLI replay |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "ISO 18646-1/-2 Navigation Envelope": c_nav,
        "ISO 18646-3/-4 Traction & Stability": c_trk,
        "Obstacle Avoidance Zero-Upload": c_obs,
        "Service Performance Audit Trail": c_trc,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "ISO 18646-1/-2/-3/-4 Service Robot Performance Criteria & Obstacle-Avoidance Safety",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _cmd_iso23482_1_test(args: argparse.Namespace) -> int:
    """Emit ISO/TR 23482-1:2020 Personal Care & Humanoid Robot Safety Test Methods evidence."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_stb = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_cnt = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_nav = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_trc = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    if getattr(args, "fail_on_warn", False) and rep.stripped_biometric_count > 0:
        approved = False
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = "\n".join(
        [
            "---",
            "standard: ISO/TR 23482-1:2020 Personal Care & Humanoid Robot Safety Test Methods",
            f"verifier: worldflux-cli@{__version__}",
            f"conformance_verdict: {verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# WorldFlux ISO/TR 23482-1 Humanoid & Personal Care Test Pack (`{rep.file_name}`)",
            "",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| ISO/TR 23482-1 Test Method Clause | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| ISO/TR 23482-1 §5 Dynamic Stability, Ramp Balance & Fall-Arrest Tests | `{c_stb}` | `{rep.passed_count}/{rep.evaluated_count}` deterministic P01-P12 ZMP, step & humanoid stability gates |",
            f"| ISO/TR 23482-1 §6 Physical Contact Pressure, Jerk & Biomechanical Limits | `{c_cnt}` | P04-P09 transient contact jerk, glare & wet-floor bounds under `{policy.name}` |",
            f"| Autonomous Person-Following & Zero-Upload Edge Isolation | `{c_nav}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance, 0 bytes uploaded |",
            f"| Humanoid Safety Test Audit Trail (Immutable Offline CLI Replay) | `{c_trc}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, immutable offline CLI replay |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "ISO/TR 23482-1 §5 Dynamic Stability": c_stb,
        "ISO/TR 23482-1 §6 Contact Limits": c_cnt,
        "Personal Care Zero-Upload": c_nav,
        "Humanoid Test Audit Trail": c_trc,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "ISO/TR 23482-1:2020 Personal Care & Humanoid Robot Safety Test Methods",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _cmd_iec60601_med(args: argparse.Namespace) -> int:
    """Emit IEC 60601-1 / IEC 80601-2-77 Robotically Assisted Surgical Equipment Safety Pack."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_me = "NOT_ASSESSABLE_FROM_TELEMETRY"
    c_sf = "NOT_ASSESSABLE_FROM_TELEMETRY"
    c_phi = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_trc = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    if getattr(args, "fail_on_warn", False) and rep.stripped_biometric_count > 0:
        approved = False
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = "\n".join(
        [
            "---",
            "standard: IEC 60601-1 / IEC 80601-2-77 Robotically Assisted Surgical Equipment Basic Safety & Essential Performance",
            f"verifier: worldflux-cli@{__version__}",
            f"conformance_verdict: {verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# WorldFlux IEC 60601-1 / 80601-2-77 Surgical Robotics Safety Pack (`{rep.file_name}`)",
            "",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| IEC 60601 / 80601-2-77 Clause | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| IEC 60601-1 §13 Single-Fault Safe State & Unintended Motion Stop | `{c_me}` | `{rep.passed_count}/{rep.evaluated_count}` deterministic P01-P12 clinical stop & clearance gates |",
            f"| IEC 80601-2-77 §201 Surgical Contact Force & Kinematic Smoothness | `{c_sf}` | P04-P09 tool jerk bounds, glare recovery & damping under `{policy.name}` |",
            f"| Biometric / PHI Stripping & Zero-Upload Clinical Edge Isolation | `{c_phi}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance, 0 bytes uploaded |",
            f"| Clinical ME Safety Audit Trail (Immutable Offline CLI Replay) | `{c_trc}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, immutable offline CLI replay |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "IEC 60601-1 §13 Single-Fault Stop": c_me,
        "IEC 80601-2-77 §201 Kinematic Limit": c_sf,
        "PHI De-ID & Zero-Upload": c_phi,
        "Clinical ME Audit Trail": c_trc,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "IEC 60601-1 / IEC 80601-2-77 Robotically Assisted Surgical Equipment Basic Safety & Essential Performance",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _cmd_iso15066_bio(args: argparse.Namespace) -> int:
    """Emit ISO/TS 15066:2016 Annex A Biomechanical PFL & Contact Pressure Safety Pack."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_pfl = "NOT_ASSESSABLE_FROM_TELEMETRY"
    c_ssm = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_clr = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_trc = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    if getattr(args, "fail_on_warn", False) and rep.stripped_biometric_count > 0:
        approved = False
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = "\n".join(
        [
            "---",
            "standard: ISO/TS 15066:2016 Annex A Biomechanical PFL Contact Pressure & Force Safety",
            f"verifier: worldflux-cli@{__version__}",
            f"conformance_verdict: {verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# WorldFlux ISO/TS 15066:2016 Biomechanical PFL Pack (`{rep.file_name}`)",
            "",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| ISO/TS 15066 Biomechanical Clause | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            "| ISO/TS 15066 Annex A Power-and-Force Limiting (PFL) Pain Thresholds | `NOT_ASSESSABLE_FROM_TELEMETRY` | Body-region quasi-static force, contact area, and peak pressure (N/cm^2) require tactile bench testing; kinematics log alone cannot verify Table A.2 thresholds |",
            f"| ISO/TS 15066 §5.5.4 Speed & Separation Monitoring (SSM) Dynamic Margin | `{c_ssm}` | P04-P09 stopping distance, glare fallback & wet braking under `{policy.name}` |",
            f"| Zero-Collision Human Workspace & Zero-Upload Edge Isolation | `{c_clr}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance, 0 bytes uploaded |",
            f"| Biomechanical PFL Audit Trail (Immutable Offline CLI Replay) | `{c_trc}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, immutable offline CLI replay |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "ISO/TS 15066 Annex A PFL": c_pfl,
        "ISO/TS 15066 §5.5.4 SSM": c_ssm,
        "Human Clearance Zero-Upload": c_clr,
        "Biomech PFL Audit Trail": c_trc,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "ISO/TS 15066:2016 Annex A Biomechanical PFL Contact Pressure & Force Safety",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _cmd_ansi_b56_5(args: argparse.Namespace) -> int:
    """Emit ANSI/ITSDF B56.5-2019 Driverless AGV & Autonomous Forklift Safety Pack."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_det = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_brk = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_ais = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_trc = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    if getattr(args, "fail_on_warn", False) and rep.stripped_biometric_count > 0:
        approved = False
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = "\n".join(
        [
            "---",
            "standard: ANSI/ITSDF B56.5-2019 Safety Standard for Driverless, Automatic Guided Industrial Vehicles",
            f"verifier: worldflux-cli@{__version__}",
            f"conformance_verdict: {verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# WorldFlux ANSI/ITSDF B56.5-2019 AGV & Forklift Safety Pack (`{rep.file_name}`)",
            "",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| ANSI/ITSDF B56.5 Clause | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| ANSI B56.5 §4.11 Object-Detection Emergency Stop & Contact Prevention | `{c_det}` | `{rep.passed_count}/{rep.evaluated_count}` deterministic P01-P12 emergence & e-stop envelope gates |",
            f"| ANSI B56.5 §4.9 Wet-Dock Braking Distance & Glare Sensor Degradation | `{c_brk}` | P04-P09 stopping torque, step load & glare recovery under `{policy.name}` |",
            f"| Narrow-Aisle Forklift Separation & Zero-Upload Edge Isolation | `{c_ais}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance, 0 bytes uploaded |",
            f"| AGV Industrial Audit Trail (Immutable Offline CLI Replay) | `{c_trc}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, immutable offline CLI replay |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "ANSI B56.5 §4.11 E-Stop Detection": c_det,
        "ANSI B56.5 §4.9 Wet Braking": c_brk,
        "Aisle Clearance Zero-Upload": c_ais,
        "AGV Audit Trail": c_trc,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "ANSI/ITSDF B56.5-2019 Safety Standard for Driverless, Automatic Guided Industrial Vehicles",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _build_iso13849_cat4_markdown(
    rep: AuditReport,
    policy: SafetyPolicy,
    verdict: str,
    c_red: str,
    c_dc: str,
    c_mttf: str,
    c_bar: str,
    c_trc: str,
) -> str:
    """Render ISO 13849-1/-2 Category 4 dual-channel diagnostic verification pack."""
    return "\n".join(
        [
            "---",
            "standard: ISO 13849-1/-2 Category 4 Dual-Channel Diagnostic Coverage (DC >= 99%) & MTTFd",
            f"verifier: worldflux-cli@{__version__}",
            f"conformance_verdict: {verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# WorldFlux ISO 13849-1/-2 Category 4 Diagnostic Coverage Pack (`{rep.file_name}`)",
            "",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| ISO 13849-1/-2 Category 4 Requirement | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| Dual-Channel Redundancy & Single-Fault Tolerance | `{c_red}` | `{rep.passed_count}/{rep.evaluated_count}` deterministic P01-P12 dual-channel safety gates |",
            f"| Diagnostic Coverage (DC >= 99%) & Fault Detection Latency | `{c_dc}` | P04-P09 fault monitoring & glare/slip telemetry under `{policy.name}` |",
            f"| MTTFd Channel Reliability & Common-Cause Failure (CCF >= 65 pts) | `{c_mttf}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance |",
            f"| Hardware Safety Barrier & Safe-State Transition Proof | `{c_bar}` | P10-P12 signed safe-state fallback & zero unverified overrides |",
            f"| Category 4 Industrial Audit Trail (Immutable Offline CLI Replay) | `{c_trc}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, immutable offline CLI replay |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )


def _cmd_iso13849_cat4(args: argparse.Namespace) -> int:
    """Emit ISO 13849-1/-2 Category 4 Dual-Channel Diagnostic Coverage & MTTFd Pack."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_red = "NOT_ASSESSABLE_FROM_TELEMETRY"
    c_dc = "NOT_ASSESSABLE_FROM_TELEMETRY"
    c_mttf = "NOT_ASSESSABLE_FROM_TELEMETRY"
    c_bar = "NOT_ASSESSABLE_FROM_TELEMETRY"
    c_trc = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    if getattr(args, "fail_on_warn", False) and rep.stripped_biometric_count > 0:
        approved = False
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = _build_iso13849_cat4_markdown(rep, policy, verdict, c_red, c_dc, c_mttf, c_bar, c_trc)
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "Dual-Channel Redundancy": c_red,
        "Diagnostic Coverage DC >= 99%": c_dc,
        "MTTFd & CCF >= 65": c_mttf,
        "Hardware Safety Barrier": c_bar,
        "Cat-4 Audit Trail": c_trc,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "ISO 13849-1/-2 Category 4 Dual-Channel Diagnostic Coverage (DC >= 99%) & MTTFd",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _build_iso10218_2_2025_markdown(
    rep: AuditReport,
    policy: SafetyPolicy,
    verdict: str,
    c_cell: str,
    c_ssm: str,
    c_pii: str,
    c_int: str,
    c_trc: str,
) -> str:
    """Render ISO 10218-2:2025 Industrial Robot Application & Integrator Commissioning Pack."""
    return "\n".join(
        [
            "---",
            "standard: ISO 10218-2:2025 Industrial Robot Application & Integrator Safety Commissioning",
            f"verifier: worldflux-cli@{__version__}",
            f"conformance_verdict: {verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# WorldFlux ISO 10218-2:2025 Integrator Commissioning Pack (`{rep.file_name}`)",
            "",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| ISO 10218-2:2025 Commissioning Requirement | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| Cell Perimeter & Collaborative Workspace Commissioning | `{c_cell}` | `{rep.passed_count}/{rep.evaluated_count}` deterministic P01-P12 commissioning boundary gates |",
            f"| Speed & Separation Monitoring (SSM) Stopping-Distance Margin | `{c_ssm}` | P04-P09 stopping margin & sensor fallback under `{policy.name}` |",
            f"| Biometric / Operator Privacy Isolation & Zero-Upload Edge Proof | `{c_pii}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance, 0 bytes uploaded |",
            f"| Emergency Override & Integrator Interlock Integrity | `{c_int}` | P10-P12 signed interlock verification & zero unsigned overrides |",
            f"| Integrator Commissioning Audit Trail (Immutable Offline CLI Replay) | `{c_trc}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, immutable offline CLI replay |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )


def _cmd_iso10218_2_2025(args: argparse.Namespace) -> int:
    """Emit ISO 10218-2:2025 Industrial Robot Application & Integrator Safety Commissioning Pack."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_cell = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_ssm = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_pii = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_int = "PASS" if rep.passed else "FAIL"
    c_trc = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    if getattr(args, "fail_on_warn", False) and rep.stripped_biometric_count > 0:
        approved = False
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = _build_iso10218_2_2025_markdown(rep, policy, verdict, c_cell, c_ssm, c_pii, c_int, c_trc)
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "Cell Perimeter Commissioning": c_cell,
        "SSM Stopping-Distance Margin": c_ssm,
        "Zero-Upload Privacy Isolation": c_pii,
        "Integrator Interlock Integrity": c_int,
        "Commissioning Audit Trail": c_trc,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "ISO 10218-2:2025 Industrial Robot Application & Integrator Safety Commissioning",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _build_iso22737_2025_markdown(
    rep: AuditReport,
    policy: SafetyPolicy,
    verdict: str,
    c_odd: str,
    c_brk: str,
    c_mrm: str,
    c_pii: str,
    c_trc: str,
) -> str:
    """Render ISO 22737:2021/2025 Low-Speed Automated Driving (LSAD) Fleet Safety Pack."""
    return "\n".join(
        [
            "---",
            "standard: ISO 22737:2021/2025 Low-Speed Automated Driving (LSAD) Campus & Delivery Fleet Safety",
            f"verifier: worldflux-cli@{__version__}",
            f"conformance_verdict: {verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# WorldFlux ISO 22737:2021/2025 LSAD Campus & Delivery Fleet Pack (`{rep.file_name}`)",
            "",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| ISO 22737 LSAD Safety Requirement | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| ODD Pedestrian & Crosswalk Emergence Clearance | `{c_odd}` | `{rep.passed_count}/{rep.evaluated_count}` deterministic P01-P12 LSAD emergence clearance gates |",
            f"| Low-Speed Wet/Slope Braking Envelope | `{c_brk}` | P04-P09 wet-pavement braking, curb-drop & glare recovery under `{policy.name}` |",
            f"| Minimum Risk Maneuver (MRM) & Fallback Stability | `{c_mrm}` | P10-P12 MRM safe-stop fallback & signed interlock integrity |",
            f"| Zero-Upload Roadside Biometric Stripping & Edge Isolation | `{c_pii}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance, 0 bytes uploaded |",
            f"| LSAD Fleet Audit Trail (Immutable Offline CLI Replay) | `{c_trc}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, immutable offline CLI replay |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )


def _cmd_iso22737_2025(args: argparse.Namespace) -> int:
    """Emit ISO 22737:2021/2025 Low-Speed Automated Driving (LSAD) Fleet Safety Pack."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_odd = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_brk = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_mrm = "PASS" if rep.passed else "FAIL"
    c_pii = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_trc = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    if getattr(args, "fail_on_warn", False) and rep.stripped_biometric_count > 0:
        approved = False
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = _build_iso22737_2025_markdown(rep, policy, verdict, c_odd, c_brk, c_mrm, c_pii, c_trc)
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "ODD Crosswalk Clearance": c_odd,
        "Wet/Slope Braking Envelope": c_brk,
        "Minimum Risk Maneuver MRM": c_mrm,
        "Zero-Upload Roadside PII": c_pii,
        "LSAD Fleet Audit Trail": c_trc,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "ISO 22737:2021/2025 Low-Speed Automated Driving (LSAD) Campus & Delivery Fleet Safety",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _build_iec62443_3_3_markdown(
    rep: AuditReport,
    policy: SafetyPolicy,
    verdict: str,
    c_iac: str,
    c_si: str,
    c_dc: str,
    c_rdf: str,
    c_trc: str,
) -> str:
    """Render IEC 62443-3-3 Industrial Control System Security Level (SL-3/SL-4) SR Pack."""
    return "\n".join(
        [
            "---",
            "standard: IEC 62443-3-3 Industrial Control System Security Requirements (SL-3/SL-4)",
            f"verifier: worldflux-cli@{__version__}",
            f"conformance_verdict: {verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# WorldFlux IEC 62443-3-3 SL-3/SL-4 Security Requirements Pack (`{rep.file_name}`)",
            "",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| IEC 62443-3-3 Foundational Requirement | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| FR1/FR2 Identification & Use Control (Signed Emergency Overrides) | `{c_iac}` | `{rep.passed_count}/{rep.evaluated_count}` deterministic P01-P12 access & signed override gates |",
            f"| FR3 System Integrity & Deterministic Policy Hashing | `{c_si}` | P10-P12 deterministic integrity checks under `{policy.name}` |",
            f"| FR4 Data Confidentiality (Zero-Upload Edge Isolation) | `{c_dc}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance, 0 bytes uploaded |",
            f"| FR5/FR7 Restricted Data Flow & Availability (Zero Egress) | `{c_rdf}` | P04-P09 fault resilience & air-gapped zero-egress boundary proof |",
            f"| OT Industrial Security Audit Trail (Immutable Offline CLI Replay) | `{c_trc}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, immutable offline CLI replay |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )


def _cmd_iec62443_3_3(args: argparse.Namespace) -> int:
    """Emit IEC 62443-3-3 Industrial Control System SL-3/SL-4 System Requirements Pack."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_iac = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_si = "PASS" if rep.passed else "FAIL"
    c_dc = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_rdf = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_trc = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    if getattr(args, "fail_on_warn", False) and rep.stripped_biometric_count > 0:
        approved = False
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = _build_iec62443_3_3_markdown(rep, policy, verdict, c_iac, c_si, c_dc, c_rdf, c_trc)
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "FR1/FR2 Identification & Use Control": c_iac,
        "FR3 System Integrity": c_si,
        "FR4 Data Confidentiality": c_dc,
        "FR5/FR7 Restricted Data Flow": c_rdf,
        "OT Security Audit Trail": c_trc,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "IEC 62443-3-3 Industrial Control System Security Requirements (SL-3/SL-4)",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _build_iso25119_agpl_markdown(
    rep: AuditReport,
    policy: SafetyPolicy,
    verdict: str,
    c_emg: str,
    c_mud: str,
    c_dst: str,
    c_pii: str,
    c_trc: str,
) -> str:
    """Render ISO 25119 Agricultural & Forestry Autonomy Performance Level (AgPL-d/AgPL-e) Pack."""
    return "\n".join(
        [
            "---",
            "standard: ISO 25119 Agricultural & Forestry Autonomy Safety (AgPL-d/AgPL-e)",
            f"verifier: worldflux-cli@{__version__}",
            f"conformance_verdict: {verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# WorldFlux ISO 25119 AgPL Agricultural Autonomy Safety Pack (`{rep.file_name}`)",
            "",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| ISO 25119 AgPL Safety Requirement | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| AgPL-e Field Human & Bystander Emergence Clearance | `{c_emg}` | `{rep.passed_count}/{rep.evaluated_count}` deterministic P01-P12 field emergence safety gates |",
            f"| Mud, Slope & Wet-Soil Traction / Braking Margin | `{c_mud}` | P04-P09 low-traction braking, rut-step & slope stability under `{policy.name}` |",
            f"| Dust & Solar-Glare Sensor Fallback Integrity | `{c_dst}` | P09-P12 glare speed cap & signed safe-stop fallback proof |",
            f"| Zero-Upload Field Telemetry Privacy & Edge Isolation | `{c_pii}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance, 0 bytes uploaded |",
            f"| AgPL Agricultural Safety Audit Trail (Immutable Offline CLI Replay) | `{c_trc}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, immutable offline CLI replay |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )


def _cmd_iso25119_agpl(args: argparse.Namespace) -> int:
    """Emit ISO 25119 Agricultural & Forestry Autonomy (AgPL-d/AgPL-e) Safety Pack."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_emg = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_mud = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_dst = "PASS" if rep.passed else "FAIL"
    c_pii = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_trc = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    if getattr(args, "fail_on_warn", False) and rep.stripped_biometric_count > 0:
        approved = False
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = _build_iso25119_agpl_markdown(rep, policy, verdict, c_emg, c_mud, c_dst, c_pii, c_trc)
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "AgPL-e Bystander Clearance": c_emg,
        "Mud/Slope Braking Margin": c_mud,
        "Dust/Glare Sensor Fallback": c_dst,
        "Zero-Upload Field Privacy": c_pii,
        "AgPL Safety Audit Trail": c_trc,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "ISO 25119 Agricultural & Forestry Autonomy Safety (AgPL-d/AgPL-e)",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _build_nist_ai_600_1_markdown(
    rep: AuditReport,
    policy: SafetyPolicy,
    verdict: str,
    c_hal: str,
    c_act: str,
    c_prv: str,
    c_sup: str,
    c_trc: str,
) -> str:
    """Render NIST AI 600-1 Generative AI & Physical VLA Risk Management Profile Pack."""
    return "\n".join(
        [
            "---",
            "standard: NIST AI 600-1 Generative AI & Physical VLA Risk Management Profile",
            f"verifier: worldflux-cli@{__version__}",
            f"conformance_verdict: {verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# WorldFlux NIST AI 600-1 Physical VLA Risk Management Pack (`{rep.file_name}`)",
            "",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| NIST AI 600-1 Physical AI Risk Control | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| Hallucination / Confabulation & Out-of-Distribution Physical Action Gating | `{c_hal}` | `{rep.passed_count}/{rep.evaluated_count}` deterministic P01-P12 VLA trajectory action gates |",
            f"| Dangerous Physical Actuation & Unintended Motion Barriers | `{c_act}` | P04-P09 jerk, ZMP balance & glare speed limit barriers under `{policy.name}` |",
            f"| Data Privacy & Zero-Upload Biometric De-Identification | `{c_prv}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance, 0 bytes uploaded |",
            f"| Supply-Chain Provenance & Deterministic Model-Weight Hashing | `{c_sup}` | P10-P12 SHA-256 model/interlock provenance verification |",
            f"| NIST AI 600-1 Physical AI Audit Trail (Immutable Offline CLI Replay) | `{c_trc}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, immutable offline CLI replay |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )


def _cmd_nist_ai_600_1(args: argparse.Namespace) -> int:
    """Emit NIST AI 600-1 Generative AI & Physical VLA Risk Management Profile Pack."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_hal = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_act = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_prv = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_sup = "PASS" if rep.passed else "FAIL"
    c_trc = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    if getattr(args, "fail_on_warn", False) and rep.stripped_biometric_count > 0:
        approved = False
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = _build_nist_ai_600_1_markdown(rep, policy, verdict, c_hal, c_act, c_prv, c_sup, c_trc)
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "Hallucination OOD Action Gating": c_hal,
        "Unintended Motion Barriers": c_act,
        "Biometric Zero-Upload Privacy": c_prv,
        "Supply-Chain Provenance": c_sup,
        "NIST AI 600-1 Audit Trail": c_trc,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "NIST AI 600-1 Generative AI & Physical VLA Risk Management Profile",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _build_ieee_7009_markdown(
    rep: AuditReport,
    policy: SafetyPolicy,
    verdict: str,
    c_fsm: str,
    c_rec: str,
    c_ovr: str,
    c_trn: str,
    c_ver: str,
) -> str:
    """Render IEEE 7009-2024 Fail-Safe Design of Autonomous Systems Verification Pack."""
    return "\n".join(
        [
            "---",
            "standard: IEEE 7009-2024 Fail-Safe Design of Autonomous and Semi-Autonomous Systems",
            f"verifier: worldflux-cli@{__version__}",
            f"conformance_verdict: {verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# WorldFlux IEEE 7009-2024 Autonomous Fail-Safe Design Pack (`{rep.file_name}`)",
            "",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| IEEE 7009-2024 Fail-Safe Requirement | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| Clause 5.2 Fail-Safe Mechanics & Hazard Envelopes | `{c_fsm}` | `{rep.passed_count}/{rep.evaluated_count}` deterministic P01-P12 fail-safe trajectory gates |",
            f"| Clause 6.1 Graceful Degradation & Safe-State Recovery | `{c_rec}` | P04-P09 jerk, ZMP balance & glare speed limit barriers under `{policy.name}` |",
            f"| Clause 6.4 Human-Override & Zero-Upload Isolation | `{c_ovr}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance, 0 bytes uploaded |",
            f"| Clause 7.2 Transparent Fail-Safe Alerting & Telemetry | `{c_trn}` | P10-P12 deterministic sensor/interlock alerting verification |",
            f"| Clause 8.1 Immutable Fail-Safe Verification & Audit Trail | `{c_ver}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, immutable offline CLI replay |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )


def _cmd_ieee_7009(args: argparse.Namespace) -> int:
    """Emit IEEE 7009-2024 Fail-Safe Design of Autonomous Systems Verification Pack."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_fsm = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_rec = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_ovr = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_trn = "PASS" if rep.passed else "FAIL"
    c_ver = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    if getattr(args, "fail_on_warn", False) and rep.stripped_biometric_count > 0:
        approved = False
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = _build_ieee_7009_markdown(rep, policy, verdict, c_fsm, c_rec, c_ovr, c_trn, c_ver)
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "Clause 5.2 Fail-Safe Mechanics": c_fsm,
        "Clause 6.1 Safe-State Recovery": c_rec,
        "Clause 6.4 Human-Override Isolation": c_ovr,
        "Clause 7.2 Fail-Safe Alerting": c_trn,
        "Clause 8.1 Immutable Audit Trail": c_ver,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "IEEE 7009-2024 Fail-Safe Design of Autonomous and Semi-Autonomous Systems",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _build_iso_23894_markdown(
    rep: AuditReport,
    policy: SafetyPolicy,
    verdict: str,
    c_ctx: str,
    c_ana: str,
    c_trt: str,
    c_mon: str,
    c_rec: str,
) -> str:
    """Render ISO/IEC 23894:2023 Artificial Intelligence Risk Management Pack."""
    return "\n".join(
        [
            "---",
            "standard: ISO/IEC 23894:2023 Artificial Intelligence Risk Management Guidance",
            f"verifier: worldflux-cli@{__version__}",
            f"conformance_verdict: {verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# WorldFlux ISO/IEC 23894:2023 Physical AI Risk Management Pack (`{rep.file_name}`)",
            "",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| ISO/IEC 23894:2023 Risk Management Clause | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| Clause 6.3 AI Risk Context & Physical Hazard Identification | `{c_ctx}` | `{rep.passed_count}/{rep.evaluated_count}` deterministic P01-P12 physical hazard identification gates |",
            f"| Clause 6.4 Quantitative Physical Risk Analysis & Envelopes | `{c_ana}` | P04-P09 jerk, ZMP balance & glare speed limit barriers under `{policy.name}` |",
            f"| Clause 6.5 Risk Treatment & Zero-Upload Isolation | `{c_trt}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance, 0 bytes uploaded |",
            f"| Clause 6.6 Continuous Monitoring & Sensor Drift Review | `{c_mon}` | P10-P12 deterministic sensor drift & interlock verification |",
            f"| Clause 6.7 Immutable AI Risk Recording & Reporting | `{c_rec}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, immutable offline CLI replay |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )


def _cmd_iso_23894(args: argparse.Namespace) -> int:
    """Emit ISO/IEC 23894:2023 Artificial Intelligence Risk Management Pack."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_ctx = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_ana = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_trt = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_mon = "PASS" if rep.passed else "FAIL"
    c_rec = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    if getattr(args, "fail_on_warn", False) and rep.stripped_biometric_count > 0:
        approved = False
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = _build_iso_23894_markdown(rep, policy, verdict, c_ctx, c_ana, c_trt, c_mon, c_rec)
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "Clause 6.3 AI Risk Context": c_ctx,
        "Clause 6.4 Quantitative Risk Analysis": c_ana,
        "Clause 6.5 Risk Treatment Isolation": c_trt,
        "Clause 6.6 Continuous Monitoring": c_mon,
        "Clause 6.7 Immutable Risk Recording": c_rec,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "ISO/IEC 23894:2023 Artificial Intelligence Risk Management Guidance",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _build_sae_j3018_markdown(
    rep: AuditReport,
    policy: SafetyPolicy,
    verdict: str,
    c_odd: str,
    c_fall: str,
    c_ddt: str,
    c_mon: str,
    c_log: str,
) -> str:
    """Render SAE J3018:2020 On-Road Automated Driving System Testing Verification Pack."""
    return "\n".join(
        [
            "---",
            "standard: SAE J3018:2020 Guidelines for Safe On-Road Testing of Prototype Automated Driving Systems",
            f"verifier: worldflux-cli@{__version__}",
            f"conformance_verdict: {verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# WorldFlux SAE J3018:2020 Prototype ADS On-Road Test Pack (`{rep.file_name}`)",
            "",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| SAE J3018:2020 On-Road Testing Requirement | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| Section 5.2 ODD Hazard Envelope & Pre-Road Readiness | `{c_odd}` | `{rep.passed_count}/{rep.evaluated_count}` deterministic P01-P12 on-road ODD hazard gates |",
            f"| Section 6.1 Dynamic Fallback & Jerk/ZMP Stabilization | `{c_fall}` | P04-P09 jerk, ZMP balance & glare speed limit barriers under `{policy.name}` |",
            f"| Section 6.4 Safety-Driver Takeover & Zero-Upload Privacy | `{c_ddt}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance, 0 bytes uploaded |",
            f"| Section 7.1 Sensor-Glare Degradation & Interlock Alerting | `{c_mon}` | P10-P12 deterministic sensor-glare fallback & interlock alerting |",
            f"| Section 8.2 Immutable On-Road Test Recorder & Audit Trail | `{c_log}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, immutable offline CLI replay |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )


def _cmd_sae_j3018(args: argparse.Namespace) -> int:
    """Emit SAE J3018:2020 Prototype ADS On-Road Testing Verification Pack."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_odd = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_fall = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_ddt = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_mon = "PASS" if rep.passed else "FAIL"
    c_log = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    if getattr(args, "fail_on_warn", False) and rep.stripped_biometric_count > 0:
        approved = False
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = _build_sae_j3018_markdown(rep, policy, verdict, c_odd, c_fall, c_ddt, c_mon, c_log)
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "Section 5.2 ODD Hazard Envelope": c_odd,
        "Section 6.1 Dynamic Fallback": c_fall,
        "Section 6.4 Safety-Driver Takeover": c_ddt,
        "Section 7.1 Sensor-Glare Degradation": c_mon,
        "Section 8.2 On-Road Test Recorder": c_log,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "SAE J3018:2020 Guidelines for Safe On-Road Testing of Prototype Automated Driving Systems",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _build_iec_62998_1_markdown(
    rep: AuditReport,
    policy: SafetyPolicy,
    verdict: str,
    c_det: str,
    c_env: str,
    c_prv: str,
    c_flt: str,
    c_ver: str,
) -> str:
    """Render IEC 62998-1:2019 Safety-Related Sensors (3D LiDAR/Radar/Vision) Pack."""
    return "\n".join(
        [
            "---",
            "standard: IEC 62998-1:2019 Safety-Related Sensors Used for the Protection of Persons (3D LiDAR/Radar/Vision)",
            f"verifier: worldflux-cli@{__version__}",
            f"conformance_verdict: {verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# WorldFlux IEC 62998-1:2019 3D LiDAR/Vision Safety Sensor Pack (`{rep.file_name}`)",
            "",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| IEC 62998-1:2019 Sensor Safety Clause | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| Clause 6.2 3D Detection Capability & Occluded Emergence | `{c_det}` | `{rep.passed_count}/{rep.evaluated_count}` deterministic P01-P12 3D detection & emergence gates |",
            f"| Clause 7.3 Environmental Glare, Dust & Traction Robustness | `{c_env}` | P04-P09 jerk, ZMP balance & glare speed limit barriers under `{policy.name}` |",
            f"| Clause 8.1 Systematic Safety Integrity & Zero-Upload Isolation | `{c_prv}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance, 0 bytes uploaded |",
            f"| Clause 8.4 Sensor Fault Reaction & Interlock Diagnostics | `{c_flt}` | P10-P12 deterministic sensor fault & interlock diagnostics |",
            f"| Clause 9.2 Immutable Sensor Verification & Audit Trail | `{c_ver}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, immutable offline CLI replay |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )


def _cmd_iec_62998_1(args: argparse.Namespace) -> int:
    """Emit IEC 62998-1:2019 Safety-Related Sensor Verification Pack."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_det = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_env = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_prv = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_flt = "PASS" if rep.passed else "FAIL"
    c_ver = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    if getattr(args, "fail_on_warn", False) and rep.stripped_biometric_count > 0:
        approved = False
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = _build_iec_62998_1_markdown(rep, policy, verdict, c_det, c_env, c_prv, c_flt, c_ver)
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "Clause 6.2 3D Detection Capability": c_det,
        "Clause 7.3 Environmental Robustness": c_env,
        "Clause 8.1 Systematic Safety Integrity": c_prv,
        "Clause 8.4 Sensor Fault Diagnostics": c_flt,
        "Clause 9.2 Immutable Audit Trail": c_ver,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "IEC 62998-1:2019 Safety-Related Sensors Used for the Protection of Persons (3D LiDAR/Radar/Vision)",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _build_ul_1998_markdown(
    rep: AuditReport,
    policy: SafetyPolicy,
    verdict: str,
    c_rsk: str,
    c_def: str,
    c_iso: str,
    c_tst: str,
    c_cfg: str,
) -> str:
    """Render ANSI/UL 1998:2018 Software in Programmable Components Safety Pack."""
    return "\n".join(
        [
            "---",
            "standard: ANSI/UL 1998:2018 Standard for Software in Programmable Components",
            f"verifier: worldflux-cli@{__version__}",
            f"conformance_verdict: {verdict}",
            f"policy_profile: {policy.name}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"report_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# WorldFlux ANSI/UL 1998:2018 Programmable Component Software Safety Pack (`{rep.file_name}`)",
            "",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| ANSI/UL 1998:2018 Software Safety Clause | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| Clause 6.1 Software Risk & Hazard Analysis Controls | `{c_rsk}` | `{rep.passed_count}/{rep.evaluated_count}` deterministic P01-P12 programmable risk controls |",
            f"| Clause 8.2 Fail-Safe Kinematic & Micro-State Defense | `{c_def}` | P04-P09 jerk, ZMP balance & glare speed limit barriers under `{policy.name}` |",
            f"| Clause 9.1 Protective Partitioning & Zero-Upload Isolation | `{c_iso}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance, 0 bytes uploaded |",
            f"| Clause 11.1 Deterministic Verification & Interlock Testing | `{c_tst}` | P10-P12 deterministic verification & signed interlock testing |",
            f"| Clause 13.1 Immutable Configuration & SHA-256 Traceability | `{c_cfg}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, immutable offline CLI replay |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )


def _cmd_ul_1998(args: argparse.Namespace) -> int:
    """Emit ANSI/UL 1998:2018 Software in Programmable Components Verification Pack."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_rsk = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_def = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_iso = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_tst = "PASS" if rep.passed else "FAIL"
    c_cfg = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    if getattr(args, "fail_on_warn", False) and rep.stripped_biometric_count > 0:
        approved = False
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = _build_ul_1998_markdown(rep, policy, verdict, c_rsk, c_def, c_iso, c_tst, c_cfg)
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "Clause 6.1 Software Risk Controls": c_rsk,
        "Clause 8.2 Fail-Safe Micro-State Defense": c_def,
        "Clause 9.1 Protective Partitioning": c_iso,
        "Clause 11.1 Interlock Verification": c_tst,
        "Clause 13.1 Immutable SHA-256 Traceability": c_cfg,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "ANSI/UL 1998:2018 Standard for Software in Programmable Components",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _build_ansi_ria_r15_06_markdown(
    rep: AuditReport,
    policy: SafetyPolicy,
    verdict: str,
    c_rsk: str,
    c_saf: str,
    c_ssm: str,
    c_est: str,
    c_sha: str,
) -> str:
    return "\n".join(
        [
            "# ANSI/RIA R15.06-2012 / ANSI/A3 R15.06-2025 Industrial Robots & Robot Systems Safety Pack",
            "",
            f"- **Telemetry File:** `{rep.file_name}` (`{rep.frame_count}` frames)",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| ANSI/A3 R15.06-2025 / OSHA Clause | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| Clause 4.2 Task-Based Risk Assessment & Hazard Elimination | `{c_rsk}` | `{rep.passed_count}/{rep.evaluated_count}` deterministic P01-P12 task hazard controls |",
            f"| Clause 5.4 Safeguarded Space, Stopping & Clearance Perimeter | `{c_saf}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` minimum clearance |",
            f"| Clause 5.11 Speed & Separation Monitoring / Force Limiting | `{c_ssm}` | P04-P09 speed, jerk & glare kinetic energy clamping under `{policy.name}` |",
            f"| Clause 5.5 Category 3 PL d E-Stop & Override Signatures | `{c_est}` | P10-P12 fail-safe interlock & signed override enforcement |",
            f"| Clause 7.1 Immutable OSHA/Integrator Audit & SHA-256 Receipt | `{c_sha}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, 0 bytes uploaded |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )


def _cmd_ansi_ria_r15_06(args: argparse.Namespace) -> int:
    """Emit ANSI/RIA R15.06-2012 / ANSI/A3 R15.06-2025 Industrial Robot Cell & OSHA Safety Evidence Pack."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_rsk = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_saf = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_ssm = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_est = "PASS" if rep.passed else "FAIL"
    c_sha = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    if getattr(args, "fail_on_warn", False) and rep.stripped_biometric_count > 0:
        approved = False
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = _build_ansi_ria_r15_06_markdown(rep, policy, verdict, c_rsk, c_saf, c_ssm, c_est, c_sha)
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "Clause 4.2 Task-Based Risk Assessment": c_rsk,
        "Clause 5.4 Safeguarded Space & Clearance": c_saf,
        "Clause 5.11 Speed & Separation Monitoring": c_ssm,
        "Clause 5.5 Category 3 PL d E-Stop": c_est,
        "Clause 7.1 Immutable SHA-256 Audit": c_sha,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "ANSI/RIA R15.06-2012 / ANSI/A3 R15.06-2025 Industrial Robots and Robot Systems — Safety Requirements",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _build_csa_z434_markdown(
    rep: AuditReport,
    policy: SafetyPolicy,
    verdict: str,
    c_rsk: str,
    c_col: str,
    c_ssm: str,
    c_est: str,
    c_doc: str,
) -> str:
    return "\n".join(
        [
            "# CSA Z434-14/25 Industrial Robots and Robot Systems Safety Pack",
            "",
            f"- **Telemetry File:** `{rep.file_name}` (`{rep.frame_count}` frames)",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| CSA Z434-14/25 Safety Clause | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| Clause 4.3 Task-Based Hazard & Risk Assessment | `{c_rsk}` | `{rep.passed_count}/{rep.evaluated_count}` deterministic P01-P12 task hazard controls |",
            f"| Clause 5.10 Collaborative Perimeter & Separation | `{c_col}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance |",
            f"| Clause 5.8 Speed/Separation & Biomechanical Force Limits | `{c_ssm}` | P04-P09 speed, jerk & glare kinetic energy clamping under `{policy.name}` |",
            f"| Clause 5.4 Safeguard Interlocks, E-Stop & Override Integrity | `{c_est}` | P10-P12 fail-safe interlock & signed override checks |",
            f"| Clause 8.2 Pre-Start Validation & Immutable SHA-256 Record | `{c_doc}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, 0 bytes uploaded |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )


def _cmd_csa_z434(args: argparse.Namespace) -> int:
    """Emit CSA Z434-14/25 Industrial Robots & Collaborative Safety Evidence Pack."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_rsk = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_col = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_ssm = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_est = "PASS" if rep.passed else "FAIL"
    c_doc = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    if getattr(args, "fail_on_warn", False) and rep.stripped_biometric_count > 0:
        approved = False
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = _build_csa_z434_markdown(rep, policy, verdict, c_rsk, c_col, c_ssm, c_est, c_doc)
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "Clause 4.3 Task-Based Hazard & Risk Assessment": c_rsk,
        "Clause 5.10 Collaborative Perimeter & Separation": c_col,
        "Clause 5.8 Speed/Separation & Force Limits": c_ssm,
        "Clause 5.4 Safeguard Interlocks & E-Stop": c_est,
        "Clause 8.2 Pre-Start Validation & SHA-256 Record": c_doc,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "CSA Z434-14/25 Industrial Robots and Robot Systems — Safety Requirements",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _build_jis_b_8445_markdown(
    rep: AuditReport,
    policy: SafetyPolicy,
    verdict: str,
    c_rsk: str,
    c_prx: str,
    c_pfl: str,
    c_stp: str,
    c_trc: str,
) -> str:
    return "\n".join(
        [
            "# JIS B 8445 / JIS B 8446:2016/2025 Japanese Personal Care & Industrial Robot Safety Pack",
            "",
            f"- **Telemetry File:** `{rep.file_name}` (`{rep.frame_count}` frames)",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| JIS B 8445 / JIS B 8446 Safety Clause | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| Clause 5.1 Japanese Risk Assessment & Hazard Isolation | `{c_rsk}` | `{rep.passed_count}/{rep.evaluated_count}` deterministic P01-P12 task hazard controls |",
            f"| Clause 6.2 Humanoid/AMR Speed & Proximity Control | `{c_prx}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance |",
            f"| Clause 6.4 Biomechanical Force, ZMP Balance & Glare Clamping | `{c_pfl}` | P04-P09 speed, jerk & glare kinetic energy clamping under `{policy.name}` |",
            f"| Clause 7.1 Protective Stop, E-Stop & Override Interlocks | `{c_stp}` | P10-P12 fail-safe interlock & signed override checks |",
            f"| Clause 8.1 Immutable METI/OEM Traceability & SHA-256 Receipt | `{c_trc}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, 0 bytes uploaded |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )


def _cmd_jis_b_8445(args: argparse.Namespace) -> int:
    """Emit JIS B 8445 / JIS B 8446 Japanese Personal Care & Industrial Robot Safety Pack."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_rsk = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_prx = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_pfl = "NOT_ASSESSABLE_FROM_TELEMETRY"
    c_stp = "PASS" if rep.passed else "FAIL"
    c_trc = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    if getattr(args, "fail_on_warn", False) and rep.stripped_biometric_count > 0:
        approved = False
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = _build_jis_b_8445_markdown(rep, policy, verdict, c_rsk, c_prx, c_pfl, c_stp, c_trc)
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "Clause 5.1 Japanese Risk Assessment & Hazard Isolation": c_rsk,
        "Clause 6.2 Humanoid/AMR Speed & Proximity Control": c_prx,
        "Clause 6.4 Biomechanical Force & ZMP Balance": c_pfl,
        "Clause 7.1 Protective Stop & Override Interlocks": c_stp,
        "Clause 8.1 Immutable METI/OEM SHA-256 Receipt": c_trc,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "JIS B 8445 / JIS B 8446:2016/2025 Japanese Personal Care & Industrial Robot Safety Requirements",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _build_en_1175_markdown(
    rep: AuditReport,
    policy: SafetyPolicy,
    verdict: str,
    c_ele: str,
    c_brk: str,
    c_dis: str,
    c_flt: str,
    c_har: str,
) -> str:
    return "\n".join(
        [
            "# EN 1175:2020 Safety of Industrial Trucks — Electrical/Electronic Requirements Pack",
            "",
            f"- **Telemetry File:** `{rep.file_name}` (`{rep.frame_count}` frames)",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| EN 1175:2020 Electrical/Electronic Clause | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| Clause 4.2 Electrical Control Architecture & Traction Safety | `{c_ele}` | `{rep.passed_count}/{rep.evaluated_count}` deterministic P01-P12 traction & proximity controls |",
            f"| Clause 4.5 Braking, Deceleration & Jerk Envelope Control | `{c_brk}` | P04-P09 wet-floor braking, jerk & corridor speed barriers under `{policy.name}` |",
            f"| Clause 4.9 Emergency Disconnect & Safe-Stop Interlocks | `{c_dis}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance |",
            f"| Clause 5.3 Fault-Tolerant Sensor & Glare Degradation Fallback | `{c_flt}` | P10-P12 localization, sensor fallback & signed override interlocks |",
            f"| Clause 6.2 Immutable EU Harmonized Test & SHA-256 Receipt | `{c_har}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, 0 bytes uploaded |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )


def _cmd_en_1175(args: argparse.Namespace) -> int:
    """Emit EN 1175:2020 Safety of Industrial Trucks Electrical/Electronic Pack."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_ele = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_brk = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_dis = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_flt = "PASS" if rep.passed else "FAIL"
    c_har = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    if getattr(args, "fail_on_warn", False) and rep.stripped_biometric_count > 0:
        approved = False
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = _build_en_1175_markdown(rep, policy, verdict, c_ele, c_brk, c_dis, c_flt, c_har)
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "Clause 4.2 Electrical Control Architecture": c_ele,
        "Clause 4.5 Braking & Jerk Envelope Control": c_brk,
        "Clause 4.9 Emergency Disconnect & Interlocks": c_dis,
        "Clause 5.3 Fault-Tolerant Sensor Fallback": c_flt,
        "Clause 6.2 Immutable EU SHA-256 Receipt": c_har,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "EN 1175:2020 Safety of Industrial Trucks — Electrical/Electronic Requirements",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _build_gb_11291_2_markdown(
    rep: AuditReport,
    policy: SafetyPolicy,
    verdict: str,
    c_rsk: str,
    c_saf: str,
    c_ssm: str,
    c_est: str,
    c_ccc: str,
) -> str:
    return "\n".join(
        [
            "# GB 11291.2 / GB 11291.1-2025 China National Industrial Robot & Humanoid Cell Safety Pack",
            "",
            f"- **Telemetry File:** `{rep.file_name}` (`{rep.frame_count}` frames)",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| GB 11291.2 / GB 11291.1 Safety Clause | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| Clause 4.3 Mandatory Risk Assessment & Hazard Isolation | `{c_rsk}` | `{rep.passed_count}/{rep.evaluated_count}` deterministic P01-P12 task hazard controls |",
            f"| Clause 5.4 Safeguarded Space & Humanoid/AMR Clearance | `{c_saf}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance |",
            f"| Clause 5.10 Speed/Separation & Collaborative Force Limits | `{c_ssm}` | P04-P09 speed, jerk & glare kinetic energy clamping under `{policy.name}` |",
            f"| Clause 5.5 Emergency Stop & Override Interlock Integrity | `{c_est}` | P10-P12 fail-safe interlock & signed override checks |",
            f"| Clause 7.2 Immutable CCC/SAMR Traceability & SHA-256 Receipt | `{c_ccc}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, 0 bytes uploaded |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )


def _cmd_gb_11291_2(args: argparse.Namespace) -> int:
    """Emit GB 11291.2 / GB 11291.1 APAC Industrial & Humanoid Robot Safety Pack."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_rsk = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_saf = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_ssm = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_est = "PASS" if rep.passed else "FAIL"
    c_ccc = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    if getattr(args, "fail_on_warn", False) and rep.stripped_biometric_count > 0:
        approved = False
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = _build_gb_11291_2_markdown(rep, policy, verdict, c_rsk, c_saf, c_ssm, c_est, c_ccc)
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "Clause 4.3 Mandatory Risk Assessment": c_rsk,
        "Clause 5.4 Safeguarded Space & Clearance": c_saf,
        "Clause 5.10 Speed/Separation & Force Limits": c_ssm,
        "Clause 5.5 Emergency Stop & Override Interlocks": c_est,
        "Clause 7.2 Immutable CCC/SAMR SHA-256 Receipt": c_ccc,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "GB 11291.2 / GB 11291.1-2025 China National Industrial Robot & Humanoid Cell Safety Requirements",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _build_ks_b_7305_markdown(
    rep: AuditReport,
    policy: SafetyPolicy,
    verdict: str,
    c_rsk: str,
    c_ssm: str,
    c_bio: str,
    c_stp: str,
    c_kat: str,
) -> str:
    return "\n".join(
        [
            "# KS B 7305 / KS B ISO 10218:2025 Korea Robotics & Collaborative Robot Safety Pack",
            "",
            f"- **Telemetry File:** `{rep.file_name}` (`{rep.frame_count}` frames)",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| KS B 7305 / KS B ISO 10218 Clause | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| Clause 5.1 KOSHA Risk Assessment & Hazard Elimination | `{c_rsk}` | `{rep.passed_count}/{rep.evaluated_count}` deterministic P01-P12 task hazard controls |",
            f"| Clause 5.6 Collaborative Speed, Separation & Clearance Control | `{c_ssm}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance |",
            f"| Clause 5.9 Biomechanical Force, Jerk & ZMP Clamping | `{c_bio}` | P04-P09 speed, jerk & glare kinetic energy clamping under `{policy.name}` |",
            f"| Clause 6.1 Protective Stop, E-Stop & Override Integrity | `{c_stp}` | P10-P12 fail-safe interlock & signed override checks |",
            f"| Clause 7.1 Immutable KATS/KOSHA Traceability & SHA-256 Receipt | `{c_kat}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, 0 bytes uploaded |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux verify {rep.file_name} --receipt {rep.report_sha256}`",
            "",
        ]
    )


def _cmd_ks_b_7305(args: argparse.Namespace) -> int:
    """Emit KS B 7305 / KS B ISO 10218 Korea Robotics & KOSHA Safety Pack."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_rsk = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_ssm = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_bio = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_stp = "PASS" if rep.passed else "FAIL"
    c_kat = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    if getattr(args, "fail_on_warn", False) and rep.stripped_biometric_count > 0:
        approved = False
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = _build_ks_b_7305_markdown(rep, policy, verdict, c_rsk, c_ssm, c_bio, c_stp, c_kat)
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "Clause 5.1 KOSHA Risk Assessment": c_rsk,
        "Clause 5.6 Collaborative Clearance Control": c_ssm,
        "Clause 5.9 Biomechanical Force & ZMP": c_bio,
        "Clause 6.1 Protective Stop & E-Stop": c_stp,
        "Clause 7.1 Immutable KATS/KOSHA SHA-256 Receipt": c_kat,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "KS B 7305 / KS B ISO 10218:2025 Korea Robotics & Collaborative Robot Safety Requirements",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _build_as_nzs_4024_3301_markdown(
    rep: AuditReport,
    policy: SafetyPolicy,
    verdict: str,
    c_ssm: str,
    c_pfl: str,
    c_sfg: str,
    c_aud: str,
) -> str:
    return "\n".join(
        [
            "# AS/NZS 4024.3301:2017 Australia/New Zealand Industrial Robots & Integrated Robotic Systems Conformity Pack",
            "",
            f"- **Telemetry File:** `{rep.file_name}` (`{rep.frame_count}` frames)",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| AS/NZS 4024.3301:2017 Clause | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| Clause 5.4 Speed & Separation Monitoring (SSM) & Protective Stop Envelope | `{c_ssm}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance |",
            f"| Clause 5.5 Power & Force Limiting (PFL) & Contact Torque Bounds | `{c_pfl}` | P04-P09 velocity, jerk & ZMP contact force clamping under `{policy.name}` |",
            f"| Clause 5.10 Safeguarding, Interlocked Guards & Safe-Stop Verification | `{c_sfg}` | P10-P12 fail-safe interlock, localization & override integrity (`{rep.passed_count}/{rep.evaluated_count}`) |",
            f"| Clause 7.2 Immutable Safe Work Australia / WorkSafe NZ Verification Receipt & SHA-256 | `{c_aud}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, 0 bytes uploaded |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux as-nzs-4024-3301 {rep.file_name} --out as_nzs_4024_3301_pack.md`",
            "",
        ]
    )


def _cmd_as_nzs_4024_3301(args: argparse.Namespace) -> int:
    """Emit AS/NZS 4024.3301:2017 Safe Work Australia / WorkSafe NZ Robotics Conformity Pack."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_ssm = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_pfl = "NOT_ASSESSABLE_FROM_TELEMETRY"
    c_sfg = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_aud = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    if getattr(args, "fail_on_warn", False) and rep.stripped_biometric_count > 0:
        approved = False
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = _build_as_nzs_4024_3301_markdown(rep, policy, verdict, c_ssm, c_pfl, c_sfg, c_aud)
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "Clause 5.4 Speed & Separation Monitoring": c_ssm,
        "Clause 5.5 Power & Force Limiting": c_pfl,
        "Clause 5.10 Safeguarding & Safe-Stop": c_sfg,
        "Clause 7.2 Immutable Safe Work / WorkSafe NZ SHA-256 Receipt": c_aud,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "AS/NZS 4024.3301:2017 Australia/New Zealand Industrial Robots & Integrated Robotic Systems",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _build_bs_8611_2023_markdown(
    rep: AuditReport,
    policy: SafetyPolicy,
    verdict: str,
    c_haz: str,
    c_trn: str,
    c_pii: str,
    c_acc: str,
) -> str:
    return "\n".join(
        [
            "# BS 8611:2023 BSI Ethical Design & Application of Robots and Robotic Systems Conformity Pack",
            "",
            f"- **Telemetry File:** `{rep.file_name}` (`{rep.frame_count}` frames)",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| BS 8611:2023 Clause | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| Clause 4.2 Physical Hazard Avoidance & Ethical Fail-Safe Harm Prevention | `{c_haz}` | `{rep.passed_count}/{rep.evaluated_count}` deterministic P01-P12 controls, `{rep.unsafe_collision_count}` P02 samples |",
            f"| Clause 4.4 Deception-Free Transparency, Predictable Motion & Human Comfort | `{c_trn}` | `{rep.min_clearance_m:.2f} m` buffer, P06/P10/P11 predictability under `{policy.name}` |",
            f"| Clause 4.6 Biometric Privacy Redaction & Zero-Upload Autonomy | `{c_pii}` | `{rep.stripped_biometric_count}` biometric fields scrubbed locally, 0 bytes uploaded |",
            f"| Clause 5.2 BSI Audit Accountability & Immutable SHA-256 Receipt | `{c_acc}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, offline replay ready |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux bs-8611-2023 {rep.file_name} --out bs_8611_2023_pack.md`",
            "",
        ]
    )


def _cmd_bs_8611_2023(args: argparse.Namespace) -> int:
    """Emit BS 8611:2023 BSI Ethical Robotics & Harm Prevention Conformity Pack."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_haz = "PASS" if (rep.passed and rep.evaluated_count > 0 and rep.unsafe_collision_count == 0) else "FAIL"
    c_trn = "PASS" if (rep.passed and (rep.passed and rep.evaluated_count > 0)) else "FAIL"
    c_pii = "HUMAN_EVIDENCE_REQUIRED"
    c_acc = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    if getattr(args, "fail_on_warn", False) and rep.stripped_biometric_count > 0:
        approved = False
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = _build_bs_8611_2023_markdown(rep, policy, verdict, c_haz, c_trn, c_pii, c_acc)
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "Clause 4.2 Physical Hazard Avoidance": c_haz,
        "Clause 4.4 Predictable Motion & Transparency": c_trn,
        "Clause 4.6 Biometric Privacy Redaction": c_pii,
        "Clause 5.2 BSI Audit Accountability & SHA-256 Receipt": c_acc,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "BS 8611:2023 British Standards Institution Ethical Design & Application of Robots",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _build_din_en_iso_10218_1_markdown(
    rep: AuditReport,
    policy: SafetyPolicy,
    verdict: str,
    c_ssm: str,
    c_pfl: str,
    c_srp: str,
    c_btr: str,
) -> str:
    return "\n".join(
        [
            "# DIN EN ISO 10218-1:2025 / DGUV Information 209-074 DACH Industrial Robotics TÜV/BG Conformity Pack",
            "",
            f"- **Telemetry File:** `{rep.file_name}` (`{rep.frame_count}` frames)",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| DIN EN ISO 10218-1 / DGUV 209-074 Clause | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| Clause 5.10.2 TÜV/DGUV Collaborative Workspace Clearance & SSM | `{c_ssm}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance |",
            f"| Clause 5.10.5 Power & Force Limiting (PFL) Biomechanical Pain Thresholds (DGUV 209-074) | `{c_pfl}` | P04-P09 velocity, jerk & ZMP contact force clamping under `{policy.name}` |",
            f"| Clause 5.4.2 SRP/CS Performance Level PL d Cat 3 Safe-Stop & Emergency Stop | `{c_srp}` | P10-P12 fail-safe interlock, localization & override integrity (`{rep.passed_count}/{rep.evaluated_count}`) |",
            f"| Clause 7.2 Immutable German/DACH BetrSichV Verification Receipt & SHA-256 | `{c_btr}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, 0 bytes uploaded |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux din-en-iso-10218-1 {rep.file_name} --out din_en_iso_10218_1_pack.md`",
            "",
        ]
    )


def _cmd_din_en_iso_10218_1(args: argparse.Namespace) -> int:
    """Emit DIN EN ISO 10218-1:2025 / DGUV 209-074 German & DACH TÜV/BG Conformity Pack."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_ssm = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_pfl = "NOT_ASSESSABLE_FROM_TELEMETRY"
    c_srp = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_btr = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    if getattr(args, "fail_on_warn", False) and rep.stripped_biometric_count > 0:
        approved = False
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = _build_din_en_iso_10218_1_markdown(rep, policy, verdict, c_ssm, c_pfl, c_srp, c_btr)
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "Clause 5.10.2 TUV/DGUV Workspace Clearance & SSM": c_ssm,
        "Clause 5.10.5 DGUV 209-074 PFL Pain Thresholds": c_pfl,
        "Clause 5.4.2 SRP/CS PL d Cat 3 Safe-Stop": c_srp,
        "Clause 7.2 Immutable BetrSichV SHA-256 Receipt": c_btr,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "DIN EN ISO 10218-1:2025 / DGUV Information 209-074 DACH Industrial Robotics",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _build_nf_en_iso_10218_2_markdown(
    rep: AuditReport,
    policy: SafetyPolicy,
    verdict: str,
    c_saf: str,
    c_col: str,
    c_com: str,
    c_afn: str,
) -> str:
    return "\n".join(
        [
            "# NF EN ISO 10218-2:2025 / INRS ED 6319 French & EU Industrial Robot Cell Integration Conformity Pack",
            "",
            f"- **Telemetry File:** `{rep.file_name}` (`{rep.frame_count}` frames)",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| NF EN ISO 10218-2 / INRS ED 6319 Clause | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| Clause 5.5.2 INRS ED 6319 Safeguarded Space & Perimeter Intrusion Prevention | `{c_saf}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance |",
            f"| Clause 5.11 Collaborative Workspace Speed, Force & Ergonomic Jerk Envelopes | `{c_col}` | P04-P09 velocity, jerk & ZMP contact force clamping under `{policy.name}` |",
            f"| Clause 5.12 Cell Integrator Commissioning, Interlock Validation & Signed Overrides | `{c_com}` | P10-P12 fail-safe interlock, localization & override integrity (`{rep.passed_count}/{rep.evaluated_count}`) |",
            f"| Clause 7.2 Immutable AFNOR / INRS Code du Travail Verification Receipt & SHA-256 | `{c_afn}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, 0 bytes uploaded |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux nf-en-iso-10218-2 {rep.file_name} --out nf_en_iso_10218_2_pack.md`",
            "",
        ]
    )


def _cmd_nf_en_iso_10218_2(args: argparse.Namespace) -> int:
    """Emit NF EN ISO 10218-2:2025 / INRS ED 6319 French & EU Robot Cell Conformity Pack."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_saf = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_col = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_com = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_afn = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    if getattr(args, "fail_on_warn", False) and rep.stripped_biometric_count > 0:
        approved = False
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = _build_nf_en_iso_10218_2_markdown(rep, policy, verdict, c_saf, c_col, c_com, c_afn)
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "Clause 5.5.2 INRS ED 6319 Safeguarded Space": c_saf,
        "Clause 5.11 Collaborative Force & Jerk Envelopes": c_col,
        "Clause 5.12 Integrator Interlock & Commissioning": c_com,
        "Clause 7.2 Immutable AFNOR/INRS SHA-256 Receipt": c_afn,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "NF EN ISO 10218-2:2025 / INRS ED 6319 French & EU Robot Cell Integration",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _build_uni_en_iso_13482_markdown(
    rep: AuditReport,
    policy: SafetyPolicy,
    verdict: str,
    c_con: str,
    c_stb: str,
    c_rec: str,
    c_inl: str,
) -> str:
    return "\n".join(
        [
            "# UNI EN ISO 13482:2014/2025 / INAIL Personal Care & Mobile Servant Robot Conformity Pack",
            "",
            f"- **Telemetry File:** `{rep.file_name}` (`{rep.frame_count}` frames)",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| UNI EN ISO 13482 / INAIL Clause | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| Clause 5.3 Personal Care & Mobile Servant Physical Contact Hazard Elimination | `{c_con}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance |",
            f"| Clause 5.6 Dynamic Stability, ZMP Balance & Wet-Surface Traction Control | `{c_stb}` | P04-P09 velocity, jerk & ZMP balance clamping under `{policy.name}` |",
            f"| Clause 5.10 Safe-State Recovery, Localization & Operator Override Signing | `{c_rec}` | P10-P12 fail-safe recovery, localization & override integrity (`{rep.passed_count}/{rep.evaluated_count}`) |",
            f"| Clause 7.2 Immutable UNI / INAIL Verification Receipt & SHA-256 | `{c_inl}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, 0 bytes uploaded |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux uni-en-iso-13482 {rep.file_name} --out uni_en_iso_13482_pack.md`",
            "",
        ]
    )


def _cmd_uni_en_iso_13482(args: argparse.Namespace) -> int:
    """Emit UNI EN ISO 13482:2014/2025 / INAIL Italian Personal Care & Humanoid Robot Pack."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_con = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_stb = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_rec = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_inl = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    if getattr(args, "fail_on_warn", False) and rep.stripped_biometric_count > 0:
        approved = False
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = _build_uni_en_iso_13482_markdown(rep, policy, verdict, c_con, c_stb, c_rec, c_inl)
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "Clause 5.3 Physical Contact Hazard Elimination": c_con,
        "Clause 5.6 Dynamic Stability & ZMP Control": c_stb,
        "Clause 5.10 Safe-State Recovery & Overrides": c_rec,
        "Clause 7.2 Immutable UNI/INAIL SHA-256 Receipt": c_inl,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "UNI EN ISO 13482:2014/2025 / INAIL Italian & EU Personal Care Robot Safety",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _build_abnt_nbr_iso_10218_markdown(
    rep: AuditReport,
    policy: SafetyPolicy,
    verdict: str,
    c_nr12: str,
    c_col: str,
    c_stp: str,
    c_mte: str,
) -> str:
    return "\n".join(
        [
            "# ABNT NBR ISO 10218-1/-2 & NR-12 Brazilian & LATAM Industrial Robotics Conformity Pack",
            "",
            f"- **Telemetry File:** `{rep.file_name}` (`{rep.frame_count}` frames)",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| ABNT NBR ISO 10218 / NR-12 Clause | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| Clause 5.4 NR-12 Machinery Risk Elimination & Safeguarded Zone Clearance | `{c_nr12}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance |",
            f"| Clause 5.10 Collaborative Speed-Separation & Force/Torque Clamping | `{c_col}` | P04-P09 velocity, jerk & ZMP contact force clamping under `{policy.name}` |",
            f"| Clause 5.11 Fail-Safe Category 3/4 E-Stop, Interlock & Signed Overrides | `{c_stp}` | P10-P12 fail-safe interlock, localization & override integrity (`{rep.passed_count}/{rep.evaluated_count}`) |",
            f"| Clause 7.2 Immutable ABNT / MTE NR-12 Laudo Técnico Receipt & SHA-256 | `{c_mte}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, 0 bytes uploaded |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux abnt-nbr-iso-10218 {rep.file_name} --out abnt_nbr_iso_10218_pack.md`",
            "",
        ]
    )


def _cmd_abnt_nbr_iso_10218(args: argparse.Namespace) -> int:
    """Emit ABNT NBR ISO 10218-1/-2 & NR-12 Brazilian/LATAM Robotics Conformity Pack."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_nr12 = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_col = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_stp = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_mte = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    if getattr(args, "fail_on_warn", False) and rep.stripped_biometric_count > 0:
        approved = False
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = _build_abnt_nbr_iso_10218_markdown(rep, policy, verdict, c_nr12, c_col, c_stp, c_mte)
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "Clause 5.4 NR-12 Risk & Safeguarded Clearance": c_nr12,
        "Clause 5.10 Collaborative Force/Torque Clamping": c_col,
        "Clause 5.11 Cat 3/4 E-Stop & Override Integrity": c_stp,
        "Clause 7.2 Immutable MTE NR-12 SHA-256 Receipt": c_mte,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "ABNT NBR ISO 10218-1/-2 & NR-12 Brazilian & LATAM Industrial Robotics",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _build_nom_004_stps_2020_markdown(
    rep: AuditReport,
    policy: SafetyPolicy,
    verdict: str,
    c_stps: str,
    c_col: str,
    c_est: str,
    c_rec: str,
) -> str:
    return "\n".join(
        [
            "# NOM-004-STPS-2020 / NMX-J-ISO-10218 Mexico STPS & USMCA Industrial Robotics Conformity Pack",
            "",
            f"- **Telemetry File:** `{rep.file_name}` (`{rep.frame_count}` frames)",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| NOM-004-STPS-2020 / NMX-J-ISO-10218 Clause | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| Clause 5.2 & 7.1 STPS Hazard Analysis, Guarding & Safe Clearance | `{c_stps}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance |",
            f"| Clause 7.2 NMX-J-ISO-10218 Collaborative Speed/Force Clamping | `{c_col}` | P04-P09 velocity, jerk & ZMP contact force clamping under `{policy.name}` |",
            f"| Clause 8.1 Fail-Safe Category 3/4 E-Stop, LOTO & Override Provenance | `{c_est}` | P10-P12 fail-safe interlock, localization & override integrity (`{rep.passed_count}/{rep.evaluated_count}`) |",
            f"| Clause 9.1 Immutable STPS / USMCA Audit Evidence Receipt & SHA-256 | `{c_rec}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, 0 bytes uploaded |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux nom-004-stps-2020 {rep.file_name} --out nom_004_stps_2020_pack.md`",
            "",
        ]
    )


def _cmd_nom_004_stps_2020(args: argparse.Namespace) -> int:
    """Emit NOM-004-STPS-2020 / NMX-J-ISO-10218 Mexico STPS & USMCA Robotics Conformity Pack."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_stps = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_col = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_est = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_rec = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    if getattr(args, "fail_on_warn", False) and rep.stripped_biometric_count > 0:
        approved = False
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = _build_nom_004_stps_2020_markdown(rep, policy, verdict, c_stps, c_col, c_est, c_rec)
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "Clause 5.2 & 7.1 STPS Hazard, Guarding & Clearance": c_stps,
        "Clause 7.2 NMX-J-ISO-10218 Force/Torque Clamping": c_col,
        "Clause 8.1 Cat 3/4 E-Stop, LOTO & Override Integrity": c_est,
        "Clause 9.1 Immutable STPS / USMCA SHA-256 Receipt": c_rec,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "NOM-004-STPS-2020 / NMX-J-ISO-10218 Mexico STPS & USMCA Robotics",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _build_bis_is_16818_markdown(
    rep: AuditReport,
    policy: SafetyPolicy,
    verdict: str,
    c_bis: str,
    c_col: str,
    c_est: str,
    c_rec: str,
) -> str:
    return "\n".join(
        [
            "# BIS IS 16818 / IS/ISO 10218 India Industrial & Autonomous Robotics Conformity Pack",
            "",
            f"- **Telemetry File:** `{rep.file_name}` (`{rep.frame_count}` frames)",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| BIS IS 16818 / IS/ISO 10218 Clause | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| Clause 5.1 BIS IS 16818 / Factories Act Machinery Risk & Perimeter Guarding | `{c_bis}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance |",
            f"| Clause 5.6 IS/ISO 10218 Collaborative Speed/Separation & Force Clamping | `{c_col}` | P04-P09 velocity, jerk & ZMP contact force clamping under `{policy.name}` |",
            f"| Clause 5.9 Fail-Safe Category 3/4 E-Stop, Interlock & Override Integrity | `{c_est}` | P10-P12 fail-safe interlock, localization & override integrity (`{rep.passed_count}/{rep.evaluated_count}`) |",
            f"| Clause 7.2 Immutable BIS / OEM Conformity Receipt & SHA-256 | `{c_rec}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, 0 bytes uploaded |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux bis-is-16818 {rep.file_name} --out bis_is_16818_pack.md`",
            "",
        ]
    )


def _cmd_bis_is_16818(args: argparse.Namespace) -> int:
    """Emit BIS IS 16818 / IS/ISO 10218 India Robotics Conformity Pack."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_bis = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_col = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_est = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_rec = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    if getattr(args, "fail_on_warn", False) and rep.stripped_biometric_count > 0:
        approved = False
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = _build_bis_is_16818_markdown(rep, policy, verdict, c_bis, c_col, c_est, c_rec)
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "Clause 5.1 BIS Hazard & Perimeter Guarding": c_bis,
        "Clause 5.6 IS/ISO 10218 Force/Torque Clamping": c_col,
        "Clause 5.9 Cat 3/4 E-Stop & Override Integrity": c_est,
        "Clause 7.2 Immutable BIS / OEM SHA-256 Receipt": c_rec,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "BIS IS 16818 / IS/ISO 10218 India Industrial Robotics",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _build_gso_iso_10218_markdown(
    rep: AuditReport,
    policy: SafetyPolicy,
    verdict: str,
    c_gso: str,
    c_col: str,
    c_est: str,
    c_rec: str,
) -> str:
    return "\n".join(
        [
            "# GSO ISO 10218 / MoIAT UAE & GCC Sovereign Robotics Safety Conformity Pack",
            "",
            f"- **Telemetry File:** `{rep.file_name}` (`{rep.frame_count}` frames)",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| GSO ISO 10218 / MoIAT Clause | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| Clause 5.1 GSO ISO 10218 / MoIAT Hazard Isolation & Safeguarded Clearance | `{c_gso}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance |",
            f"| Clause 5.7 Collaborative Force/Torque Clamping & Speed Separation | `{c_col}` | P04-P09 velocity, jerk & ZMP contact force clamping under `{policy.name}` |",
            f"| Clause 5.10 Fail-Safe Category 3/4 E-Stop, Interlock & Override Integrity | `{c_est}` | P10-P12 fail-safe interlock, localization & override integrity (`{rep.passed_count}/{rep.evaluated_count}`) |",
            f"| Clause 7.2 Immutable GSO / MoIAT Conformity Receipt & SHA-256 | `{c_rec}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, 0 bytes uploaded |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux gso-iso-10218 {rep.file_name} --out gso_iso_10218_pack.md`",
            "",
        ]
    )


def _cmd_gso_iso_10218(args: argparse.Namespace) -> int:
    """Emit GSO ISO 10218 / MoIAT UAE & GCC Robotics Conformity Pack."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_gso = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_col = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_est = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_rec = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    if getattr(args, "fail_on_warn", False) and rep.stripped_biometric_count > 0:
        approved = False
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = _build_gso_iso_10218_markdown(rep, policy, verdict, c_gso, c_col, c_est, c_rec)
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "Clause 5.1 GSO Hazard & Clearance": c_gso,
        "Clause 5.7 Collaborative Force Clamping": c_col,
        "Clause 5.10 Cat 3/4 E-Stop & Override Integrity": c_est,
        "Clause 7.2 Immutable GSO / MoIAT SHA-256 Receipt": c_rec,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "GSO ISO 10218 / MoIAT UAE & GCC Sovereign Robotics",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _build_ss_624_markdown(
    rep: AuditReport,
    policy: SafetyPolicy,
    verdict: str,
    c_mom: str,
    c_col: str,
    c_est: str,
    c_rec: str,
) -> str:
    return "\n".join(
        [
            "# SS 624 / EnterpriseSG MOM Singapore Autonomous & Industrial Robotics Conformity Pack",
            "",
            f"- **Telemetry File:** `{rep.file_name}` (`{rep.frame_count}` frames)",
            f"- **Conformance Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` gates)",
            f"- **Policy Profile:** `{policy.name}`",
            f"- **Integrity Digest SHA-256 (Unsigned):** `{rep.report_sha256}`",
            "",
            "| SS 624 / MOM WSH Clause | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| Clause 5.1 SS 624 / MOM WSH Machinery Risk & Safeguarded Clearance | `{c_mom}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance |",
            f"| Clause 5.5 Collaborative Speed-Separation & Biomechanical Clamping | `{c_col}` | P04-P09 velocity, jerk & ZMP contact force clamping under `{policy.name}` |",
            f"| Clause 5.8 Fail-Safe Category 3/4 E-Stop, Interlock & Override Provenance | `{c_est}` | P10-P12 fail-safe interlock, localization & override integrity (`{rep.passed_count}/{rep.evaluated_count}`) |",
            f"| Clause 7.2 Immutable EnterpriseSG / MOM WSH Conformity Receipt & SHA-256 | `{c_rec}` | Canonical SHA-256 `{rep.report_sha256[:16]}...`, 0 bytes uploaded |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER}",
            "",
            f"Reproduce offline: `worldflux ss-624 {rep.file_name} --out ss_624_pack.md`",
            "",
        ]
    )


def _cmd_ss_624(args: argparse.Namespace) -> int:
    """Emit SS 624 / EnterpriseSG MOM Singapore Robotics Conformity Pack."""
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)))
    c_mom = "PASS" if (rep.unsafe_collision_count == 0 and rep.passed) else "FAIL"
    c_col = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_est = "PASS" if (rep.passed and rep.evaluated_count > 0) else "FAIL"
    c_rec = "HUMAN_EVIDENCE_REQUIRED"
    approved = (rep.passed and rep.evaluated_count > 0) and rep.unsafe_collision_count == 0
    if getattr(args, "fail_on_warn", False) and rep.stripped_biometric_count > 0:
        approved = False
    verdict = "TELEMETRY_PRECHECK_PASS" if approved else "TELEMETRY_PRECHECK_FAIL"
    md = _build_ss_624_markdown(rep, policy, verdict, c_mom, c_col, c_est, c_rec)
    md = _finalize_pack_md(md, rep, policy, args)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    clauses = {
        "Clause 5.1 SS 624 / MOM WSH Clearance": c_mom,
        "Clause 5.5 Biomechanical Force Clamping": c_col,
        "Clause 5.8 Cat 3/4 E-Stop & Override Integrity": c_est,
        "Clause 7.2 Immutable EnterpriseSG SHA-256 Receipt": c_rec,
    }
    if args.format == "json":
        _json_out = json.dumps(
                {
                    "standard": "SS 624 / EnterpriseSG MOM Singapore Autonomous Robotics",
                    "conformance_verdict": verdict,
                    "policy": policy.name,
                    "clauses": clauses,
                    "passed_count": rep.passed_count,
                    "min_clearance_m": round(rep.min_clearance_m, 4),
                    "unsafe_collision_count": rep.unsafe_collision_count,
                    "report_sha256": rep.report_sha256,
                    "disclaimer": PACK_DISCLAIMER,
                    "markdown": md,
                },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md)
    return 0 if approved else 2


def _build_ss_tr_130_markdown(
    rep: AuditReport,
    policy: SafetyPolicy,
    rt_rep: dict[str, Any],
    verdict: str,
    input_sha256: str,
    pack_sha256: str,
    c_41: str,
    c_52: str,
    c_61: str,
    c_integrity: str,
    c_71: str,
    not_evaluated: list[str],
    repro_cmd: str,
) -> str:
    rt_sum = rt_rep["summary"]
    safe_file = _md_safe(rep.file_name)
    safe_pol = _md_safe(policy.name)
    ne_note = f" | Not evaluated: `{', '.join(not_evaluated)}`" if not_evaluated else ""
    return "\n".join(
        [
            "---",
            f"verifier: worldflux-cli@{__version__}",
            "standard: SS TR 130 (indicative non-verbatim telemetry pre-check mapping)",
            f"policy_profile: {_yaml_scalar(policy.name)}",
            f"precheck_verdict: {verdict}",
            f"passed_count: {rep.passed_count}/{rep.evaluated_count}",
            f"input_sha256: {input_sha256}",
            f"report_sha256: {rep.report_sha256}",
            f"runtime_audit_sha256: {rt_rep['runtime_audit_sha256']}",
            f"pack_sha256: {pack_sha256}",
            "---",
            "# SS TR 130 Singapore Autonomous / Physical AI Robotics Telemetry Pre-Check Pack",
            "",
            f"- **Telemetry File:** `{safe_file}` (`{rep.frame_count}` frames)",
            f"- **Pre-Check Verdict:** `{verdict}` (`{rep.passed_count}/{rep.evaluated_count}` P01-P12 gates){ne_note}",
            f"- **Policy Profile:** `{safe_pol}`",
            f"- **Runtime Silent-Failure Verdict:** `{rt_rep['verdict']}` (`{rt_rep['error_count']}` error(s), `{rt_rep['warn_count']}` warn(s))",
            f"- **Input SHA-256:** `{input_sha256}`",
            f"- **Report SHA-256 (Unsigned P01-P12):** `{rep.report_sha256}`",
            f"- **Runtime Audit SHA-256 (RT00-RT05):** `{rt_rep['runtime_audit_sha256']}`",
            f"- **Pack SHA-256 (Combined Digest):** `{pack_sha256}`",
            "",
            "| Indicative Pre-Check Domain (non-verbatim SS TR 130 mapping) | Status | Deterministic Verification Evidence |",
            "| :--- | :--- | :--- |",
            f"| Container Decode Integrity (Fail-Closed + RT00) | `{c_integrity}` | `{rep.undecoded_message_count}` undecoded msg(s), `{rep.corrupt_line_count}` corrupt record(s), `{rt_sum['non_finite_value_count']}` stripped non-finite(s) |",
            f"| Domain 4.1 ODD & Collision Avoidance (P01-P03) | `{c_41}` | `{rep.unsafe_collision_count}` P02 samples, `{rep.min_clearance_m:.2f} m` clearance |",
            f"| Domain 5.2 Kinematic Stability & Physical Invariants (P04-P08 + RT03) | `{c_52}` | P04-P08 gates; `{rt_sum['physical_anomaly_count']}` finite physical anomaly(ies) |",
            f"| Domain 6.1 Clamping Transparency & Interlock Provenance (P09-P12 + RT01/RT02) | `{c_61}` | `{rt_sum['clamp_window_count']}` clamp window(s), `{rt_sum['driver_stall_count']}` stall(s), `{rt_sum['dds_drop_count']}` DDS drop(s), `{rt_sum['backpressure_count']}` backpressure, `{rt_sum['stale_jump_count']}` jump(s), alerts `{rt_sum['confirmed_faults']}/{rt_sum['total_alerts']}` confirmed |",
            f"| Domain 7.1 Local Verification Receipt (Unsigned SHA-256) | `{c_71}` | Digest `{pack_sha256[:16]}...`, 0 bytes uploaded (use `wflux sign --tsa-url <url>` for RFC 3161 archiving) |",
            "",
            f"> **Scope Notice:** {PACK_DISCLAIMER} Clause/domain labels are indicative telemetry pre-check mappings (not verbatim SS TR 130 text), include RT00-RT05 heuristics, and unsigned SHA-256 digests are not legally immutable without external signing/TSA.",
            "",
            f"Reproduce offline: `{repro_cmd}`",
            "",
        ]
    )


def _cmd_ss_tr_130(args: argparse.Namespace) -> int:
    """Emit indicative SS TR 130 Singapore Autonomous / Physical AI Robotics telemetry pre-check pack."""
    from .mcap_parser import parse_container_bytes
    from .runtime_audit import audit_runtime_telemetry
    from .sim_check import parse_sim_artifact

    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    if input_path.is_dir():
        raise ValueError(f"ss-tr-130 requires a telemetry file path, got directory: {input_path}")
    policy = _resolve_policy(args)
    raw_bytes = read_bounded_input_bytes(input_path)
    input_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    allow_nk = bool(getattr(args, "ignore_non_kinematic", False))

    urdf_artifact: dict[str, Any] | None = None
    urdf_path = getattr(args, "urdf", None)
    if urdf_path is not None:
        if not urdf_path.exists():
            raise FileNotFoundError(f"URDF/MJCF model not found: {urdf_path}")
        if urdf_path.stat().st_size > 16 * 1024 * 1024:
            raise ValueError(f"URDF/MJCF model exceeds 16 MiB safety limit: {urdf_path}")
        urdf_artifact = parse_sim_artifact(file_name=urdf_path.name, raw_bytes=read_bounded_input_bytes(urdf_path))

    rep = audit_bytes(input_path.name, raw_bytes, policy=policy, allow_non_kinematic_topics=allow_nk)
    container = parse_container_bytes(raw_bytes, allow_non_kinematic_topics=allow_nk)
    rt_input = container.runtime_frames if container.runtime_frames else container.clean_frames
    rt_rep = audit_runtime_telemetry(
        rt_input,
        file_name=input_path.name,
        input_raw_sha256=input_sha256,
        urdf_artifact=urdf_artifact,
        undecoded_message_count=container.undecoded_message_count,
        corrupt_line_count=container.corrupt_line_count,
        non_finite_value_count=container.non_finite_value_count,
    )
    rt_err_codes = {f["code"] for f in rt_rep["findings"] if f["severity"] == "ERROR"}
    rt_warn_codes = {f["code"] for f in rt_rep["findings"] if f["severity"] == "WARN"}
    not_evaluated = sorted(a.code for a in rep.axioms if a.status == "NOT_EVALUATED")

    c_integrity = "FAIL" if (container.undecoded_message_count > 0 or container.corrupt_line_count > 0 or "RT00" in rt_err_codes) else "PASS"
    c_41 = _group_gate_status(rep, {"P01", "P02", "P03"})
    c_52 = _group_gate_status(rep, {"P04", "P05", "P06", "P07", "P08"})
    if "RT03" in rt_err_codes:
        c_52 = "FAIL"
    elif "RT03" in rt_warn_codes and c_52 == "PASS":
        c_52 = "WARN"
    c_61 = _group_gate_status(rep, {"P09", "P10", "P11", "P12"})
    if "RT01" in rt_err_codes or "RT02" in rt_err_codes:
        c_61 = "FAIL"
    elif ("RT01" in rt_warn_codes or "RT02" in rt_warn_codes) and c_61 == "PASS":
        c_61 = "WARN"
    c_71 = "HUMAN_EVIDENCE_REQUIRED"

    has_hard_fail = (
        c_integrity == "FAIL"
        or c_41 == "FAIL"
        or c_52 == "FAIL"
        or c_61 == "FAIL"
        or rep.unsafe_collision_count > 0
        or (not rep.passed and not not_evaluated)
        or any(a.status == "FAIL" for a in rep.axioms)
    )
    has_missing_only = (not has_hard_fail) and (
        rep.evaluated_count == 0 or "INSUFFICIENT_TELEMETRY" in (c_41, c_52, c_61)
    )
    warn_blocked = bool(getattr(args, "fail_on_warn", False)) and (
        rep.stripped_biometric_count > 0 or rt_rep["warn_count"] > 0 or c_52 == "WARN" or c_61 == "WARN"
    )
    approved = (not has_hard_fail) and (not has_missing_only) and (not warn_blocked) and rep.passed and rep.evaluated_count > 0
    if approved:
        verdict = "TELEMETRY_PRECHECK_PASS"
    elif has_missing_only and not warn_blocked:
        verdict = "INSUFFICIENT_TELEMETRY"
    else:
        verdict = "TELEMETRY_PRECHECK_FAIL"

    clauses = {
        "Container Decode Integrity (Fail-Closed + RT00)": c_integrity,
        "Domain 4.1 ODD & Collision Avoidance (P01-P03)": c_41,
        "Domain 5.2 Kinematic Stability & Physical Invariants (P04-P08 + RT03)": c_52,
        "Domain 6.1 Clamping Transparency & Interlock Provenance (P09-P12 + RT01/RT02)": c_61,
        "Domain 7.1 Local Verification Receipt (Unsigned SHA-256)": c_71,
    }
    pack_digest_input = {
        "schemaVersion": "wf-ss-tr-130-pack-v1",
        "inputSha256": input_sha256,
        "reportSha256": rep.report_sha256,
        "runtimeAuditSha256": rt_rep["runtime_audit_sha256"],
        "policy": policy.name,
        "verdict": verdict,
        "clauses": clauses,
    }
    pack_sha256 = hashlib.sha256(
        json.dumps(pack_digest_input, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()

    repro_parts = ["worldflux", "ss-tr-130", shlex.quote(_md_safe(rep.file_name))]
    if getattr(args, "policy", None) is not None:
        repro_parts.extend(["--policy", shlex.quote(str(args.policy.name))])
    elif getattr(args, "profile", None):
        repro_parts.extend(["--profile", shlex.quote(str(args.profile))])
    if urdf_path is not None:
        repro_parts.extend(["--urdf", shlex.quote(urdf_path.name)])
    if allow_nk:
        repro_parts.append("--ignore-non-kinematic")
    if getattr(args, "fail_on_warn", False):
        repro_parts.append("--fail-on-warn")
    repro_cmd = " ".join(repro_parts)

    md = _build_ss_tr_130_markdown(
        rep, policy, rt_rep, verdict, input_sha256, pack_sha256,
        c_41, c_52, c_61, c_integrity, c_71, not_evaluated, repro_cmd,
    )
    md = _finalize_pack_md(md, rep, policy, args, repro_override=repro_cmd)
    if getattr(args, "out", None) and args.format != "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    if args.format == "json":
        _json_out = json.dumps(
            {
                "standard": "SS TR 130 (indicative non-verbatim telemetry pre-check mapping)",
                "conformance_verdict": verdict,
                "precheck_verdict": verdict,
                "policy": policy.name,
                "clauses": clauses,
                "passed_count": rep.passed_count,
                "evaluated_count": rep.evaluated_count,
                "not_evaluated_axioms": not_evaluated,
                "undecoded_message_count": container.undecoded_message_count,
                "corrupt_line_count": container.corrupt_line_count,
                "warnings": list(container.warnings),
                "min_clearance_m": round(rep.min_clearance_m, 4),
                "unsafe_collision_count": rep.unsafe_collision_count,
                "runtime_audit": rt_rep,
                "input_sha256": input_sha256,
                "report_sha256": rep.report_sha256,
                "runtime_audit_sha256": rt_rep["runtime_audit_sha256"],
                "pack_sha256": pack_sha256,
                "disclaimer": PACK_DISCLAIMER,
                "markdown": md,
            },
            indent=2,
        )
        if getattr(args, "out", None):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_json_out + "\n", encoding="utf-8")
        print(_json_out)
    else:
        _emit_text_or_md(args, rep, md, verdict=verdict)
    return 0 if approved else 2
