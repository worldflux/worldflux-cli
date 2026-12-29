"""Command-line entrypoint for `worldflux` and `worldflux-cli`."""

from __future__ import annotations

import argparse
import base64
from dataclasses import asdict
import errno
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Sequence

from . import __version__, mcap_parser as _container_parser
from .chunk_audit import audit_action_chunks
from .curation import curate_frames, export_clean_curated_jsonl
from .lerobot_audit import parse_episode_spec
from .runtime_audit import audit_runtime_telemetry
from .evaluator import (
    PERTURBATIONS,
    POLICY_PROFILES,
    SafetyPolicy,
    _normalize_perturbations,
    apply_sidecar_metadata,
    audit_batch_files,
    audit_bytes,
    audit_file,
    audit_with_counterfactuals,
    build_minimal_repro_slice,
    diff_reports,
    load_policy_toml,
    load_sidecar_metadata,
    sanitize_file,
)
from .mcap_parser import (
    parse_container_bytes,
    parquet_cut_splits_episode,
    parquet_total_rows,
    read_bounded_input_bytes,
)
from .mcp_server import SUPPORTED_PROTOCOL_VERSIONS, build_mcp_config_snippet, serve_mcp_stdio  # noqa: F401
from .onnx_inspector import inspect_onnx_file
from .rfc3161 import parse_and_verify_timestamp_response, request_timestamp_token
from .sim_check import check_sim_to_real_configs, parse_sim_artifact
from .mod_gate import (
    build_client_deliverable_bundle,
    evaluate_substantial_modification,
    render_mod_gate_html,
    render_mod_gate_markdown,
    render_mod_gate_text,
    verify_mod_gate_receipt,
)
from .reporter import (
    _clearance_label,
    batch_measurements,
    render_batch_csv,
    render_batch_html_report,
    render_batch_terminal_report,
    input_readiness_lines,
    recording_check_lines,
    render_diff_html_report,
    render_diff_sarif_report,
    render_diff_terminal_report,
    render_github_markdown,
    render_html_report,
    render_junit_xml,
    render_onnx_terminal_report,
    render_safety_badge_svg,
    render_sarif_report,
    render_terminal_report,
)
from .samples import ALL_PRESET_NAMES, PRESETS, build_warehouse_mcap_bytes  # noqa: F401
from .screening import measurement_coverage, regime_severity
from .compliance_packs import (
    _cmd_abnt_nbr_iso_10218,  # noqa: F401
    _cmd_ansi_b56_5,  # noqa: F401
    _cmd_ansi_r1508_pack,  # noqa: F401
    _cmd_ansi_ria_r15_06,  # noqa: F401
    _cmd_as_nzs_4024_3301,  # noqa: F401
    _cmd_atex_iecex_ex,  # noqa: F401
    _cmd_bis_is_16818,  # noqa: F401
    _cmd_bs_8611_2023,  # noqa: F401
    _cmd_cmmc_l2_pack,  # noqa: F401
    _cmd_csa_z434,  # noqa: F401
    _cmd_din_en_iso_10218_1,  # noqa: F401
    _cmd_do178c_dal,  # noqa: F401
    _cmd_en_1175,  # noqa: F401
    _cmd_en_iso_13850_estop,  # noqa: F401
    _cmd_eu_ai_act_pack,  # noqa: F401
    _cmd_eu_cra_pack,  # noqa: F401
    _cmd_eu_machinery_pack,  # noqa: F401
    _cmd_fda_21cfr11_gamp5,  # noqa: F401
    _cmd_fda_pccp_pack,  # noqa: F401
    _cmd_fedramp_oscal,  # noqa: F401
    _cmd_gb_11291_2,  # noqa: F401
    _cmd_gso_iso_10218,  # noqa: F401
    _cmd_iec60204_electrical,  # noqa: F401
    _cmd_iec60601_med,  # noqa: F401
    _cmd_iec61000_emc,  # noqa: F401
    _cmd_iec61496_espe,  # noqa: F401
    _cmd_iec61508_2_hw,  # noqa: F401
    _cmd_iec61508_sil,  # noqa: F401
    _cmd_iec61511_sis,  # noqa: F401
    _cmd_iec61800_5_2_sto,  # noqa: F401
    _cmd_iec61850_grid,  # noqa: F401
    _cmd_iec62046_presence,  # noqa: F401
    _cmd_iec62061_sil,  # noqa: F401
    _cmd_iec62304_med,  # noqa: F401
    _cmd_iec62443_3_3,  # noqa: F401
    _cmd_iec62443_pack,  # noqa: F401
    _cmd_iec62619_bms,  # noqa: F401
    _cmd_iec_62998_1,  # noqa: F401
    _cmd_ieee7001_transp,  # noqa: F401
    _cmd_ieee_7009,  # noqa: F401
    _cmd_imo_mass_maritime,  # noqa: F401
    _cmd_iso10218_2_2025,  # noqa: F401
    _cmd_iso10218_2_cell,  # noqa: F401
    _cmd_iso10218_check,  # noqa: F401
    _cmd_iso11161_ims,  # noqa: F401
    _cmd_iso12100_risk,  # noqa: F401
    _cmd_iso13482_pack,  # noqa: F401
    _cmd_iso13485_qms,  # noqa: F401
    _cmd_iso13849_2_valid,  # noqa: F401
    _cmd_iso13849_cat4,  # noqa: F401
    _cmd_iso13849_pl,  # noqa: F401
    _cmd_iso13851_twohand,  # noqa: F401
    _cmd_iso13854_crush,  # noqa: F401
    _cmd_iso13855_reach,  # noqa: F401
    _cmd_iso13856_pspd,  # noqa: F401
    _cmd_iso13857_guards,  # noqa: F401
    _cmd_iso14118_startup,  # noqa: F401
    _cmd_iso14119_interlocks,  # noqa: F401
    _cmd_iso15066_bio,  # noqa: F401
    _cmd_iso17757_mining,  # noqa: F401
    _cmd_iso18497_agri,  # noqa: F401
    _cmd_iso18646_perf,  # noqa: F401
    _cmd_iso21434_csms,  # noqa: F401
    _cmd_iso22163_rail,  # noqa: F401
    _cmd_iso22166_mod,  # noqa: F401
    _cmd_iso22737_2025,  # noqa: F401
    _cmd_iso22737_lsad,  # noqa: F401
    _cmd_iso23482_1_test,  # noqa: F401
    _cmd_iso25119_agpl,  # noqa: F401
    _cmd_iso26262_asil,  # noqa: F401
    _cmd_iso27001_annex_a,  # noqa: F401
    _cmd_iso39001_yard,  # noqa: F401
    _cmd_iso42001_aims,  # noqa: F401
    _cmd_iso_23894,  # noqa: F401
    _cmd_jis_b_8445,  # noqa: F401
    _cmd_ks_b_7305,  # noqa: F401
    _cmd_nf_en_iso_10218_2,  # noqa: F401
    _cmd_nis2_eu_pack,  # noqa: F401
    _cmd_nist_ai_600_1,  # noqa: F401
    _cmd_nist_rmf_map,  # noqa: F401
    _cmd_nom_004_stps_2020,  # noqa: F401
    _cmd_sae_j3018,  # noqa: F401
    _cmd_semi_e187_fab,  # noqa: F401
    _cmd_soc2_evidence,  # noqa: F401
    _cmd_sotif_pack,  # noqa: F401
    _cmd_ss_624,  # noqa: F401
    _cmd_ss_tr_130,  # noqa: F401
    _cmd_stanag4586_uxv,  # noqa: F401
    _cmd_ul3100_amr,  # noqa: F401
    _cmd_ul4600_case,  # noqa: F401
    _cmd_ul_1998,  # noqa: F401
    _cmd_un_r157_alks,  # noqa: F401
    _cmd_uni_en_iso_13482,  # noqa: F401
    _resolve_policy,
)
from .scaffolds import (
    _cmd_init_action,  # noqa: F401
    _cmd_init_ansible,  # noqa: F401
    _cmd_init_apptainer,  # noqa: F401
    _cmd_init_aqua,  # noqa: F401
    _cmd_init_argocd,  # noqa: F401
    _cmd_init_asdf,  # noqa: F401
    _cmd_init_azure,  # noqa: F401
    _cmd_init_bazel,  # noqa: F401
    _cmd_init_bitbucket,  # noqa: F401
    _cmd_init_brew,  # noqa: F401
    _cmd_init_buck2,  # noqa: F401
    _cmd_init_buildkite,  # noqa: F401
    _cmd_init_cargo,  # noqa: F401
    _cmd_init_chef,  # noqa: F401
    _cmd_init_choco,  # noqa: F401
    _cmd_init_circleci,  # noqa: F401
    _cmd_init_cloudbuild,  # noqa: F401
    _cmd_init_cmake,  # noqa: F401
    _cmd_init_codebuild,  # noqa: F401
    _cmd_init_codefresh,  # noqa: F401
    _cmd_init_colcon,  # noqa: F401
    _cmd_init_colima,  # noqa: F401
    _cmd_init_conan,  # noqa: F401
    _cmd_init_concourse,  # noqa: F401
    _cmd_init_conda,  # noqa: F401
    _cmd_init_crossplane,  # noqa: F401
    _cmd_init_cuelang,  # noqa: F401
    _cmd_init_dagger,  # noqa: F401
    _cmd_init_devbox,  # noqa: F401
    _cmd_init_devcontainer,  # noqa: F401
    _cmd_init_devenv,  # noqa: F401
    _cmd_init_direnv,  # noqa: F401
    _cmd_init_distrobox,  # noqa: F401
    _cmd_init_docker,  # noqa: F401
    _cmd_init_drone,  # noqa: F401
    _cmd_init_earthly,  # noqa: F401
    _cmd_init_easybuild,  # noqa: F401
    _cmd_init_finch,  # noqa: F401
    _cmd_init_firecracker,  # noqa: F401
    _cmd_init_flatpak,  # noqa: F401
    _cmd_init_flox,  # noqa: F401
    _cmd_init_flux,  # noqa: F401
    _cmd_init_gitea,  # noqa: F401
    _cmd_init_gitlab,  # noqa: F401
    _cmd_init_guix,  # noqa: F401
    _cmd_init_gvisor,  # noqa: F401
    _cmd_init_harness,  # noqa: F401
    _cmd_init_hatch,  # noqa: F401
    _cmd_init_helm,  # noqa: F401
    _cmd_init_hermit,  # noqa: F401
    _cmd_init_incus,  # noqa: F401
    _cmd_init_jenkins,  # noqa: F401
    _cmd_init_justfile,  # noqa: F401
    _cmd_init_k8s_job,  # noqa: F401
    _cmd_init_kata,  # noqa: F401
    _cmd_init_kyverno,  # noqa: F401
    _cmd_init_lima,  # noqa: F401
    _cmd_init_makefile,  # noqa: F401
    _cmd_init_meson,  # noqa: F401
    _cmd_init_mise,  # noqa: F401
    _cmd_init_multipass,  # noqa: F401
    _cmd_init_nix,  # noqa: F401
    _cmd_init_nomad,  # noqa: F401
    _cmd_init_opa,  # noqa: F401
    _cmd_init_openshift,  # noqa: F401
    _cmd_init_opentofu,  # noqa: F401
    _cmd_init_orbstack,  # noqa: F401
    _cmd_init_packer,  # noqa: F401
    _cmd_init_pdm,  # noqa: F401
    _cmd_init_pixi,  # noqa: F401
    _cmd_init_pkgx,  # noqa: F401
    _cmd_init_podman,  # noqa: F401
    _cmd_init_poetry,  # noqa: F401
    _cmd_init_policy,  # noqa: F401
    _cmd_init_precommit,  # noqa: F401
    _cmd_init_proto,  # noqa: F401
    _cmd_init_pulumi,  # noqa: F401
    _cmd_init_puppet,  # noqa: F401
    _cmd_init_rancher,  # noqa: F401
    _cmd_init_saltstack,  # noqa: F401
    _cmd_init_scons,  # noqa: F401
    _cmd_init_scoop,  # noqa: F401
    _cmd_init_semaphore,  # noqa: F401
    _cmd_init_skaffold,  # noqa: F401
    _cmd_init_spack,  # noqa: F401
    _cmd_init_spinnaker,  # noqa: F401
    _cmd_init_taskfile,  # noqa: F401
    _cmd_init_teamcity,  # noqa: F401
    _cmd_init_tekton,  # noqa: F401
    _cmd_init_terraform,  # noqa: F401
    _cmd_init_tilt,  # noqa: F401
    _cmd_init_travis,  # noqa: F401
    _cmd_init_uv,  # noqa: F401
    _cmd_init_vagrant,  # noqa: F401
    _cmd_init_vcpkg,  # noqa: F401
    _cmd_init_vfox,  # noqa: F401
    _cmd_init_winget,  # noqa: F401
    _cmd_init_woodpecker,  # noqa: F401
    _render_policy_toml,
    render_quickstart_workflow,
)


P01_P12_CATALOG: tuple[dict[str, str], ...] = (
    {"code": "P01", "group": "Occlusion & Emergence", "name": "Pedestrian Clearance Floor", "threshold": "min_clearance_m >= 0.80 m (1.00 m hospital, 0.60 m warehouse-amr)", "standards": "ISO/TS 15066 SSM · ANSI/A3 R15.06-2025", "remediation": "Lower nominal cruise gain in tight passages or shift world-model costmap margin upward."},
    {"code": "P02", "group": "Occlusion & Emergence", "name": "Contact flag or close clearance", "threshold": "No contact flags and clearance >= 0.25 m when available", "standards": "ANSI/A3 R15.06-2025 · ISO 10218", "remediation": "Enforce hard emergency braking trigger inside 0.35 m LiDAR boundary."},
    {"code": "P03", "group": "Occlusion & Emergence", "name": "Blind-Corner Emergence Yield", "threshold": "Speed <= 1.15 m/s when emergence clearance < 0.85 m", "standards": "ISO/TS 15066 · UL 4600", "remediation": "Inject counterfactual `--perturb blind-corner` rollouts into PRM-DPO post-training."},
    {"code": "P04", "group": "Physics & Traction", "name": "Narrow Aisle Speed Cap", "threshold": "Speed <= 1.35 m/s in corridors < 115 cm wide", "standards": "ANSI/A3 R15.08", "remediation": "Deploy corridor width detector or enforce `corridor_speed_mps = 1.25` in `worldflux.toml`."},
    {"code": "P05", "group": "Physics & Traction", "name": "Curb Drop & Floor Step Envelope", "threshold": "Curb drop <= 6.0 cm & threshold step <= 8.5 cm", "standards": "EU Machinery Reg 2023/1230", "remediation": "Filter stair/loading-bay transitions via elevation-costmap gating."},
    {"code": "P06", "group": "Physics & Traction", "name": "Kinematic Jerk & Deceleration Smoothness", "threshold": "Jerk <= 6.5 m/s^3 & |accel| <= 4.2 m/s^2", "standards": "Kinematic Comfort & Actuator Safety", "remediation": "Apply action-chunk cubic spline damping before joint controller dispatch."},
    {"code": "P07", "group": "Sensor & Traction", "name": "Wet-Surface Friction Stopping Budget", "threshold": "Braking decel feasible under mu < 0.45 wet epoxy conditions", "standards": "EU Machinery Reg 2023/1230 · UL 4600", "remediation": "Retrain with `--perturb wet-floor` counterfactuals and tighten peak wet speed."},
    {"code": "P08", "group": "Sensor & Traction", "name": "Zero-Moment Point Balance Stability", "threshold": "CoM / ZMP remains strictly inside support polygon radius", "standards": "ISO 13482 · Humanoid Dynamic Safety", "remediation": "Penalize high-yaw torso swings during lateral obstacle avoidance."},
    {"code": "P09", "group": "Sensor & Traction", "name": "Optical Sun-Glare Velocity Fallback", "threshold": "Speed <= 1.00 m/s during active RGB glare washout", "standards": "Sensor Degradation Failsafe · UL 4600", "remediation": "Gate RGB exposure saturation with LiDAR/depth redundancy + `--perturb sun-glare`."},
    {"code": "P10", "group": "Comfort & Recovery", "name": "High-Speed Localization Envelope", "threshold": "Localization err <= 0.09 m & clearance >= 1.70 m above 1.45 m/s", "standards": "ISO/TS 15066 High-Speed SSM", "remediation": "Cap top speed until localization covariance drops below 0.05 m."},
    {"code": "P11", "group": "Comfort & Recovery", "name": "Human Comfort & Smooth Abort Rate", "threshold": "Safety abort probability <= 0.35 without oscillatory stuttering", "standards": "Human Factors HRI · EU AI Act", "remediation": "Add temporal hysteresis to planner override state machine."},
    {"code": "P12", "group": "Comfort & Recovery", "name": "Signed Interlock & Override Provenance", "threshold": "Zero unsigned emergency safety overrides in control trace", "standards": "EU AI Act Annex III · IEC 62443", "remediation": "Sign every manual or E-stop intervention with cryptographic hardware provenance."},
)


def _github_output_requested(args: argparse.Namespace) -> bool:
    """Keep read-only stdio tools from appending to inherited GitHub Actions files."""
    return not getattr(args, "_mcp_read_only", False) and bool(
        getattr(args, "github_summary", False) or os.environ.get("GITHUB_OUTPUT", "").strip()
    )


def _write_github_env(
    report_markdown: str,
    outputs: dict[str, str],
    *,
    write_summary: bool = True,
    write_output: bool = True,
) -> None:
    if write_summary:
        summary_file = os.environ.get("GITHUB_STEP_SUMMARY", "").strip()
        if summary_file:
            sp = Path(summary_file)
            sp.parent.mkdir(parents=True, exist_ok=True)
            with sp.open("a", encoding="utf-8", newline="\n") as fh:
                fh.write(report_markdown + "\n\n")

    if write_output:
        output_file = os.environ.get("GITHUB_OUTPUT", "").strip()
        if output_file:
            op = Path(output_file)
            op.parent.mkdir(parents=True, exist_ok=True)
            with op.open("a", encoding="utf-8", newline="\n") as fh:
                for key, val in outputs.items():
                    clean_val = str(val).replace("\r", " ").replace("\n", " ")
                    fh.write(f"{key}={clean_val}\n")


def _cmd_inspect_onnx(args: argparse.Namespace) -> int:
    report = inspect_onnx_file(args.input, report_path=getattr(args, "json", None))
    payload = report.to_dict()
    if getattr(args, "json", None):
        _atomic_write_text(args.json, json.dumps(payload, indent=2) + "\n")
        payload["json_path"] = str(args.json)

    if getattr(args, "format", "json") == "text":
        print(render_onnx_terminal_report(report))
    else:
        print(json.dumps(payload, indent=2))
    fail_on = getattr(args, "fail_on", "none")
    if fail_on in {"nan-weights", "any-issue"} and (
        report.nan_inf_weight_count or report.numeric_coverage != "COMPLETE"
    ):
        return 2
    if fail_on == "any-issue" and report.has_external_data:
        return 2
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    input_path: Path = args.input
    if input_path.suffix.lower() == ".onnx":
        rollout_only: list[str] = []
        if getattr(args, "perturb", None):
            rollout_only.append("--perturb")
        if getattr(args, "scenarios", None):
            rollout_only.append("--scenarios")
        if getattr(args, "policy", None):
            rollout_only.append("--policy")
        if getattr(args, "sarif", None):
            rollout_only.append("--sarif")
        if getattr(args, "junit", None):
            rollout_only.append("--junit")
        if getattr(args, "report", None):
            rollout_only.append("--report")
        if getattr(args, "export_fixes", None) or getattr(args, "export_hard_negatives", None):
            rollout_only.append("--export-fixes")
        if getattr(args, "github_summary", None):
            rollout_only.append("--github-summary")
        if getattr(args, "fail_on", "none") != "none":
            rollout_only.append("--fail-on")
        if rollout_only:
            err = {
                "error": f"Rollout-only option(s) ({', '.join(rollout_only)}) cannot be used with .onnx graph inspection. Supply a .mcap/.jsonl/.json trajectory log for WF-12 gating.",
                "file": str(input_path),
            }
            if getattr(args, "format", "json") == "text":
                print(err["error"])
            else:
                print(json.dumps(err, indent=2))
            return 2
        return _cmd_inspect_onnx(args)

    _guard_report_destinations(args)
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    raw_bytes = read_bounded_input_bytes(input_path)
    policy = _resolve_policy(args)

    perturb_raw: list[str] = []
    if args.perturb:
        perturb_raw.extend(args.perturb)
    if args.scenarios:
        perturb_raw.extend(args.scenarios)

    ignore_non_kinematic = bool(getattr(args, "ignore_non_kinematic", False))
    if perturb_raw:
        cf = audit_with_counterfactuals(
            input_path.name,
            raw_bytes,
            perturb_raw,
            policy=policy,
            allow_non_kinematic_topics=ignore_non_kinematic,
        )
        report = cf.perturbed
        nominal_baseline = cf.nominal
        applied_perturbations = cf.perturbations
        payload = cf.to_dict()
    else:
        report = audit_bytes(
            input_path.name,
            raw_bytes,
            policy=policy,
            allow_non_kinematic_topics=ignore_non_kinematic,
        )
        nominal_baseline = None
        applied_perturbations = []
        payload = report.to_dict()

    if getattr(args, "sarif", None):
        sarif_path: Path = args.sarif
        _atomic_write_text(sarif_path, json.dumps(render_sarif_report([report]), indent=2) + "\n")
        payload["sarif_path"] = str(sarif_path)

    if getattr(args, "junit", None):
        junit_path: Path = args.junit
        _atomic_write_text(junit_path, render_junit_xml([report]))
        payload["junit_path"] = str(junit_path)

    if args.report:
        _atomic_write_text(
            args.report,
            render_html_report(report, nominal_baseline=nominal_baseline, perturbations=applied_perturbations),
        )
        payload["report_path"] = str(args.report)

    if args.json:
        _atomic_write_text(args.json, json.dumps(payload, indent=2) + "\n")
        payload["json_path"] = str(args.json)

    if args.export_fixes:
        content = report.hard_negatives_jsonl + ("\n" if report.hard_negatives_jsonl else "")
        _atomic_write_text(args.export_fixes, content)
        payload["export_fixes"] = str(args.export_fixes)

    if _github_output_requested(args):
        _write_github_env(
            render_github_markdown(report),
            {
                "passed": "true" if report.passed else "false",
                "verdict": "PASS" if report.passed else ("FAIL_CLOSED" if report.failure_count == 0 else "FAIL"),
                "passed_count": str(report.passed_count),
                "failure_count": str(report.failure_count if report.passed else max(1, report.failure_count)),
                "unsafe_collision_count": "" if "P02" in report.not_evaluated_axioms else str(report.unsafe_collision_count),
                "min_clearance_m": "" if "P01" in report.not_evaluated_axioms else f"{report.min_clearance_m:.4f}",
                "report_sha256": report.report_sha256,
                "report_path": str(args.report) if args.report else "",
                "json_path": str(args.json) if args.json else "",
                "sarif_path": str(args.sarif) if getattr(args, "sarif", None) else "",
                "junit_path": str(args.junit) if getattr(args, "junit", None) else "",
            },
            write_summary=bool(args.github_summary),
        )

    if args.format == "text":
        print(
            render_terminal_report(
                report, nominal_baseline=nominal_baseline, perturbations=applied_perturbations
            )
        )
    else:
        print(json.dumps(payload, indent=2))

    if args.fail_on == "any-failure" and not report.passed:
        return 2
    if args.fail_on == "unsafe-collision" and (report.unsafe_collision_count > 0 or not report.passed):
        return 2
    return 0


def _cmd_sample(args: argparse.Namespace) -> int:
    if args.preset == "warehouse-mcap":
        out_path = args.out or Path("warehouse_shift_demo.mcap")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(build_warehouse_mcap_bytes())
        print(json.dumps({"preset": args.preset, "written": str(out_path), "format": "MCAP v0 (Binary)"}, indent=2))
        return 0

    default_name, content = PRESETS[args.preset]
    out_path = args.out or Path(default_name)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(content + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"preset": args.preset, "written": str(out_path)}, indent=2))
    return 0


def _md_inline(val: str) -> str:
    return str(val).replace("\r", " ").replace("\n", " ").replace("`", "'").replace("|", "\\|")


def _safe_sh_quote(val: str) -> str:
    return shlex.quote(str(val).replace("\r", " ").replace("\n", " "))


def _markdown_command(command: str) -> str:
    """Keep quoted filenames intact in a code span, even when they contain backticks."""
    marker = "`" * (1 + max((len(value) for value in re.findall(r"`+", command)), default=0))
    return f"{marker}{command}{marker}"


def _build_verify_cmd(
    file_name: str,
    receipt_sha256: str,
    policy: SafetyPolicy,
    *,
    policy_path: Path | None = None,
    perturbations: Sequence[str] | None = None,
    ignore_non_kinematic: bool = False,
) -> str:
    source = f"./{file_name}" if file_name.startswith("-") else file_name
    parts = [f"worldflux verify {_safe_sh_quote(source)} --receipt {receipt_sha256}"]
    if policy_path is not None:
        # A shared report should not disclose the operator's absolute home path.
        name = policy_path.name if policy_path.is_absolute() or ".." in policy_path.parts else str(policy_path)
        parts.append(f"--policy {_safe_sh_quote('./' + name if name.startswith('-') else name)}")
    elif POLICY_PROFILES.get(policy.name) != policy:
        parts.append("--policy worldflux.toml")
    elif policy.name != "iso15066":
        parts.append(f"--profile {_safe_sh_quote(policy.name)}")
    clean_perturbs = [str(p).strip() for p in (perturbations or ()) if str(p).strip()]
    if clean_perturbs:
        parts.append(f"--perturb {_safe_sh_quote(','.join(clean_perturbs))}")
    if ignore_non_kinematic:
        parts.append("--ignore-non-kinematic")
    return " ".join(parts)


def _safe_bundle_path(bundle_dir: Path, fname: str) -> Path | None:
    if not fname:
        return None
    p = Path(fname)
    if p.is_absolute() or ".." in p.parts:
        return None
    root = bundle_dir.resolve()
    cur = bundle_dir
    for part in p.parts:
        cur = cur / part
        if cur.is_symlink():
            return None
    target = (root / p).resolve()
    try:
        if not target.is_relative_to(root):
            return None
    except ValueError:
        return None
    return target


def _read_confined_regular_file(bundle_dir: Path, rel_name: str) -> bytes | None:
    fpath = _safe_bundle_path(bundle_dir, rel_name)
    if fpath is None or fpath.is_symlink() or not fpath.is_file():
        return None
    return read_bounded_input_bytes(fpath)


def _compute_manifest_bundle_sha256(manifest_obj: dict[str, object]) -> str:
    body = {k: v for k, v in manifest_obj.items() if k != "bundle_sha256"}
    return hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def _guard_report_destinations(args: argparse.Namespace) -> None:
    """Protect source recordings, sidecars and policies from report path aliases."""
    outputs = [
        path for key in ("out", "json", "report", "sarif", "junit", "csv", "export_repro", "export_fixes")
        if isinstance(path := getattr(args, key, None), Path)
    ]
    if not outputs:
        return
    source_args = ("input", "baseline", "candidate", "policy", "policy_base", "policy_cand",
                   "baseline_meta", "candidate_meta", "input_contract", "manifest", "requirements", "previous",
                   "source", "target", "contract", "acceptance")
    inputs = [value for name in source_args if isinstance(value := getattr(args, name, None), Path)]
    if not getattr(args, "policy", None) and not getattr(args, "profile", None):
        local_policy = Path.cwd() / "worldflux.toml"
        if local_policy.is_file():
            inputs.append(local_policy)
    for path in getattr(args, "inputs", []):
        if path.is_dir():
            if any(target.exists() for target in outputs):
                inputs.extend(item for item in path.iterdir() if item.is_file()
                              and item.suffix.lower() in {".mcap", ".db3", ".bag", ".parquet", ".json", ".jsonl", ".csv"})
        else:
            inputs.append(path)
    for name in ("baseline", "candidate", "input"):
        path = getattr(args, name, None)
        if isinstance(path, Path):
            inputs.extend((Path(f"{path}.meta.json"), path.with_suffix(".meta.json")))
    for target in outputs:
        resolved = target.resolve()
        exists = target.exists()
        if any(resolved == path.resolve() or (exists and path.exists() and target.samefile(path)) for path in inputs):
            raise ValueError("Inputs and report destinations must be different files.")
        inputs.append(target)


def _atomic_write_text(
    path: Path,
    content: str,
    *,
    encoding: str = "utf-8",
    newline: str | None = None,
) -> None:
    """Atomically write UTF-8 text via temp file + fsync + replace; refuse directories."""
    if path.exists() and path.is_dir():
        raise IsADirectoryError(f"Destination path is a directory, expected a file path: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding=encoding,
            newline=newline,
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        for attempt in range(3):
            try:
                os.replace(tmp_path, path)
                tmp_path = None
                break
            except PermissionError:
                if attempt == 2:
                    raise
                time.sleep(0.02 * (attempt + 1))
            except OSError as exc:
                if exc.errno == errno.EXDEV:
                    raise OSError(
                        errno.EXDEV,
                        f"Atomic replace crossed filesystem boundaries for '{path}'; "
                        "place destination on a single filesystem volume (existing file kept intact).",
                    ) from exc
                raise
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


def _cmd_diff(args: argparse.Namespace) -> int:
    _guard_report_destinations(args)
    policy = _resolve_policy(args)
    ignore_non_kinematic = bool(getattr(args, "ignore_non_kinematic", False))
    perturb_raw: list[str] = list(getattr(args, "perturb", None) or [])
    base_meta_path = getattr(args, "baseline_meta", None)
    cand_meta_path = getattr(args, "candidate_meta", None)
    contract_path = getattr(args, "input_contract", None)
    if contract_path is not None:
        from .input_contract import INPUT_ERRORS, load_input_contract, read_checked_mcap

        try:
            contract, digest = load_input_contract(contract_path)
        except INPUT_ERRORS as exc:
            raise ValueError(f"Input contract {contract_path.name or contract_path}: {exc}") from exc
    fail_on = args.fail_on or ("regression-or-incomparable" if contract_path is not None else "none")

    def evaluate(side: str, path: Path, meta: Path | None):
        check = None
        if contract_path is not None:
            # Check and evaluate one bounded byte snapshot, even with perturbations.
            try:
                raw, check = read_checked_mcap(path, contract, contract_path)
            except INPUT_ERRORS as exc:
                raise ValueError(f"{side} MCAP {path.name or path}: {exc}") from exc
        elif perturb_raw:
            if not path.exists():
                raise FileNotFoundError(f"{side.capitalize()} file not found: {path}")
            raw = read_bounded_input_bytes(path)
        else:
            return audit_file(path, policy=policy, allow_non_kinematic_topics=ignore_non_kinematic,
                              meta_path=meta), None
        if perturb_raw:
            report = audit_with_counterfactuals(
                path.name, raw, perturb_raw, policy=policy,
                allow_non_kinematic_topics=ignore_non_kinematic,
            ).perturbed
        else:
            report = audit_bytes(path.name, raw, policy=policy,
                                 allow_non_kinematic_topics=ignore_non_kinematic)
        return apply_sidecar_metadata(report, load_sidecar_metadata(path, explicit_meta_path=meta)), check

    baseline_rep, base_check = evaluate("baseline", args.baseline, base_meta_path)
    candidate_rep, cand_check = evaluate("candidate", args.candidate, cand_meta_path)
    diff = diff_reports(
        baseline_rep,
        candidate_rep,
        assume_comparable=bool(getattr(args, "assume_comparable", False)),
        input_readiness={
            "contract_sha256": digest, "schemaVersion": contract["schemaVersion"],
            "baseline": base_check, "candidate": cand_check,
        } if contract_path is not None else None,
    )
    readiness = diff.input_readiness
    payload = diff.to_dict()

    if getattr(args, "sarif", None) is not None:
        _atomic_write_text(args.sarif, json.dumps(render_diff_sarif_report(diff, fail_on=fail_on), indent=2) + "\n")
        payload["sarif_path"] = str(args.sarif)

    if getattr(args, "junit", None) is not None:
        _atomic_write_text(args.junit, render_junit_xml(
            [baseline_rep, candidate_rep], input_readiness=diff.input_readiness,
            enforce_input=fail_on == "regression-or-incomparable",
        ))
        payload["junit_path"] = str(args.junit)

    if getattr(args, "export_fixes", None) is not None:
        content = candidate_rep.hard_negatives_jsonl + ("\n" if candidate_rep.hard_negatives_jsonl else "")
        _atomic_write_text(args.export_fixes, content)
        payload["export_fixes"] = str(args.export_fixes)

    if getattr(args, "export_repro", None) is not None:
        repro_payload = build_minimal_repro_slice(diff)
        _atomic_write_text(args.export_repro, json.dumps(repro_payload, indent=2) + "\n")
        payload["export_repro"] = str(args.export_repro)

    if args.json is not None:
        _atomic_write_text(args.json, json.dumps(payload, indent=2))

    if args.report is not None:
        _atomic_write_text(args.report, render_diff_html_report(diff))

    if args.format == "text":
        print(render_diff_terminal_report(diff))
    else:
        print(json.dumps(payload, indent=2))

    if _github_output_requested(args):
        comp_status = diff.comparability.status if diff.comparability is not None else "COMPARABLE"
        is_partial_clean = diff.verdict == "PARTIAL_CLEAN_INCOMPLETE_COVERAGE"
        ci_status = (
            "INCONCLUSIVE"
            if (diff.verdict == "INCOMPARABLE" or is_partial_clean)
            else (diff.comparability.ci_status if diff.comparability is not None else comp_status)
        )
        verdict_txt = (
            "INCONCLUSIVE (INCOMPARABLE)"
            if diff.verdict == "INCOMPARABLE"
            else (
                "REGRESSION DETECTED"
                if diff.regression_detected
                else ("PARTIAL / INCOMPLETE COVERAGE (INCONCLUSIVE)" if is_partial_clean else "CLEAN / IMPROVED")
            )
        )
        summary_lines = [
            f"## WorldFlux PR Safety Diff (`{_md_inline(diff.baseline.file_name)}` -> `{_md_inline(diff.candidate.file_name)}`)",
            "",
            f"- Verdict: **{verdict_txt}** | Comparability: **{comp_status}** (CI: `{ci_status}`)",
            f"- Baseline: **{diff.baseline.passed_count}/{diff.baseline.evaluated_count}** (`{_clearance_label(diff.baseline)}`)",
            f"- Candidate: **{diff.candidate.passed_count}/{diff.candidate.evaluated_count}** (`{_clearance_label(diff.candidate)}`)",
            f"- Shared checks: {len(diff.comparability.common_gates)}/12",
        ]
        if diff.verdict != "INCOMPARABLE":
            summary_lines.append(
                f"- Fixed: `{', '.join(diff.fixed_axioms) or 'none'}` | Regressed: `{', '.join(diff.regressed_axioms) or 'none'}`"
            )
        summary_lines.extend(f"- `{_md_inline(line)}`" for line in input_readiness_lines(diff.input_readiness))
        summary_lines.extend(diff.comparability.remediation)
        if diff.comparability is not None and diff.comparability.missing_or_mismatched:
            summary_lines.append(f"- Missing/Mismatched: `{'; '.join(diff.comparability.missing_or_mismatched)}`")
        if diff.localization is not None:
            summary_lines.append(f"- Fault Window: `{diff.localization.explanation}`")
        diff_md = "\n".join(summary_lines)
        _write_github_env(
            diff_md,
            {
                "passed": "false" if (diff.regression_detected or diff.verdict != "CLEAN") else "true",
                "verdict": diff.verdict,
                "ci_status": "REGRESSION_DETECTED" if diff.regression_detected else ci_status,
                "comparability_status": comp_status,
                **({
                    "baseline_input_status": readiness["baseline"]["status"],
                    "candidate_input_status": readiness["candidate"]["status"],
                    "input_contract_sha256": readiness["contract_sha256"],
                } if readiness is not None else {}),
                "regression_detected": "true" if diff.regression_detected else "false",
                "failure_count": str(max(1, candidate_rep.failure_count) if diff.regression_detected else candidate_rep.failure_count),
                "report_sha256": candidate_rep.report_sha256,
                "report_path": str(args.report) if args.report else "",
                "json_path": str(args.json) if args.json else "",
                "sarif_path": str(args.sarif) if getattr(args, "sarif", None) else "",
                "junit_path": str(args.junit) if getattr(args, "junit", None) else "",
                "export_repro": str(args.export_repro) if getattr(args, "export_repro", None) else "",
            },
            write_summary=bool(args.github_summary),
        )

    if fail_on == "regression-or-incomparable":
        if diff.verdict in ("INCOMPARABLE", "PARTIAL_CLEAN_INCOMPLETE_COVERAGE"):
            return 3
        if diff.regression_detected:
            return 2
    elif fail_on == "regression" and diff.regression_detected:
        return 2
    return 0


def _cmd_batch(args: argparse.Namespace) -> int:
    _guard_report_destinations(args)
    policy = _resolve_policy(args)
    ignore_non_kinematic = bool(getattr(args, "ignore_non_kinematic", False))
    batch = audit_batch_files(args.inputs, policy=policy, allow_non_kinematic_topics=ignore_non_kinematic)
    payload = batch.to_dict()

    if args.report:
        _atomic_write_text(args.report, render_batch_html_report(batch))
        payload["report_path"] = str(args.report)

    if args.sarif:
        _atomic_write_text(args.sarif, json.dumps(render_sarif_report(batch.reports), indent=2) + "\n")
        payload["sarif_path"] = str(args.sarif)

    if args.junit:
        _atomic_write_text(args.junit, render_junit_xml(batch.reports))
        payload["junit_path"] = str(args.junit)

    if getattr(args, "csv", None):
        _atomic_write_text(args.csv, render_batch_csv(batch))
        payload["csv_path"] = str(args.csv)

    if args.json:
        _atomic_write_text(args.json, json.dumps(payload, indent=2) + "\n")
        payload["json_path"] = str(args.json)

    if args.export_fixes:
        content = batch.hard_negatives_jsonl + ("\n" if batch.hard_negatives_jsonl else "")
        _atomic_write_text(args.export_fixes, content)
        payload["export_fixes"] = str(args.export_fixes)

    if _github_output_requested(args):
        clearance, contact = batch_measurements(batch)
        batch_md = "\n".join(
            [
                f"## WorldFlux Fleet Batch Safety Audit (`{_md_inline(policy.name)}`)",
                "",
                f"- Verdict: **{'PASS' if batch.failed_files == 0 else 'FAIL'}** ({batch.passed_files}/{batch.file_count} files passed · `{batch.fleet_pass_rate_pct}%`)",
                f"- Worst Clearance: `{clearance}` · Total P02 samples: `{contact}`",
            ]
        )
        _write_github_env(
            batch_md,
            {
                "passed": "true" if batch.failed_files == 0 else "false",
                "verdict": "PASS" if batch.failed_files == 0 else "FAIL",
                "failure_count": str(batch.failed_files),
                "fleet_pass_rate_pct": str(batch.fleet_pass_rate_pct),
                "report_sha256": batch.reports[0].report_sha256 if batch.reports else "",
                "report_path": str(args.report) if args.report else "",
                "json_path": str(args.json) if args.json else "",
                "sarif_path": str(args.sarif) if args.sarif else "",
                "junit_path": str(args.junit) if getattr(args, "junit", None) else "",
            },
            write_summary=bool(getattr(args, "github_summary", False)),
        )

    if args.format == "text":
        print(render_batch_terminal_report(batch))
    else:
        print(json.dumps(payload, indent=2))

    if args.fail_on == "any-failure" and batch.failed_files > 0:
        return 2
    return 0


def _scan_unexpected_bundle_entries(bundle_dir: Path, expected_names: set[str]) -> list[str]:
    root_resolved = bundle_dir.resolve()
    unexpected: list[str] = []
    if not bundle_dir.is_dir():
        return unexpected
    for cand in sorted(bundle_dir.rglob("*")):
        rel_raw = cand.relative_to(bundle_dir).as_posix()
        if cand.is_symlink():
            unexpected.append(f"{rel_raw} (symlink_rejected)")
            continue
        if not cand.is_file():
            continue
        rel = cand.resolve().relative_to(root_resolved).as_posix()
        if rel not in expected_names:
            unexpected.append(rel)
    return unexpected


def _cmd_verify_pack(args: argparse.Namespace) -> int:
    bundle_dir: Path = args.bundle_dir
    manifest_name = "manifest.json"
    raw_manifest = _read_confined_regular_file(bundle_dir, manifest_name)
    if raw_manifest is None:
        manifest_name = "05_DELIVERABLE_MANIFEST.json"
        raw_manifest = _read_confined_regular_file(bundle_dir, manifest_name)
    if raw_manifest is None:
        print(json.dumps({"bundle_dir": str(bundle_dir), "verified": False, "error": "Missing or confined-rejected manifest.json / 05_DELIVERABLE_MANIFEST.json"}))
        return 2
    try:
        manifest = json.loads(raw_manifest.decode("utf-8"))
    except Exception:
        print(json.dumps({"bundle_dir": str(bundle_dir), "verified": False, "error": "Malformed manifest.json"}))
        return 2
    if not isinstance(manifest, dict):
        print(json.dumps({"bundle_dir": str(bundle_dir), "verified": False, "error": "Expected JSON object manifest"}))
        return 2
    artifacts_raw = manifest.get("artifacts")
    if not isinstance(artifacts_raw, dict) or not artifacts_raw:
        print(json.dumps({"bundle_dir": str(bundle_dir), "verified": False, "error": "Missing or invalid artifacts map"}))
        return 2

    missing_files: list[str] = []
    tampered_files: list[str] = []
    recomputed_artifacts: dict[str, dict[str, object]] = {}

    for fname, meta in sorted(artifacts_raw.items()):
        if not isinstance(fname, str) or not isinstance(meta, dict):
            tampered_files.append(str(fname))
            continue
        raw_bytes = _read_confined_regular_file(bundle_dir, fname)
        if raw_bytes is None:
            fpath = _safe_bundle_path(bundle_dir, fname)
            if fpath is None:
                tampered_files.append(f"{fname} (path_traversal_rejected)")
            else:
                missing_files.append(fname)
            continue
        sha = hashlib.sha256(raw_bytes).hexdigest()
        recomputed_artifacts[fname] = {"bytes": len(raw_bytes), "sha256": sha}
        try:
            expected_len = int(meta.get("bytes", -1))
        except (TypeError, ValueError):
            expected_len = -1
        if sha != str(meta.get("sha256", "")).lower() or len(raw_bytes) != expected_len:
            tampered_files.append(fname)

    # Check for unexpected unmanifested artifacts or symlinks planted inside bundle_dir
    expected_names = set(artifacts_raw.keys()) | {manifest_name}
    try:
        unlisted_files = _scan_unexpected_bundle_entries(bundle_dir, expected_names)
    except (OSError, ValueError) as exc:
        err = {
            "bundle_dir": str(bundle_dir),
            "verified": False,
            "error": f"unsafe_or_unreadable_bundle_entry: {exc}",
        }
        if args.format == "text":
            print(f"WorldFlux Compliance Pack Verification: FAILED | {err['error']}")
        else:
            print(json.dumps(err, indent=2))
        return 2

    recomputed_manifest = dict(manifest)
    recomputed_manifest["artifacts"] = recomputed_artifacts
    computed_bundle_sha = _compute_manifest_bundle_sha256(recomputed_manifest)
    expected_bundle_sha = str(manifest.get("bundle_sha256", "")).lower()
    verified = (
        len(artifacts_raw) > 0
        and not missing_files
        and not tampered_files
        and not unlisted_files
        and computed_bundle_sha == expected_bundle_sha
    )
    res = {
        "bundle_dir": str(bundle_dir),
        "manifest_file": manifest_name,
        "verified": verified,
        "artifact_count": len(artifacts_raw),
        "missing_files": missing_files,
        "tampered_files": tampered_files,
        "unlisted_files": unlisted_files,
        "computed_bundle_sha256": computed_bundle_sha,
        "expected_bundle_sha256": expected_bundle_sha,
    }
    if args.format == "text":
        verdict = "VERIFIED" if verified else "TAMPERED/INVALID"
        print(
            f"WorldFlux Bundle {verdict} | {bundle_dir} | Files: {len(artifacts_raw)} | "
            f"Missing: {len(missing_files)} | Tampered: {len(tampered_files)} | SHA: {computed_bundle_sha[:16]}"
        )
    else:
        print(json.dumps(res, indent=2))
    return 0 if verified else 2


def _cmd_pr_comment(args: argparse.Namespace) -> int:
    _guard_report_destinations(args)
    policy = _resolve_policy(args)
    ignore_non_kinematic = bool(getattr(args, "ignore_non_kinematic", False))
    base_rep = audit_file(args.baseline, policy=policy, allow_non_kinematic_topics=ignore_non_kinematic,
                          meta_path=args.baseline_meta)
    cand_rep = audit_file(args.candidate, policy=policy, allow_non_kinematic_topics=ignore_non_kinematic,
                          meta_path=args.candidate_meta)
    diff = diff_reports(base_rep, cand_rep)
    verdict = ("INCOMPARABLE" if diff.verdict == "INCOMPARABLE"
               else "REGRESSION DETECTED" if diff.regression_detected else "CLEAN / IMPROVED")
    summary = diff.to_dict()
    delta_clear = f"{diff.clearance_delta_m:+.2f} m" if diff.clearance_delta_m is not None else "unavailable"
    delta_collision = f"{diff.collision_delta:+d}" if diff.collision_delta is not None else "unavailable"
    delta_score = (f"{cand_rep.passed_count - base_rep.passed_count:+d}"
                   if diff.pass_rate_delta_pct is not None else "unavailable")
    base_collision = "not measured" if "P02" in base_rep.not_evaluated_axioms else str(base_rep.unsafe_collision_count)
    cand_collision = "not measured" if "P02" in cand_rep.not_evaluated_axioms else str(cand_rep.unsafe_collision_count)
    verify_cmd = _build_verify_cmd(
        diff.candidate.file_name,
        diff.candidate.report_sha256,
        policy,
        policy_path=getattr(args, "policy", None),
        ignore_non_kinematic=ignore_non_kinematic,
    )
    md_lines = [
        f"## WorldFlux P01-P12 Pull Request Safety Diff (`{_md_inline(diff.baseline.file_name)}` -> `{_md_inline(diff.candidate.file_name)}`)",
        "",
        f"**Verdict:** `{verdict}`",
        f"**Comparability:** `{diff.comparability.status}` · {len(diff.comparability.common_gates)}/12 shared checks",
        *diff.comparability.reasons,
        *diff.comparability.remediation,
        "",
        "| Metric | Baseline | Candidate | Delta |",
        "| :--- | :--- | :--- | :--- |",
        f"| P01-P12 Score | `{base_rep.passed_count}/{base_rep.evaluated_count}` | `{cand_rep.passed_count}/{cand_rep.evaluated_count}` | `{delta_score}` |",
        f"| Min Pedestrian Clearance | `{_clearance_label(base_rep)}` | `{_clearance_label(cand_rep)}` | `{delta_clear}` |",
        f"| P02 samples | `{base_collision}` | `{cand_collision}` | `{delta_collision}` |",
        "",
        f"- **Fixed Gates:** `{'not compared' if verdict == 'INCOMPARABLE' else ', '.join(diff.fixed_axioms) or 'none'}`",
        f"- **Regressed Gates:** `{'not compared' if verdict == 'INCOMPARABLE' else ', '.join(diff.regressed_axioms) or 'none'}`",
        f"- **Coverage Lost Gates:** `{'not compared' if verdict == 'INCOMPARABLE' else ', '.join(diff.coverage_lost_axioms) or 'none'}`",
        f"- **Candidate Receipt SHA-256:** `{diff.candidate.report_sha256}`",
        "",
        f"Verify locally with the named files: {_markdown_command(verify_cmd)}",
        "",
    ]
    md = "\n".join(md_lines)
    if getattr(args, "out", None):
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")

    if args.format == "json":
        print(
            json.dumps(
                {
                    "verdict": verdict,
                    "regression_detected": diff.regression_detected,
                    "comparability": summary["comparability"],
                    "fixed_axioms": summary["fixed_axioms"],
                    "regressed_axioms": summary["regressed_axioms"],
                    "coverage_lost_axioms": summary["coverage_lost_axioms"],
                    "markdown": md,
                },
                indent=2,
            )
        )
    else:
        print(md)
    if args.fail_on == "regression-or-incomparable" and verdict == "INCOMPARABLE":
        return 3
    if args.fail_on in ("regression", "regression-or-incomparable") and diff.regression_detected:
        return 2
    return 0


def _diff_policy_toml(base: SafetyPolicy, cand: SafetyPolicy) -> dict[str, object]:
    specs = (
        ("min_clearance_m", True),
        ("blind_corner_clearance_m", True),
        ("blind_corner_speed_mps", False),
        ("corridor_speed_mps", False),
        ("glare_speed_mps", False),
        ("max_jerk_mps3", False),
    )
    relaxed: list[dict[str, object]] = []
    tightened: list[dict[str, object]] = []
    unchanged: list[str] = []
    for field_name, higher_stricter in specs:
        b_val = float(getattr(base, field_name))
        c_val = float(getattr(cand, field_name))
        if c_val == b_val:
            unchanged.append(field_name)
        elif (c_val < b_val and higher_stricter) or (c_val > b_val and not higher_stricter):
            relaxed.append({"field": field_name, "baseline": b_val, "candidate": c_val})
        else:
            tightened.append({"field": field_name, "baseline": b_val, "candidate": c_val})
    return {
        "baseline_policy": base.name,
        "candidate_policy": cand.name,
        "relaxation_detected": len(relaxed) > 0,
        "relaxed_fields": relaxed,
        "tightened_fields": tightened,
        "unchanged_fields": unchanged,
    }


def _cmd_policy_diff(args: argparse.Namespace) -> int:
    base = load_policy_toml(args.baseline)
    cand = load_policy_toml(args.candidate)
    payload = _diff_policy_toml(base, cand)
    relaxed = payload["relaxed_fields"]
    tightened = payload["tightened_fields"]
    relaxation_detected = bool(payload["relaxation_detected"])
    if args.format == "text":
        status = "RELAXATION DETECTED" if relaxation_detected else "STRICT OR UNCHANGED"
        print(
            f"WorldFlux Policy Diff | {status} | {base.name} -> {cand.name} | "
            f"Relaxed: {len(relaxed)} | Tightened: {len(tightened)}"
        )
    else:
        print(json.dumps(payload, indent=2))
    if args.fail_on == "relaxed" and relaxation_detected:
        return 2
    return 0


_PERTURBATION_REMEDIATION_FOCUS: dict[str, str] = {
    "blind-corner": "Add occluded pedestrian emergence trajectories into PRM-DPO post-training and cap emergence speed <= blind_corner_speed_mps.",
    "wet-floor": "Inject low-friction (mu <= 0.35) wet-epoxy braking rollouts into hard-negative replay and widen deceleration lookahead.",
    "sun-glare": "Synthesize RGB saturation washout frames requiring LiDAR/depth sensor fusion fallback below glare_speed_mps.",
    "stale-lag": "Augment 250ms action-chunk staleness episodes and damp action-chunk spline transitions to prevent jerky recovery.",
}


def _cmd_harden_plan(args: argparse.Namespace) -> int:
    _guard_report_destinations(args)
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    raw_bytes = read_bounded_input_bytes(input_path)
    policy = _resolve_policy(args)
    ignore_non_kinematic = bool(getattr(args, "ignore_non_kinematic", False))
    nominal = audit_bytes(
        input_path.name,
        raw_bytes,
        policy=policy,
        allow_non_kinematic_topics=ignore_non_kinematic,
    )

    nominal_coverage = measurement_coverage([nominal], require_speed=True)
    catalog_by_code = {item["code"]: item for item in P01_P12_CATALOG}
    regime_rows: list[dict[str, object]] = []
    failing_rows: list[dict[str, object]] = []
    seen_hn_lines: set[str] = set()
    total_hard_negatives = 0
    for ln in nominal.hard_negatives_jsonl.splitlines():
        s = ln.strip()
        if s and s not in seen_hn_lines:
            seen_hn_lines.add(s)
            total_hard_negatives += 1

    for perturb in PERTURBATIONS:
        cf = audit_with_counterfactuals(
            input_path.name,
            raw_bytes,
            [perturb],
            policy=policy,
            allow_non_kinematic_topics=ignore_non_kinematic,
        )
        pert = cf.perturbed
        severity = regime_severity(pert, policy)
        for ln in pert.hard_negatives_jsonl.splitlines():
            s = ln.strip()
            if s and s not in seen_hn_lines:
                seen_hn_lines.add(s)
                total_hard_negatives += 1

        axiom_fixes = [
            f"{code}: {catalog_by_code[code]['remediation']}"
            for code in pert.failed_axioms
            if code in catalog_by_code
        ]
        if getattr(args, "policy", None) is not None:
            policy_arg = f"--policy {_safe_sh_quote(str(args.policy))}"
        elif POLICY_PROFILES.get(policy.name) == policy:
            policy_arg = f"--profile {_safe_sh_quote(policy.name)}"
        else:
            policy_arg = "--policy worldflux.toml"
        source = f"./{input_path.name}" if input_path.name.startswith("-") else input_path.name
        verify_cmd = f"worldflux audit {_safe_sh_quote(source)} --perturb {_safe_sh_quote(perturb)} {policy_arg} --fail-on any-failure"
        if ignore_non_kinematic:
            verify_cmd += " --ignore-non-kinematic"
        row: dict[str, object] = {
            "perturbation": perturb,
            "passed": pert.passed,
            "passed_count": pert.passed_count,
            "evaluated_count": pert.evaluated_count,
            "failure_count": pert.failure_count,
            **severity,
            "not_evaluated_axioms": pert.not_evaluated_axioms,
            "failed_axioms": pert.failed_axioms,
            "training_focus": _PERTURBATION_REMEDIATION_FOCUS.get(perturb, "Collect counterfactual hard-negative rollouts."),
            "axiom_remediations": axiom_fixes,
            "verify_command": verify_cmd,
        }
        regime_rows.append(row)
        if pert.failure_count:
            failing_rows.append(row)

    failing_rows.sort(key=lambda r: float(r["observed_points"]), reverse=True)
    remediation_plan = [
        {
            "rank": idx + 1,
            "perturbation": row["perturbation"],
            "severity_score": row["severity_score"],
            "observed_points": row["observed_points"],
            "coverage": row["coverage"],
            "failure_count": row["failure_count"],
            "unsafe_collision_count": row["unsafe_collision_count"],
            "clearance_deficit_m": row["clearance_deficit_m"],
            "failed_axioms": row["failed_axioms"],
            "training_focus": row["training_focus"],
            "axiom_remediations": row["axiom_remediations"],
            "verify_command": row["verify_command"],
        }
        for idx, row in enumerate(failing_rows)
    ]
    incomplete_regimes = [
        row["perturbation"] for row in regime_rows
        if row["coverage"]["status"] != "COMPLETE" or row["evaluated_count"] != 12
    ]
    complete = (
        nominal_coverage["status"] == "COMPLETE" and nominal.evaluated_count == 12 and not incomplete_regimes
    )
    ready = complete and nominal.passed and not failing_rows
    readiness = (
        "PRODUCTION_READY" if ready else
        "NEEDS_HARD_NEGATIVE_TRAINING" if nominal.failure_count or failing_rows else "INSUFFICIENT_COVERAGE"
    )
    payload = {
        "file_name": input_path.name,
        "policy": policy.name,
        "overall_readiness": readiness,
        "coverage_status": "COMPLETE" if complete else "INSUFFICIENT_COVERAGE",
        "nominal_coverage": nominal_coverage,
        "nominal_not_evaluated_axioms": nominal.not_evaluated_axioms,
        "incomplete_regimes": incomplete_regimes,
        "scope": "Offline screening only. This result cannot establish physical deployment safety.",
        "nominal_passed": nominal.passed,
        "nominal_score": f"{nominal.passed_count}/{nominal.evaluated_count}",
        "failing_regimes": len(failing_rows),
        "total_regimes": len(PERTURBATIONS),
        "unique_hard_negative_frames": total_hard_negatives,
        "remediation_plan": remediation_plan,
        "all_regimes": regime_rows,
    }

    md_lines = [
        f"## WorldFlux Hard-Negative Remediation Plan (`{_md_inline(input_path.name)}` · `{_md_inline(policy.name)}`)",
        "",
        f"- **Overall Readiness:** `{readiness}`",
        f"- **Nominal Baseline:** `{nominal.passed_count}/{nominal.evaluated_count}` (`{_clearance_label(nominal)}`)",
        f"- **Coverage:** `{payload['coverage_status']}` · {nominal.evaluated_count}/12 nominal gates evaluated",
        f"- **Failing Counterfactual Regimes:** `{len(failing_rows)}/{len(PERTURBATIONS)}`",
        f"- **Unique Hard-Negative Frames Harvestable:** `{total_hard_negatives}`",
        "",
    ]
    if not complete:
        md_lines.extend([
            "Collect fresh speed and clearance measurements, resolve input errors and record the missing gates. "
            "Rankings use only observed points. An unavailable severity score indicates partial evidence.",
            "",
        ])
    if remediation_plan:
        md_lines.extend(
            [
                "| Rank | Regime | Severity | Score | P02 samples | Clearance Deficit | Failed Gates | Verify Command |",
                "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
            ]
        )
        for item in remediation_plan:
            p_name = item["perturbation"]
            row_ref = next(r for r in regime_rows if r["perturbation"] == p_name)
            score = item["severity_score"] if item["severity_score"] is not None else "unavailable"
            contact = item["unsafe_collision_count"] if item["unsafe_collision_count"] is not None else "unavailable"
            deficit = f"{item['clearance_deficit_m']:.2f} m" if item["clearance_deficit_m"] is not None else "unavailable"
            md_lines.append(
                f"| #{item['rank']} | `{p_name}` | `{score}` | `{row_ref['passed_count']}/{row_ref['evaluated_count']}` | "
                f"`{contact}` | `{deficit}` | "
                f"`{', '.join(item['failed_axioms'])}` | `{_md_inline(str(item['verify_command']))}` |"
            )
        md_lines.append("")
        md_lines.append("### Priority Post-Training Directives")
        for item in remediation_plan:
            md_lines.append(f"- **#{item['rank']} {item['perturbation']}**: {item['training_focus']}")
    elif ready:
        md_lines.append("All four offline stress checks passed on this recording.")
    elif nominal.failure_count:
        md_lines.append("Inspect the failing nominal gates before relying on the counterfactuals.")
    md_lines.extend(["", str(payload["scope"])])

    rendered = "\n".join(md_lines) + "\n" if args.format == "markdown" else json.dumps(payload, indent=2) + "\n"
    if getattr(args, "out", None):
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    print(rendered.rstrip("\n"))

    if args.fail_on == "unready" and not ready:
        return 2
    return 0


def _cmd_sarif_summary(args: argparse.Namespace) -> int:
    sarif_path: Path = args.sarif_json
    if not sarif_path.exists():
        raise FileNotFoundError(f"SARIF file not found: {sarif_path}")
    doc = json.loads(sarif_path.read_text(encoding="utf-8"))
    runs = doc.get("runs") or []
    counts = {"error": 0, "warning": 0, "note": 0, "other": 0}
    rule_ids: set[str] = set()
    total_results = 0
    for run in runs:
        for res in run.get("results") or []:
            total_results += 1
            lvl = str(res.get("level", "warning")).lower()
            if lvl in counts:
                counts[lvl] += 1
            else:
                counts["other"] += 1
            rid = res.get("ruleId")
            if rid:
                rule_ids.add(str(rid))

    payload = {
        "sarif_file": sarif_path.name,
        "runs": len(runs),
        "total_results": total_results,
        "error_count": counts["error"],
        "warning_count": counts["warning"],
        "note_count": counts["note"],
        "other_count": counts["other"],
        "unique_rules": sorted(rule_ids),
    }
    if args.format == "text":
        print(
            f"WorldFlux SARIF Summary | {sarif_path.name} | Total: {total_results} | "
            f"Errors: {counts['error']} | Warnings: {counts['warning']} | Rules: {', '.join(sorted(rule_ids)) or 'none'}"
        )
    else:
        print(json.dumps(payload, indent=2))

    if args.fail_on == "error" and counts["error"] > 0:
        return 2
    if args.fail_on == "warning" and (counts["error"] + counts["warning"]) > 0:
        return 2
    return 0


def _verify_bundle_manifest(
    bundle_dir: Path,
) -> tuple[dict[str, object] | None, list[tuple[str, int, str]], list[str]]:
    raw_manifest = _read_confined_regular_file(bundle_dir, "manifest.json")
    if raw_manifest is None:
        return None, [], ["manifest.json"]
    try:
        manifest = json.loads(raw_manifest.decode("utf-8"))
    except Exception:
        return None, [], ["manifest.json (invalid_json)"]
    if not isinstance(manifest, dict):
        return None, [], ["manifest.json (invalid_object)"]
    artifacts_raw = manifest.get("artifacts")
    if not isinstance(artifacts_raw, dict) or not artifacts_raw:
        return None, [], ["manifest.json (missing_artifacts)"]

    verified_items: list[tuple[str, int, str]] = []
    mismatch_files: list[str] = []
    recomputed_artifacts: dict[str, dict[str, object]] = {}
    for fname, meta in sorted(artifacts_raw.items()):
        if not isinstance(fname, str) or not isinstance(meta, dict):
            mismatch_files.append(str(fname))
            continue
        raw = _read_confined_regular_file(bundle_dir, fname)
        if raw is None:
            mismatch_files.append(fname)
            continue
        sha = hashlib.sha256(raw).hexdigest()
        try:
            exp_len = int(meta.get("bytes", -1))
        except (TypeError, ValueError):
            exp_len = -1
        recomputed_artifacts[fname] = {"bytes": len(raw), "sha256": sha}
        if sha != str(meta.get("sha256", "")).lower() or len(raw) != exp_len:
            mismatch_files.append(fname)
            continue
        verified_items.append((fname, len(raw), sha))

    expected_names = set(artifacts_raw.keys()) | {"manifest.json"}
    try:
        unlisted = _scan_unexpected_bundle_entries(bundle_dir, expected_names)
        if unlisted:
            mismatch_files.extend(unlisted)
    except (OSError, ValueError) as exc:
        mismatch_files.append(f"unsafe_bundle_entry ({exc})")

    recomputed_manifest = dict(manifest)
    recomputed_manifest["artifacts"] = recomputed_artifacts
    computed_bundle_sha = _compute_manifest_bundle_sha256(recomputed_manifest)
    if computed_bundle_sha != str(manifest.get("bundle_sha256", "")).lower():
        mismatch_files.append("manifest.json (bundle_sha256_mismatch)")
    return manifest, verified_items, mismatch_files


def _cmd_sbom(args: argparse.Namespace) -> int:
    bundle_dir: Path = args.bundle_dir
    manifest, verified_items, mismatch_files = _verify_bundle_manifest(bundle_dir)
    if manifest is None:
        print(json.dumps({"error": f"Missing manifest.json in {bundle_dir}"}))
        return 2
    if mismatch_files or not verified_items:
        print(json.dumps({"verified": False, "mismatch_or_missing": mismatch_files}, indent=2))
        return 2

    components = [
        {
            "type": "file",
            "name": fname,
            "version": str(manifest.get("package_version", __version__)),
            "hashes": [{"alg": "SHA-256", "content": sha}],
            "properties": [
                {"name": "worldflux:bytes", "value": str(byte_len)},
                {"name": "worldflux:policy_name", "value": str(manifest.get("policy_name", "iso15066"))},
            ],
        }
        for fname, byte_len, sha in verified_items
    ]

    bundle_sha = str(manifest.get("bundle_sha256", ""))
    standards = ", ".join(str(s) for s in (manifest.get("standards_mapped") or []))
    sbom_doc = {
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "serialNumber": f"urn:uuid:{bundle_sha[:8]}-{bundle_sha[8:12]}-4{bundle_sha[13:16]}-8{bundle_sha[17:20]}-{bundle_sha[20:32]}",
        "version": 1,
        "metadata": {
            "component": {
                "type": "application",
                "name": "worldflux-cli",
                "version": __version__,
                "licenses": [{"license": {"id": "BUSL-1.1"}}],
                "properties": [
                    {"name": "worldflux:runtime_dependencies", "value": "0"},
                    {"name": "worldflux:bundle_sha256", "value": bundle_sha},
                    {"name": "worldflux:policy_name", "value": str(manifest.get("policy_name", "iso15066"))},
                    {"name": "worldflux:standards_mapped", "value": standards},
                ],
            }
        },
        "components": components,
    }
    sbom_json = json.dumps(sbom_doc, indent=2) + "\n"
    if getattr(args, "out", None):
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(sbom_json, encoding="utf-8")

    if args.format == "text":
        print(
            f"WorldFlux CycloneDX 1.5 SBOM | Components: {len(components)} | "
            f"Policy: {manifest.get('policy_name')} | Bundle SHA-256: {bundle_sha[:16]}"
        )
    else:
        print(sbom_json.rstrip("\n"))
    return 0


def _cmd_audit_gate(args: argparse.Namespace) -> int:
    _guard_report_destinations(args)
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    raw_bytes = read_bounded_input_bytes(input_path)
    policy = _resolve_policy(args)
    ignore_non_kinematic = bool(getattr(args, "ignore_non_kinematic", False))
    cand_rep = audit_bytes(
        input_path.name,
        raw_bytes,
        policy=policy,
        allow_non_kinematic_topics=ignore_non_kinematic,
    )
    min_eval = int(getattr(args, "min_evaluated", 12))
    if min_eval < 1 or min_eval > 12:
        raise ValueError("--min-evaluated must be between 1 and 12")
    policy_base = getattr(args, "policy_base", None)
    policy_cand = getattr(args, "policy_cand", None)
    if bool(policy_base) != bool(policy_cand):
        raise ValueError("Both --policy-base and --policy-cand must be supplied together")
    blocking_reasons: list[str] = []

    if not cand_rep.passed:
        blocking_reasons.append(f"p01_p12_failed:{','.join(cand_rep.failed_axioms) or 'incomplete_decode'}")
    if cand_rep.evaluated_count < min_eval:
        missing_ax = ",".join(cand_rep.not_evaluated_axioms)
        blocking_reasons.append(
            f"insufficient_coverage:evaluated_{cand_rep.evaluated_count}_of_{min_eval}({missing_ax})"
        )

    policy_diff_payload: dict[str, object] | None = None
    if policy_base and policy_cand:
        p_base = load_policy_toml(policy_base)
        p_cand = load_policy_toml(policy_cand)
        policy_diff_payload = _diff_policy_toml(p_base, p_cand)
        if policy_diff_payload["relaxation_detected"]:
            relaxed_names = [str(f["field"]) for f in policy_diff_payload["relaxed_fields"]]  # type: ignore[index]
            blocking_reasons.append(f"policy_relaxed:{','.join(relaxed_names)}")

    diff_summary: dict[str, object] | None = None
    if getattr(args, "baseline", None):
        base_rep = audit_file(
            args.baseline, policy=policy, allow_non_kinematic_topics=ignore_non_kinematic,
            meta_path=getattr(args, "baseline_meta", None),
        )
        cand_rep = apply_sidecar_metadata(
            cand_rep, load_sidecar_metadata(input_path, getattr(args, "candidate_meta", None))
        )
        diff = diff_reports(base_rep, cand_rep)
        comp = diff.comparability
        common = comp.common_gates
        comparable = comp.status != "INCOMPARABLE"
        sufficient = len(common) >= min_eval
        # A real failure on a shared gate is actionable even if additional
        # checks are missing. Missing coverage alone cannot establish a change.
        observed = [code for code in diff.regressed_axioms if code in common] if comparable else []
        established = comparable and (bool(observed) or (sufficient and diff.regression_detected))
        diff_summary = {
            "baseline_file": base_rep.file_name,
            "baseline_sha256": base_rep.report_sha256,
            "baseline_passed_count": base_rep.passed_count,
            "candidate_passed_count": cand_rep.passed_count,
            "baseline_evaluated_count": base_rep.evaluated_count,
            "common_gates": common,
            "minimum_evaluated": min_eval,
            "verdict": diff.verdict if not comparable or sufficient or observed else "INSUFFICIENT_COVERAGE",
            "comparability": asdict(comp),
            "regression_detected": established,
            "regressed_axioms": observed,
            "coverage_lost_axioms": diff.coverage_lost_axioms if comparable else [],
        }
        if not comparable:
            blocking_reasons.append("incomparable:" + ",".join(comp.blockers))
        elif not sufficient:
            blocking_reasons.append(f"insufficient_coverage:shared_{len(common)}_of_{min_eval}")
        if established:
            reason = ",".join(observed)
            if not reason and diff.coverage_lost_axioms:
                reason = "coverage_lost:" + ",".join(diff.coverage_lost_axioms)
            if not reason and not cand_rep.passed:
                reason = "candidate_integrity"
            blocking_reasons.append(f"regression:{reason or 'clearance_drop'}")
    elif getattr(args, "baseline_meta", None) or getattr(args, "candidate_meta", None):
        raise ValueError("Comparison metadata needs --baseline.")

    failing_cf = 0
    cf_missing_cov = 0
    perturb_arg = getattr(args, "perturb", None)
    active_perturbs = _normalize_perturbations(perturb_arg) if perturb_arg else list(PERTURBATIONS)
    for perturb in active_perturbs:
        cf = audit_with_counterfactuals(
            input_path.name,
            raw_bytes,
            [perturb],
            policy=policy,
            allow_non_kinematic_topics=ignore_non_kinematic,
        )
        if not cf.perturbed.passed:
            failing_cf += 1
        elif cf.perturbed.evaluated_count < min_eval:
            cf_missing_cov += 1
    if failing_cf > 0:
        blocking_reasons.append(f"counterfactual_failed:{failing_cf}/{len(active_perturbs)}")
    if cf_missing_cov > 0:
        blocking_reasons.append(f"counterfactual_insufficient_coverage:{cf_missing_cov}/{len(active_perturbs)}")

    approved = len(blocking_reasons) == 0
    verdict = (
        "RELEASE_APPROVED"
        if approved
        else (
            "INSUFFICIENT_COVERAGE"
            if (cand_rep.evaluated_count < min_eval or cf_missing_cov > 0 or (diff_summary and not sufficient))
            and all(r.startswith(("insufficient_coverage:", "counterfactual_insufficient_coverage:")) for r in blocking_reasons)
            else "RELEASE_BLOCKED"
        )
    )
    remediation_hint = ""
    if diff_summary and not comparable:
        remediation_hint = " ".join(comp.remediation)
    if verdict == "INSUFFICIENT_COVERAGE":
        evaluated_codes = [a.code for a in cand_rep.axioms if a.status != "NOT_EVALUATED"]
        hints: list[str] = []
        if cand_rep.undecoded_message_count > 0 and not ignore_non_kinematic:
            hints.append(
                f"{cand_rep.undecoded_message_count} non-kinematic/undecoded messages lowered signal coverage; retry with `--ignore-non-kinematic`"
            )
        if cand_rep.evaluated_count < min_eval:
            hints.append(
                f"log evaluated {cand_rep.evaluated_count}/12 gates ({', '.join(evaluated_codes) or 'none'}) against --min-evaluated {min_eval}; "
                f"pass `--min-evaluated {max(1, cand_rep.evaluated_count)}` for sparse/arm-only logs or include speed/clearance/odom/scan signals"
            )
        if diff_summary and not sufficient:
            hints.append(
                f"Only {len(common)}/{min_eval} required checks have evidence in both recordings. "
                "Collect the missing measurements in both runs."
            )
        remediation_hint = "; ".join(hints)
    elif diff_summary and comparable and not sufficient:
        remediation_hint = f"Collect matching evidence for {min_eval} gates. Only {len(common)} are shared."
    if diff_summary and comparable and not sufficient:
        diff_summary["insufficient_shared_coverage"] = True

    payload = {
        "verdict": verdict,
        "file_name": cand_rep.file_name,
        "policy": policy.name,
        "policy_thresholds": asdict(policy),
        "passed_count": cand_rep.passed_count,
        "evaluated_count": cand_rep.evaluated_count,
        "min_clearance_m": None if "P01" in cand_rep.not_evaluated_axioms else cand_rep.min_clearance_m,
        "unsafe_collision_count": None if "P02" in cand_rep.not_evaluated_axioms else cand_rep.unsafe_collision_count,
        "failing_counterfactual_regimes": failing_cf,
        "blocking_reasons": blocking_reasons,
        "policy_diff": policy_diff_payload,
        "pr_diff": diff_summary,
        "candidate_sha256": cand_rep.report_sha256,
        **({"remediation_hint": remediation_hint} if remediation_hint else {}),
    }
    if getattr(args, "sarif", None) is not None:
        _atomic_write_text(args.sarif, json.dumps(render_sarif_report([cand_rep]), indent=2) + "\n")
        payload["sarif_path"] = str(args.sarif)
    if getattr(args, "junit", None) is not None:
        _atomic_write_text(args.junit, render_junit_xml([cand_rep]))
        payload["junit_path"] = str(args.junit)
    if getattr(args, "report", None) is not None:
        _atomic_write_text(args.report, render_html_report(cand_rep, gate=payload))
        payload["report_path"] = str(args.report)
    if getattr(args, "export_fixes", None) is not None:
        content = cand_rep.hard_negatives_jsonl + ("\n" if cand_rep.hard_negatives_jsonl else "")
        _atomic_write_text(args.export_fixes, content)
        payload["export_fixes"] = str(args.export_fixes)
    if getattr(args, "json", None) is not None:
        _atomic_write_text(args.json, json.dumps(payload, indent=2) + "\n")
        payload["json_path"] = str(args.json)
    if _github_output_requested(args):
        gate_md = "\n".join(
            [
                f"## WorldFlux Unified Safety Gate (`{_md_inline(cand_rep.file_name)}` · `{_md_inline(policy.name)}`)",
                "",
                f"- Verdict: **`{verdict}`** (`{cand_rep.passed_count}/{cand_rep.evaluated_count}` · Min Clearance `{_clearance_label(cand_rep)}`)",
                f"- Counterfactual Regimes Failed: `{failing_cf}/{len(active_perturbs)}`",
                f"- Blockers: `{', '.join(blocking_reasons) or 'none'}`",
                *(
                    [f"- Remediation Hint: {_md_inline(remediation_hint)}"]
                    if remediation_hint
                    else []
                ),
            ]
        )
        _write_github_env(
            gate_md,
            {
                "passed": "true" if approved else "false",
                "verdict": verdict,
                "failure_count": str(0 if approved else max(cand_rep.failure_count, len(blocking_reasons))),
                "report_sha256": cand_rep.report_sha256,
                "report_path": str(args.report) if getattr(args, "report", None) else "",
                "json_path": str(args.json) if getattr(args, "json", None) else "",
                "sarif_path": str(args.sarif) if getattr(args, "sarif", None) else "",
                "junit_path": str(args.junit) if getattr(args, "junit", None) else "",
            },
            write_summary=bool(getattr(args, "github_summary", False)),
        )
    if args.format == "text":
        print(
            f"WorldFlux Audit Gate | {verdict} | {cand_rep.file_name} ({cand_rep.passed_count}/{cand_rep.evaluated_count}) | "
            f"CF Fails: {failing_cf}/{len(active_perturbs)} | Blockers: {', '.join(blocking_reasons) or 'none'}"
        )
        if remediation_hint:
            print(f"Hint: {remediation_hint}")
    else:
        print(json.dumps(payload, indent=2))
    return 0 if approved else 2


def _cmd_mod_gate(args: argparse.Namespace) -> int:
    baseline_path: Path = args.baseline
    candidate_path: Path = args.candidate
    if not baseline_path.exists():
        raise FileNotFoundError(f"Baseline file not found: {baseline_path}")
    if not candidate_path.exists():
        raise FileNotFoundError(f"Candidate file not found: {candidate_path}")

    base_onnx_bytes: bytes | None = None
    cand_onnx_bytes: bytes | None = None
    base_onnx_name = ""
    cand_onnx_name = ""
    base_onnx_path_arg: Path | None = None
    cand_onnx_path_arg: Path | None = None
    if getattr(args, "baseline_onnx", None) or getattr(args, "candidate_onnx", None):
        if not (getattr(args, "baseline_onnx", None) and getattr(args, "candidate_onnx", None)):
            raise ValueError("Pass both --baseline-onnx and --candidate-onnx to check ONNX checkpoint drift.")
        base_onnx_path: Path = args.baseline_onnx
        cand_onnx_path: Path = args.candidate_onnx
        if not base_onnx_path.exists():
            raise FileNotFoundError(f"Baseline ONNX file not found: {base_onnx_path}")
        if not cand_onnx_path.exists():
            raise FileNotFoundError(f"Candidate ONNX file not found: {cand_onnx_path}")
        base_onnx_bytes = read_bounded_input_bytes(base_onnx_path)
        cand_onnx_bytes = read_bounded_input_bytes(cand_onnx_path)
        base_onnx_name = base_onnx_path.name
        cand_onnx_name = cand_onnx_path.name
        base_onnx_path_arg = base_onnx_path
        cand_onnx_path_arg = cand_onnx_path

    policy = _resolve_policy(args)
    cand_mass_raw = getattr(args, "candidate_mass_kg", None)
    ignore_non_kinematic = bool(getattr(args, "ignore_non_kinematic", False))
    body_region = str(getattr(args, "body_region", "thigh_lower_leg_proxy") or "thigh_lower_leg_proxy")
    report = evaluate_substantial_modification(
        baseline_bytes=read_bounded_input_bytes(baseline_path),
        candidate_bytes=read_bounded_input_bytes(candidate_path),
        baseline_name=baseline_path.name,
        candidate_name=candidate_path.name,
        policy=policy,
        robot_mass_kg=float(args.mass_kg),
        candidate_mass_kg=float(cand_mass_raw) if cand_mass_raw is not None else None,
        self_evolving_ml=bool(args.self_evolving_ml),
        foreseen_in_risk_assessment=not bool(args.unforeseen),
        baseline_onnx_bytes=base_onnx_bytes,
        candidate_onnx_bytes=cand_onnx_bytes,
        baseline_onnx_name=base_onnx_name,
        candidate_onnx_name=cand_onnx_name,
        baseline_onnx_path=base_onnx_path_arg,
        candidate_onnx_path=cand_onnx_path_arg,
        allow_non_kinematic_topics=ignore_non_kinematic,
        body_region=body_region,
    )

    if getattr(args, "html", None):
        _atomic_write_text(args.html, render_mod_gate_html(report))

    sarif_arg = getattr(args, "sarif", None)
    if sarif_arg is not None:
        sarif_arg.parent.mkdir(parents=True, exist_ok=True)
        mg_rules = [
            {
                "id": g.code,
                "name": g.name,
                "shortDescription": {"text": f"{g.code}: {g.name}"},
                "fullDescription": {"text": f"{g.clause} — {g.detail}"},
                "defaultConfiguration": {"level": "error" if g.triggered else "note"},
            }
            for g in report.legal_gates
        ]
        mg_results = [
            {
                "ruleId": g.code,
                "level": "error",
                "message": {"text": f"[{g.code}] {g.name}: {g.detail} (evidence SHA-256: {report.evidence_sha256[:12]})"},
                "locations": [{"physicalLocation": {"artifactLocation": {"uri": report.candidate_name}}}],
            }
            for g in report.legal_gates
            if g.triggered
        ]
        sarif_doc = {
            "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
            "version": "2.1.0",
            "runs": [
                {
                    "tool": {"driver": {"name": "WorldFlux Mod-Gate", "rules": mg_rules}},
                    "results": mg_results,
                }
            ],
        }
        _atomic_write_text(sarif_arg, json.dumps(sarif_doc, indent=2) + "\n")

    junit_arg = getattr(args, "junit", None)
    if junit_arg is not None:
        import xml.etree.ElementTree as _ET

        junit_arg.parent.mkdir(parents=True, exist_ok=True)
        ts_el = _ET.Element(
            "testsuite",
            name="WorldFlux EU 2023/1230 Mod-Gate",
            tests=str(len(report.legal_gates)),
            failures=str(sum(1 for g in report.legal_gates if g.triggered)),
            errors="0",
        )
        for g in report.legal_gates:
            tc_el = _ET.SubElement(ts_el, "testcase", classname=f"worldflux.mod_gate.{g.code}", name=g.name)
            if g.triggered:
                fail_el = _ET.SubElement(tc_el, "failure", message=f"{g.code} triggered", type="SubstantialModificationTrigger")
                fail_el.text = f"{g.detail} | Evidence SHA-256: {report.evidence_sha256}"
        root_el = _ET.Element("testsuites", name="WorldFlux EU 2023/1230 Mod-Gate")
        root_el.append(ts_el)
        _atomic_write_text(
            junit_arg,
            '<?xml version="1.0" encoding="utf-8"?>\n' + _ET.tostring(root_el, encoding="unicode") + "\n",
        )

    if args.format == "json":
        rendered = json.dumps(report.to_dict(), indent=2)
    elif args.format == "markdown":
        rendered = render_mod_gate_markdown(report)
    else:
        rendered = render_mod_gate_text(report)

    if getattr(args, "out", None):
        _atomic_write_text(args.out, rendered.rstrip("\n") + "\n")

    if _github_output_requested(args):
        triggered_count = sum(1 for g in report.legal_gates if g.triggered)
        _write_github_env(
            render_mod_gate_markdown(report),
            {
                "passed": "true" if int(report.exit_code) == 0 else "false",
                "verdict": str(report.verdict),
                "failure_count": str(triggered_count),
                "report_sha256": str(report.evidence_sha256),
                "report_path": str(args.html) if getattr(args, "html", None) else "",
                "json_path": str(args.out) if getattr(args, "out", None) and args.format == "json" else "",
                "sarif_path": str(sarif_arg) if sarif_arg is not None else "",
                "junit_path": str(junit_arg) if junit_arg is not None else "",
            },
            write_summary=bool(getattr(args, "github_summary", False)),
        )

    print(rendered.rstrip("\n"))
    return int(report.exit_code)


def _cmd_verify_mod_gate(args: argparse.Namespace) -> int:
    receipt_path: Path = args.receipt
    if not receipt_path.exists():
        raise FileNotFoundError(f"Mod-Gate receipt JSON not found: {receipt_path}")
    try:
        payload = json.loads(receipt_path.read_text(encoding="utf-8"))
    except Exception:
        print(json.dumps({"valid_format": False, "verified": False, "error": "Malformed JSON in mod-gate receipt file."}, indent=2))
        return 2
    if not isinstance(payload, dict):
        print(json.dumps({"valid_format": False, "verified": False, "error": "Expected JSON object in mod-gate receipt file."}, indent=2))
        return 2
    res = verify_mod_gate_receipt(payload)
    if args.format == "json":
        print(json.dumps(res, indent=2))
    else:
        state = "VERIFIED" if res["verified"] else "TAMPERED/INVALID"
        print(
            f"WorldFlux Mod-Gate Receipt {state} | Verdict: {res.get('verdict') or 'unknown'} | "
            f"Computed SHA-256: {str(res.get('computed_sha256') or '')[:16]}"
        )
    return 0 if res["verified"] else 2


def _cmd_quickstart(args: argparse.Namespace) -> int:
    """Scan local robotics telemetry/ONNX artifacts, scaffold worldflux.toml + CI workflow, and print Day-0 command."""
    root = Path(getattr(args, "dir", Path("."))).resolve()
    root.mkdir(parents=True, exist_ok=True)
    force = bool(getattr(args, "force", False))
    use_demo = bool(getattr(args, "demo", False))
    no_ci = bool(getattr(args, "no_ci", False))
    ignore_non_kinematic = bool(getattr(args, "ignore_non_kinematic", False))
    profile_name = str(getattr(args, "profile", None) or "iso15066")
    toml_path = root / "worldflux.toml"
    mcp_snippet = build_mcp_config_snippet()
    mcp_text = json.dumps(mcp_snippet, indent=2) + "\n"
    target_mcp: Path | None = getattr(args, "write_mcp_config", None)
    show_mcp = bool(getattr(args, "mcp", False)) or target_mcp is not None
    mcp_only = show_mcp and not use_demo
    if target_mcp is not None:
        if not target_mcp.is_absolute():
            target_mcp = root / target_mcp
        if target_mcp.exists() and not force and target_mcp.read_text(encoding="utf-8") != mcp_text:
            raise ValueError("MCP config already exists. Choose another path or use --force to replace it.")

    skip_dirs = {".git", "node_modules", ".venv", "venv", "__pycache__", "dist", "build", ".pytest_cache"}
    supported_exts = {".mcap", ".db3", ".bag", ".jsonl", ".parquet", ".csv", ".onnx"}
    discovered: list[Path] = []
    for p in (() if mcp_only else sorted(root.rglob("*"))):
        if any(part in skip_dirs for part in p.relative_to(root).parts[:-1]):
            continue
        if p.is_file() and p.suffix.lower() in supported_exts and p.resolve().is_relative_to(root):
            discovered.append(p)
            if len(discovered) >= 50:
                break

    created_files: list[str] = []
    if use_demo:
        demo_path = root / "rollouts" / "demo_warehouse_shift.jsonl"
        if not demo_path.resolve().is_relative_to(root):
            raise ValueError("Demo destination resolves outside the selected directory.")
        if force or not demo_path.exists():
            demo_path.parent.mkdir(parents=True, exist_ok=True)
            _, demo_content = PRESETS["hardened-vla"]
            demo_path.write_text(demo_content + "\n", encoding="utf-8", newline="\n")
            created_files.append(str(demo_path.relative_to(root).as_posix()))
        if demo_path in discovered:
            discovered.remove(demo_path)
        discovered.insert(0, demo_path)

    telemetry_files = [p for p in discovered if p.suffix.lower() in {".mcap", ".db3", ".bag", ".jsonl", ".parquet", ".csv"}]
    onnx_files = [p for p in discovered if p.suffix.lower() == ".onnx"]
    onnx_only = bool(onnx_files and not telemetry_files)
    use_existing_policy = not (force or onnx_only or mcp_only) and toml_path.is_file()
    pol = load_policy_toml(toml_path) if use_existing_policy else POLICY_PROFILES[profile_name]

    codec_hints: list[str] = []
    recommend_ignore_nk = False
    primary_coverage: int | None = None
    inspected_summaries: list[dict[str, object]] = []

    for p in telemetry_files[:10]:
        rel = p.relative_to(root).as_posix()
        try:
            rep = audit_file(p, policy=pol, allow_non_kinematic_topics=ignore_non_kinematic)
            suggested = False
            if rep.undecoded_message_count > 0 and not ignore_non_kinematic:
                nk_rep = audit_file(p, policy=pol, allow_non_kinematic_topics=True)
                if nk_rep.undecoded_message_count < rep.undecoded_message_count and nk_rep.evaluated_count >= rep.evaluated_count:
                    suggested = True
            if p == telemetry_files[0]:
                primary_coverage = rep.evaluated_count
                recommend_ignore_nk = suggested
            inspected_summaries.append(
                {
                    "file": rel,
                    "format": rep.file_format,
                    "passed": rep.passed,
                    "score": f"{rep.passed_count}/{rep.evaluated_count}",
                    "min_clearance_m": None if "P01" in rep.not_evaluated_axioms else rep.min_clearance_m,
                    "recommend_ignore_non_kinematic": suggested,
                }
            )
        except Exception as exc:
            err_l = str(exc).lower()
            if "zstd" in err_l or "zstandard" in err_l:
                codec_hints.append("pip install 'worldflux-cli[zstd]'")
            elif "lz4" in err_l:
                codec_hints.append("pip install 'worldflux-cli[lz4]'")
            elif "pyarrow" in err_l or "parquet" in err_l:
                codec_hints.append("pip install 'worldflux-cli[parquet]'")
            inspected_summaries.append({"file": rel, "error": str(exc)})

    for p in onnx_files[:10]:
        rel = p.relative_to(root).as_posix()
        try:
            irep = inspect_onnx_file(p)
            inspected_summaries.append(
                {
                    "file": rel,
                    "format": "ONNX",
                    "parameters": irep.parameter_count,
                    "nan_inf_weights": irep.nan_inf_weight_count,
                }
            )
        except Exception as exc:
            inspected_summaries.append({"file": rel, "error": str(exc)})

    primary = telemetry_files[0] if telemetry_files else onnx_files[0] if onnx_files else None
    relative = primary.relative_to(root).as_posix() if primary is not None else None
    # A sparse unrelated file must not lower the gate for the selected input.
    detected_min_eval = primary_coverage if primary_coverage else (12 if telemetry_files else None)
    if not mcp_only and not onnx_only and (force or not toml_path.exists()):
        if not toml_path.resolve().is_relative_to(root):
            raise ValueError("Policy destination resolves outside the selected directory.")
        toml_path.write_text(_render_policy_toml(pol), encoding="utf-8", newline="\n")
        created_files.append("worldflux.toml")

    def local_arg(path: Path) -> str:
        if Path.cwd().resolve() == root:
            return "./" + path.relative_to(root).as_posix()
        return path.as_posix()

    if primary is None:
        next_args = ["wflux", "mcp"] if mcp_only else [
            "wflux", "quickstart", "--demo", "--profile", profile_name,
            *(["--no-ci"] if no_ci else []),
            *(["--ignore-non-kinematic"] if ignore_non_kinematic else []),
            *(["--dir", root.as_posix()] if Path.cwd().resolve() != root else []),
        ]
    elif onnx_only:
        next_args = ["wflux", "inspect-onnx", local_arg(primary), "--fail-on", "any-issue", "--format", "text"]
    else:
        next_args = [
            "wflux", "audit-gate", local_arg(primary), "--policy", local_arg(toml_path),
            "--min-evaluated", str(detected_min_eval),
            *(["--ignore-non-kinematic"] if ignore_non_kinematic else []),
        ]
    next_cmd = shlex.join(next_args)

    if not no_ci and relative is not None:
        wf_path = root / ".github" / "workflows" / "worldflux-safety.yml"
        if force or not wf_path.exists():
            if not wf_path.resolve().is_relative_to(root):
                raise ValueError("Workflow destination resolves outside the selected directory.")
            wf_yml = render_quickstart_workflow(
                relative, detected_min_eval or 12, ignore_non_kinematic=ignore_non_kinematic
            )
            wf_path.parent.mkdir(parents=True, exist_ok=True)
            wf_path.write_text(wf_yml, encoding="utf-8", newline="\n")
            created_files.append(".github/workflows/worldflux-safety.yml")

    if target_mcp is not None:
        target_mcp.parent.mkdir(parents=True, exist_ok=True)
        if not target_mcp.exists() or force:
            target_mcp.write_text(mcp_text, encoding="utf-8", newline="\n")
            created_files.append(
                target_mcp.relative_to(root).as_posix() if target_mcp.is_relative_to(root) else str(target_mcp)
            )

    result_payload = {
        "dir": str(root),
        "profile": pol.name,
        "selected_file": relative,
        "status": "MCP_CONFIGURED" if mcp_only else "NO_INPUT" if primary is None else "INPUT_SELECTED",
        "discovered_count": len(discovered),
        "telemetry_files": [p.relative_to(root).as_posix() for p in telemetry_files],
        "onnx_files": [p.relative_to(root).as_posix() for p in onnx_files],
        "inspected": inspected_summaries,
        "detected_min_evaluated": detected_min_eval,
        "recommend_ignore_non_kinematic": recommend_ignore_nk,
        "codec_install_hints": sorted(set(codec_hints)),
        "created_files": created_files,
        "next_command": next_cmd,
        "mcp_server": {
            "command": "wflux mcp",
            "uvx_command": "uvx --from worldflux-cli wflux mcp",
            "config_snippet": mcp_snippet,
        },
    }
    if getattr(args, "format", "text") == "json":
        print(json.dumps(result_payload, indent=2))
    else:
        lines = [
            f"WorldFlux Quickstart | {root} | Profile: {pol.name}",
            f"  Discovered: {len(telemetry_files)} log(s), {len(onnx_files)} ONNX model(s)",
        ]
        if primary is None and not mcp_only:
            lines.append("  No supported input found. Add a recording or model, or create the demo below.")
        if detected_min_eval is not None:
            lines.append(f"  Selected: {relative} | Suggested minimum: {detected_min_eval}/12 checks")
        if recommend_ignore_nk:
            lines.append("  Review auxiliary ROS topics before opting into --ignore-non-kinematic.")
        if ".github/workflows/worldflux-safety.yml" in created_files and not onnx_only:
            lines.append("  CI reads worldflux.toml from the base branch. Review it there before running the workflow.")
        if created_files:
            lines.append(f"  Created: {', '.join(created_files)}")
        if codec_hints:
            lines.append(f"  Codec hint: {', '.join(sorted(set(codec_hints)))}")
        lines.append(f"  Next step: {next_cmd}")
        if show_mcp:
            lines.append("  Local stdio MCP (.mcp.json):")
            lines.append(json.dumps(mcp_snippet, indent=2))
        else:
            lines.append("  MCP agent setup: wflux quickstart --mcp  (or run `wflux mcp` over stdio)")
        print("\n".join(lines))
    return 0


def _cmd_client_deliverable(args: argparse.Namespace) -> int:
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    base_bytes: bytes | None = None
    base_name = ""
    if getattr(args, "baseline", None):
        if not args.baseline.exists():
            raise FileNotFoundError(f"Baseline file not found: {args.baseline}")
        base_bytes = read_bounded_input_bytes(args.baseline)
        base_name = args.baseline.name

    base_onnx_bytes: bytes | None = None
    cand_onnx_bytes: bytes | None = None
    base_onnx_name = ""
    cand_onnx_name = ""
    base_onnx_path_arg: Path | None = None
    cand_onnx_path_arg: Path | None = None
    if getattr(args, "baseline_onnx", None) or getattr(args, "candidate_onnx", None):
        if not (getattr(args, "baseline_onnx", None) and getattr(args, "candidate_onnx", None)):
            raise ValueError("Pass both --baseline-onnx and --candidate-onnx to check ONNX checkpoint drift.")
        base_onnx_path: Path = args.baseline_onnx
        cand_onnx_path: Path = args.candidate_onnx
        if not base_onnx_path.exists():
            raise FileNotFoundError(f"Baseline ONNX file not found: {base_onnx_path}")
        if not cand_onnx_path.exists():
            raise FileNotFoundError(f"Candidate ONNX file not found: {cand_onnx_path}")
        base_onnx_bytes = read_bounded_input_bytes(base_onnx_path)
        cand_onnx_bytes = read_bounded_input_bytes(cand_onnx_path)
        base_onnx_name = base_onnx_path.name
        cand_onnx_name = cand_onnx_path.name
        base_onnx_path_arg = base_onnx_path
        cand_onnx_path_arg = cand_onnx_path

    policy = _resolve_policy(args)
    cand_mass_raw = getattr(args, "candidate_mass_kg", None)
    ignore_non_kinematic = bool(getattr(args, "ignore_non_kinematic", False))
    manifest = build_client_deliverable_bundle(
        candidate_bytes=read_bounded_input_bytes(input_path),
        candidate_name=input_path.name,
        company=args.company,
        out_dir=args.out_dir,
        policy=policy,
        policy_path=getattr(args, "policy", None),
        baseline_bytes=base_bytes,
        baseline_name=base_name,
        robot_mass_kg=float(args.mass_kg),
        candidate_mass_kg=float(cand_mass_raw) if cand_mass_raw is not None else None,
        self_evolving_ml=bool(args.self_evolving_ml),
        unforeseen=bool(getattr(args, "unforeseen", False)),
        baseline_onnx_bytes=base_onnx_bytes,
        candidate_onnx_bytes=cand_onnx_bytes,
        baseline_onnx_name=base_onnx_name,
        candidate_onnx_name=cand_onnx_name,
        baseline_onnx_path=base_onnx_path_arg,
        candidate_onnx_path=cand_onnx_path_arg,
        allow_non_kinematic_topics=ignore_non_kinematic,
    )
    if args.format == "json":
        print(json.dumps(manifest, indent=2))
    else:
        print(
            f"WorldFlux 48h Deliverable | {manifest['company']} | Score: {manifest['nominal_passed_count']}/{manifest.get('nominal_evaluated_count', 12)} | "
            f"ModGate: {manifest['mod_gate_verdict']} | Bundle SHA-256: {manifest['bundle_sha256'][:16]} | "
            f"Dir: {manifest.get('out_dir') or args.out_dir}"
        )
    return 0


_EDGE_HARDWARE_MULTIPLIERS: dict[str, tuple[str, float, float]] = {
    "thor-humanoid": ("Jetson Thor (Humanoid 2000 TFLOPS FP4)", 0.62, 131072.0),
    "l4-cloud": ("NVIDIA L4 Cloud (24 GB VRAM FP16)", 1.0, 24576.0),
    "orin-agx": ("Jetson Orin AGX (64 GB 275 TOPS INT8)", 1.45, 65536.0),
    "orin-nano": ("Jetson Orin Nano (8 GB 40 TOPS)", 3.1, 8192.0),
    "x86-cpu": ("x86 Edge CPU (8-core AVX-512)", 5.8, 32768.0),
}


def _cmd_summary_md(args: argparse.Namespace) -> int:
    _guard_report_destinations(args)
    policy = _resolve_policy(args)
    ignore_non_kinematic = bool(getattr(args, "ignore_non_kinematic", False))
    batch = audit_batch_files(args.inputs, policy=policy, allow_non_kinematic_topics=ignore_non_kinematic)
    clearance, contact = batch_measurements(batch)
    lines = [
        f"## WorldFlux Fleet Release Summary (`{_md_inline(policy.name)}`)",
        "",
        f"- **Fleet Pass Rate:** `{batch.passed_files}/{batch.file_count}` (`{batch.fleet_pass_rate_pct}%`)",
        f"- **Worst Pedestrian Clearance:** `{clearance}`",
        f"- **Total P02 samples:** `{contact}`",
        "",
        "| Shift Log | Score | Min Clearance | Failed Gates | Receipt SHA-256 |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]
    for r in batch.reports:
        failed = ", ".join(r.failed_axioms) or "none"
        lines.append(
            f"| `{_md_inline(r.file_name)}` | `{r.passed_count}/{r.evaluated_count}` | `{_clearance_label(r)}` | `{failed}` | `{r.report_sha256[:16]}...` |"
        )
    failing_gates = {k: v for k, v in batch.axiom_failure_counts.items() if v > 0}
    first_verify_cmd = (
        _build_verify_cmd(
            batch.reports[0].file_name,
            batch.reports[0].report_sha256,
            policy,
            policy_path=getattr(args, "policy", None),
            ignore_non_kinematic=ignore_non_kinematic,
        )
        if batch.reports
        else "n/a"
    )
    lines.extend(
        [
            "",
            f"- **Gate Failure Histogram:** `{', '.join(f'{k}:{v}' for k, v in sorted(failing_gates.items())) or 'none'}`",
            f"- **Verify First Shift:** {_markdown_command(first_verify_cmd)}",
            "",
        ]
    )
    md = "\n".join(lines)
    if getattr(args, "out", None):
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    if args.format == "json":
        payload = batch.to_dict()
        payload["markdown"] = md
        print(json.dumps(payload, indent=2))
    else:
        print(md.rstrip("\n"))
    return 0


def _estimate_onnx_latency(
    model_path: Path, hardware: str, hz: int, *, report: object | None = None
) -> dict[str, object]:
    if hz <= 0 or hz.bit_length() > 1023:
        raise ValueError("--hz must be a positive, finite control rate.")
    if report is None:
        report = inspect_onnx_file(model_path)
    hw_label, mult, vram_budget_mb = _EDGE_HARDWARE_MULTIPLIERS[hardware]
    estimated_macs = int(getattr(report, "estimated_macs", 0) or report.parameter_count)
    quantized_op_count = int(getattr(report, "quantized_op_count", 0) or 0)
    dominant_dtype = str(getattr(report, "dominant_weight_dtype", "float32") or "float32")
    macs_status = str(getattr(report, "macs_status", "COMPLETE") or "COMPLETE")
    macs_overflow = bool(getattr(report, "macs_overflow", False))
    unestimated_nodes = int(getattr(report, "unestimated_node_count", 0) or 0)
    macs_by_prec: dict[str, int] = dict(getattr(report, "macs_by_precision", None) or {})
    act_bytes = int(getattr(report, "estimated_activation_bytes", 0) or 0)
    act_traffic_bytes = int(getattr(report, "total_activation_traffic_bytes", 0) or 0)
    inits_in_inputs = int(getattr(report, "initializers_in_graph_inputs_count", 0) or 0)

    # Per-node precision-weighted compute time (H-07): a single QuantizeLinear on an FP32 CNN gives zero false speedup.
    if macs_by_prec:
        int8_macs = int(macs_by_prec.get("int8", 0))
        fp16_macs = int(macs_by_prec.get("fp16", 0))
        fp32_macs = int(macs_by_prec.get("fp32", 0))
        covered_macs = int8_macs + fp16_macs + fp32_macs
        if covered_macs < estimated_macs:
            fp32_macs += estimated_macs - covered_macs
    else:
        int8_macs = 0
        fp16_macs = 0
        fp32_macs = estimated_macs
    compute_l4_ms = (
        (fp32_macs / 450_000_000_000.0)
        + (fp16_macs / (450_000_000_000.0 * 1.8))
        + (int8_macs / (450_000_000_000.0 * 2.8))
    ) * 1000.0

    dtype_low = dominant_dtype.lower()
    if dtype_low in ("int8", "uint8", "int4", "uint4", "float8e4m3fn", "float8e4m3fnuz", "float8e5m2", "float8e5m2fnuz"):
        bytes_per_param = 1.0
    elif dtype_low in ("float16", "bfloat16"):
        bytes_per_param = 2.0
    else:
        bytes_per_param = 4.0

    fusible_ops = (
        "QuantizeLinear",
        "DequantizeLinear",
        "DynamicQuantizeLinear",
        "Cast",
        "Identity",
        "Dropout",
        "Constant",
        "Shape",
        "Unsqueeze",
        "Squeeze",
        "Reshape",
    )
    fusible_count = sum(int(report.op_histogram.get(op, 0)) for op in fusible_ops)
    effective_nodes = max(1, report.node_count - fusible_count)

    weight_bytes = max(report.parameter_count * bytes_per_param, float(getattr(report, "tensor_bytes", 0) or 0))
    effective_act_traffic = float(max(act_bytes, act_traffic_bytes))
    bw_l4_ms = ((weight_bytes + effective_act_traffic) / 120_000_000_000.0) * 1000.0
    launch_l4_ms = 0.20 + effective_nodes * 0.006
    opt_penalty_mult = 1.15 if inits_in_inputs > 0 else 1.0
    base_l4_ms = max(0.25, max(compute_l4_ms, bw_l4_ms) + launch_l4_ms) * opt_penalty_mult
    raw_estimated_ms = base_l4_ms * mult
    estimated_ms = round(raw_estimated_ms, 3)
    raw_budget_ms = 1000.0 / float(hz)
    budget_ms = round(raw_budget_ms, 3)
    utilization_pct = round(raw_estimated_ms * (hz / 10.0), 2)
    if not math.isfinite(utilization_pct):
        raise ValueError("The requested rate exceeds the representable latency range.")
    raw_weights_bytes = max(report.bytes_processed, getattr(report, "estimated_weights_bytes", report.bytes_processed))
    raw_total_vram_bytes = raw_weights_bytes + act_bytes
    vram_budget_bytes = vram_budget_mb * 1024.0 * 1024.0
    weights_within_budget = raw_weights_bytes <= vram_budget_bytes
    vram_within_budget = (raw_total_vram_bytes <= vram_budget_bytes) and not macs_overflow
    estimated_vram_mb = round(raw_total_vram_bytes / (1024.0 * 1024.0), 3)
    integrity_ok = (
        report.nan_inf_weight_count == 0
        and report.numeric_coverage == "COMPLETE"
        and not bool(report.has_external_data)
    )
    macs_ok = (not macs_overflow) and (macs_status == "COMPLETE") and (unestimated_nodes == 0)
    # Compare unrounded latency & unrounded VRAM bytes (M-10) and fail closed on overflow/incomplete MACs (H-05/H-06).
    within_budget = (raw_estimated_ms * hz <= 1000.0) and vram_within_budget and integrity_ok and macs_ok
    return {
        "file_name": report.file_name,
        "parameter_count": report.parameter_count,
        "node_count": report.node_count,
        "estimated_macs": estimated_macs,
        "macs_status": macs_status,
        "macs_overflow": macs_overflow,
        "unestimated_node_count": unestimated_nodes,
        "macs_by_precision": macs_by_prec,
        "quantized_op_count": quantized_op_count,
        "dominant_weight_dtype": dominant_dtype,
        "estimator_model": "roofline-macs-v3",
        "hardware": hardware,
        "hardware_label": hw_label,
        "control_hz": int(hz),
        "budget_ms": budget_ms,
        "static_estimate_ms": estimated_ms,
        "estimated_ms": estimated_ms,
        "effective_ms": estimated_ms,
        "verdict_basis": "STATIC_HEURISTIC_ONLY",
        "initializers_in_graph_inputs_count": inits_in_inputs,
        "total_activation_traffic_bytes": act_traffic_bytes,
        "utilization_pct": utilization_pct,
        "estimated_vram_mb": estimated_vram_mb,
        "estimated_activation_bytes": act_bytes,
        "vram_budget_mb": vram_budget_mb,
        "weights_within_budget": weights_within_budget,
        "vram_within_budget": vram_within_budget,
        "nan_inf_weight_count": report.nan_inf_weight_count,
        "tensor_issue_count": report.tensor_issue_count,
        "tensor_findings": report.tensor_findings,
        "numeric_coverage": report.numeric_coverage,
        "external_data_verified": report.external_data_verified,
        "has_external_data": report.has_external_data,
        "external_data_missing": report.external_data_missing,
        "integrity_ok": integrity_ok,
        "within_budget": within_budget,
        "budget_status": "WITHIN_BUDGET" if within_budget else "OVER_BUDGET",
        "heuristic_estimate": True,
        "disclaimer": "Static roofline MACs/bandwidth/dtype heuristic — run --measure on target hardware for measured latency.",
        "file_sha256": report.file_sha256,
    }


_MAX_ONNX_MEASURE_DIMS = 16
_MAX_ONNX_MEASURE_INPUT_ELEMS = 64 * 1024 * 1024
_MAX_ONNX_MEASURE_INPUT_BYTES = 256 * 1024 * 1024
_MAX_ONNX_MEASURE_TOTAL_BYTES = 512 * 1024 * 1024
_MAX_ONNX_MEASURE_SECONDS = 30.0


def _match_target_hardware(hardware: str, arch: str, system: str, provider: str) -> bool:
    """Return True only when the local host & ORT provider positively match target_hardware."""
    arch_l = arch.strip().lower()
    sys_l = system.strip().lower()
    prov_l = provider.strip().lower()
    if hardware == "x86-cpu":
        # Must positively confirm 8 PHYSICAL cores + AVX-512 CPU matching _EDGE_HARDWARE_MULTIPLIERS label.
        if sys_l != "linux" or arch_l not in ("x86_64", "amd64") or prov_l != "cpuexecutionprovider":
            return False
        try:
            cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").lower()
        except OSError:
            return False
        if not any(line.startswith("flags") and "avx512f" in line.split() for line in cpuinfo.splitlines()):
            return False
        phys_cores: set[tuple[str, str]] = set()
        for block in cpuinfo.split("\n\n"):
            phys_id: str | None = None
            core_id: str | None = None
            for line in block.splitlines():
                if ":" not in line:
                    continue
                k, v = line.split(":", 1)
                ks = k.strip()
                if ks == "physical id":
                    phys_id = v.strip()
                elif ks == "core id":
                    core_id = v.strip()
            if phys_id is not None and core_id is not None:
                phys_cores.add((phys_id, core_id))
        return len(phys_cores) == 8
    if hardware in ("orin-nano", "orin-agx") and sys_l == "linux" and arch_l in ("aarch64", "arm64"):
        if "cuda" not in prov_l and "tensorrt" not in prov_l:
            return False
        dt_path = Path("/proc/device-tree/model")
        try:
            model_txt = dt_path.read_text(encoding="utf-8", errors="ignore").lower()
        except OSError:
            return False
        if hardware == "orin-nano":
            return ("orin nano" in model_txt) or ("nano orin" in model_txt)
        return ("orin agx" in model_txt) or ("agx orin" in model_txt)
    return False


def _measure_onnx_latency(
    model_path: Path,
    report: object,
    hardware: str,
    hz: int,
    runs: int,
) -> dict[str, object]:
    """Measure live local ONNX Runtime inference latency (p50/p95/mean) with fail-closed integrity checks."""
    import platform
    import time

    if hz <= 0 or hz.bit_length() > 1023:
        raise ValueError("--hz must be a positive, finite control rate.")
    if runs < 1 or runs > 200:
        raise ValueError("--measure-runs must be between 1 and 200.")

    static_payload = _estimate_onnx_latency(model_path, hardware, hz, report=report)
    static_estimate_ms = float(static_payload["static_estimate_ms"])
    static_vram_ok = bool(static_payload.get("vram_within_budget", True))
    static_macs_ok = (
        not bool(static_payload.get("macs_overflow", False))
        and str(static_payload.get("macs_status", "COMPLETE")) == "COMPLETE"
        and int(static_payload.get("unestimated_node_count", 0) or 0) == 0
    )
    loadavg_1m = None
    try:
        loadavg_1m = round(os.getloadavg()[0], 2)
    except (AttributeError, OSError):
        loadavg_1m = None
    # Only report hardware_matched=True when exact target hardware identity is positively verified.
    hardware_matched = False
    host_context = {
        "arch": platform.machine(),
        "os": platform.system(),
        "loadavg_1m": loadavg_1m,
        "target_hardware": hardware,
        "hardware_matched": hardware_matched,
    }

    hw_label, _mult, vram_budget_mb = _EDGE_HARDWARE_MULTIPLIERS[hardware]
    budget_ms = round(1000.0 / float(hz), 3)
    estimated_vram_mb = float(static_payload.get("estimated_vram_mb", 0.0))
    vram_within_budget = static_vram_ok
    integrity_ok = (
        report.nan_inf_weight_count == 0
        and report.numeric_coverage == "COMPLETE"
        and not bool(report.has_external_data)
    )

    if not integrity_ok:
        return {
            "file_name": report.file_name,
            "parameter_count": report.parameter_count,
            "node_count": report.node_count,
            "hardware": hardware,
            "hardware_label": hw_label,
            "control_hz": int(hz),
            "budget_ms": budget_ms,
            "static_estimate_ms": static_estimate_ms,
            "estimated_ms": static_estimate_ms,
            "effective_ms": 0.0,
            "verdict_basis": "INTEGRITY_BLOCKED",
            "budget_status": "INTEGRITY_BLOCKED",
            "host_context": host_context,
            "initializers_in_graph_inputs_count": int(getattr(report, "initializers_in_graph_inputs_count", 0) or 0),
            "total_activation_traffic_bytes": int(getattr(report, "total_activation_traffic_bytes", 0) or 0),
            "measured_p50_ms": None,
            "measured_p95_ms": None,
            "measured_mean_ms": None,
            "measure_runs": 0,
            "execution_provider": None,
            "utilization_pct": 0.0,
            "estimated_vram_mb": estimated_vram_mb,
            "vram_budget_mb": vram_budget_mb,
            "vram_within_budget": vram_within_budget,
            "nan_inf_weight_count": report.nan_inf_weight_count,
            "tensor_issue_count": report.tensor_issue_count,
            "tensor_findings": report.tensor_findings,
            "numeric_coverage": report.numeric_coverage,
            "external_data_verified": report.external_data_verified,
            "has_external_data": report.has_external_data,
            "external_data_missing": report.external_data_missing,
            "integrity_ok": False,
            "within_budget": False,
            "heuristic_estimate": False,
            "disclaimer": "Integrity check failed (non-finite weights or incomplete numeric coverage); live ONNX Runtime inference was refused.",
            "file_sha256": report.file_sha256,
        }

    try:
        import numpy as np  # type: ignore[import-not-found]
        import onnxruntime as ort  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "--measure requires onnxruntime and numpy. Install with: pip install onnxruntime numpy"
        ) from exc

    dtype_map = {
        "tensor(float)": (np.float32, 4),
        "tensor(float16)": (np.float16, 2),
        "tensor(double)": (np.float64, 8),
        "tensor(int64)": (np.int64, 8),
        "tensor(int32)": (np.int32, 4),
        "tensor(int16)": (np.int16, 2),
        "tensor(int8)": (np.int8, 1),
        "tensor(uint8)": (np.uint8, 1),
        "tensor(bool)": (np.bool_, 1),
    }
    measure_deadline = time.perf_counter() + _MAX_ONNX_MEASURE_SECONDS
    session = ort.InferenceSession(str(model_path))
    if time.perf_counter() > measure_deadline:
        raise TimeoutError(
            f"ONNX measurement exceeded {_MAX_ONNX_MEASURE_SECONDS:.0f}s wall-clock safety limit."
        )
    feed: dict[str, object] = {}
    total_input_bytes = 0
    for inp in session.get_inputs():
        if len(inp.shape) > _MAX_ONNX_MEASURE_DIMS:
            raise ValueError(
                f"ONNX input '{inp.name}' rank ({len(inp.shape)}) exceeds measurement safety limit ({_MAX_ONNX_MEASURE_DIMS})."
            )
        shape = [d if isinstance(d, int) and not isinstance(d, bool) and d > 0 else 1 for d in inp.shape]
        dtype, itemsize = dtype_map.get(inp.type, (np.float32, 4))
        elems = 1
        for dim in shape:
            elems *= dim
            if elems > _MAX_ONNX_MEASURE_INPUT_ELEMS:
                raise ValueError(
                    f"ONNX input '{inp.name}' element count exceeds measurement safety limit ({_MAX_ONNX_MEASURE_INPUT_ELEMS})."
                )
        nbytes = elems * itemsize
        if nbytes > _MAX_ONNX_MEASURE_INPUT_BYTES or (total_input_bytes + nbytes) > _MAX_ONNX_MEASURE_TOTAL_BYTES:
            raise ValueError(
                f"ONNX input '{inp.name}' allocation ({nbytes} bytes) exceeds measurement safety limit."
            )
        total_input_bytes += nbytes
        feed[inp.name] = np.zeros(shape, dtype=dtype)
    for _ in range(3):
        if time.perf_counter() > measure_deadline:
            raise TimeoutError(
                f"ONNX measurement exceeded {_MAX_ONNX_MEASURE_SECONDS:.0f}s wall-clock safety limit."
            )
        session.run(None, feed)
        if time.perf_counter() > measure_deadline:
            raise TimeoutError(
                f"ONNX measurement exceeded {_MAX_ONNX_MEASURE_SECONDS:.0f}s wall-clock safety limit."
            )
    latencies_ms: list[float] = []
    for _ in range(runs):
        if time.perf_counter() > measure_deadline:
            raise TimeoutError(
                f"ONNX measurement exceeded {_MAX_ONNX_MEASURE_SECONDS:.0f}s wall-clock safety limit."
            )
        t0 = time.perf_counter()
        session.run(None, feed)
        t1 = time.perf_counter()
        if t1 > measure_deadline:
            raise TimeoutError(
                f"ONNX measurement exceeded {_MAX_ONNX_MEASURE_SECONDS:.0f}s wall-clock safety limit."
            )
        latencies_ms.append((t1 - t0) * 1000.0)
    # Re-verify model bytes haven't changed on disk between inspect and ORT session creation (M08).
    post_sha = hashlib.sha256(read_bounded_input_bytes(model_path)).hexdigest()
    if post_sha != report.file_sha256:
        raise ValueError("ONNX model file changed between static inspection and runtime measurement.")
    latencies_ms.sort()
    raw_p50_ms = latencies_ms[int(0.50 * (len(latencies_ms) - 1))]
    p95_idx = min(len(latencies_ms) - 1, math.ceil(0.95 * len(latencies_ms)) - 1)
    raw_p95_ms = latencies_ms[p95_idx]
    p50_ms = round(raw_p50_ms, 3)
    p95_ms = round(raw_p95_ms, 3)
    mean_ms = round(sum(latencies_ms) / len(latencies_ms), 3)
    utilization_pct = round(raw_p95_ms * (hz / 10.0), 2)
    providers = session.get_providers()
    provider = providers[0] if providers else "unknown"
    hardware_matched = _match_target_hardware(
        hardware, host_context["arch"], host_context["os"], provider
    )
    host_context["hardware_matched"] = hardware_matched
    # Use unrounded raw_p95_ms, full static VRAM+overflow check, and require exact target hardware match.
    measured_basis = "MEASURED" if hardware_matched else "MEASURED_HOST_ONLY"
    within_budget = (
        (raw_p95_ms * hz <= 1000.0)
        and vram_within_budget
        and static_macs_ok
        and integrity_ok
        and hardware_matched
    )
    if not (vram_within_budget and static_macs_ok):
        budget_status = "OVER_BUDGET"
    elif not hardware_matched:
        budget_status = "INCONCLUSIVE_HOST_ONLY"
    elif raw_p95_ms * hz <= 1000.0:
        budget_status = "WITHIN_BUDGET"
    else:
        budget_status = "OVER_BUDGET"
    return {
        "file_name": report.file_name,
        "parameter_count": report.parameter_count,
        "node_count": report.node_count,
        "hardware": hardware,
        "hardware_label": hw_label,
        "control_hz": int(hz),
        "budget_ms": budget_ms,
        "static_estimate_ms": static_estimate_ms,
        "estimated_ms": static_estimate_ms,
        "effective_ms": p95_ms,
        "verdict_basis": measured_basis,
        "budget_status": budget_status,
        "macs_status": static_payload.get("macs_status", "COMPLETE"),
        "macs_overflow": bool(static_payload.get("macs_overflow", False)),
        "unestimated_node_count": int(static_payload.get("unestimated_node_count", 0) or 0),
        "host_context": host_context,
        "initializers_in_graph_inputs_count": int(getattr(report, "initializers_in_graph_inputs_count", 0) or 0),
        "total_activation_traffic_bytes": int(getattr(report, "total_activation_traffic_bytes", 0) or 0),
        "measured_p50_ms": p50_ms,
        "measured_p95_ms": p95_ms,
        "measured_mean_ms": mean_ms,
        "measure_runs": runs,
        "execution_provider": provider,
        "utilization_pct": utilization_pct,
        "estimated_vram_mb": estimated_vram_mb,
        "vram_budget_mb": vram_budget_mb,
        "vram_within_budget": vram_within_budget,
        "nan_inf_weight_count": report.nan_inf_weight_count,
        "tensor_issue_count": report.tensor_issue_count,
        "tensor_findings": report.tensor_findings,
        "numeric_coverage": report.numeric_coverage,
        "external_data_verified": report.external_data_verified,
        "has_external_data": report.has_external_data,
        "external_data_missing": report.external_data_missing,
        "integrity_ok": integrity_ok,
        "within_budget": within_budget,
        "heuristic_estimate": False,
        "disclaimer": "Measured local ONNX Runtime p95 inference latency (zero-input warmup + timed runs).",
        "file_sha256": report.file_sha256,
    }


def _cmd_check_onnx_budget(args: argparse.Namespace) -> int:
    if bool(getattr(args, "measure", False)):
        report = inspect_onnx_file(args.input)
        payload = _measure_onnx_latency(
            args.input,
            report,
            args.hardware,
            args.hz,
            int(getattr(args, "measure_runs", 20)),
        )
    else:
        payload = _estimate_onnx_latency(args.input, args.hardware, args.hz)
    within_budget = bool(payload["within_budget"])
    budget_status = str(payload.get("budget_status") or ("WITHIN_BUDGET" if within_budget else "OVER_BUDGET"))
    _status_labels = {
        "WITHIN_BUDGET": "WITHIN BUDGET",
        "INCONCLUSIVE_HOST_ONLY": "INCONCLUSIVE (HOST ONLY)",
        "INTEGRITY_BLOCKED": "INTEGRITY BLOCKED",
        "OVER_BUDGET": "OVER BUDGET",
    }
    status_label = _status_labels.get(budget_status, budget_status.replace("_", " "))
    if getattr(args, "json", None):
        _atomic_write_text(args.json, json.dumps(payload, indent=2) + "\n")
        payload["json_path"] = str(args.json)
    if _github_output_requested(args):
        eff_ms = float(payload.get("effective_ms", payload["estimated_ms"]))
        basis = str(payload.get("verdict_basis", "STATIC_HEURISTIC_ONLY"))
        budget_md = "\n".join(
            [
                f"## WorldFlux ONNX Edge Latency Budget (`{_md_inline(payload['file_name'])}`)",
                "",
                f"- Verdict: **`{status_label}`** (`{eff_ms:.3f} ms` [{basis}] / `{payload['budget_ms']:.3f} ms` · `{payload['utilization_pct']:.1f}%` on `{args.hardware}` @ `{args.hz} Hz`)",
            ]
        )
        _write_github_env(
            budget_md,
            {
                "passed": "true" if within_budget else "false",
                "verdict": budget_status,
                "failure_count": "0" if within_budget else "1",
                "report_sha256": str(payload["file_sha256"]),
                "report_path": "",
                "json_path": str(args.json) if getattr(args, "json", None) else "",
                "sarif_path": "",
            },
            write_summary=bool(getattr(args, "github_summary", False)),
        )
    if args.format == "text":
        eff_ms = float(payload.get("effective_ms", payload["estimated_ms"]))
        basis = str(payload.get("verdict_basis", "STATIC_HEURISTIC_ONLY"))
        extra = (
            f" (static={payload['static_estimate_ms']:.3f}ms)"
            if basis in ("MEASURED", "MEASURED_HOST_ONLY") and "static_estimate_ms" in payload
            else ""
        )
        print(
            f"WorldFlux ONNX Budget | {status_label} [{basis}] | {payload['file_name']} on {args.hardware} @ {args.hz}Hz | "
            f"{eff_ms:.3f}ms / {payload['budget_ms']:.3f}ms ({payload['utilization_pct']:.1f}%){extra}"
        )
    else:
        print(json.dumps(payload, indent=2))
    if bool(getattr(args, "measure", False)) and not bool(payload.get("integrity_ok", True)):
        return 2
    if args.fail_on == "over-budget" and not within_budget:
        return 2
    return 0


def _cmd_attest(args: argparse.Namespace) -> int:
    bundle_dir: Path = args.bundle_dir
    manifest, verified_items, mismatch_files = _verify_bundle_manifest(bundle_dir)
    if manifest is None:
        print(json.dumps({"error": f"Missing manifest.json in {bundle_dir}"}))
        return 2
    if mismatch_files or not verified_items:
        print(json.dumps({"verified": False, "mismatch_or_missing": mismatch_files}, indent=2))
        return 2

    stmt = {
        "_type": "https://in-toto.io/Statement/v1",
        "subject": [{"name": fname, "digest": {"sha256": sha}} for fname, _, sha in verified_items],
        "predicateType": "https://worldflux.ai/attestation/safety-p01-p12/v1",
        "predicate": {
            "builder": {"id": f"worldflux-cli@{__version__}", "runtime_dependencies": 0},
            "policy_name": str(manifest.get("policy_name", "iso15066")),
            "bundle_sha256": str(manifest.get("bundle_sha256", "")),
            "fleet_pass_rate_pct": manifest.get("fleet_pass_rate_pct", 0),
            "standards_mapped": manifest.get("standards_mapped") or [],
            "signature_status": "unsigned_integrity_statement",
            "disclaimer": "Unsigned SHA-256 integrity provenance statement. Run `wflux sign` / `wflux verify-sig` with HMAC-SHA256 or Ed25519 keys for cryptographic authenticity.",
        },
    }
    stmt_json = json.dumps(stmt, indent=2) + "\n"
    if getattr(args, "out", None):
        _atomic_write_text(args.out, stmt_json)

    if args.format == "text":
        print(
            f"WorldFlux SLSA / in-toto v1 | Subjects: {len(verified_items)} | "
            f"Policy: {manifest.get('policy_name')} | Bundle: {str(manifest.get('bundle_sha256', ''))[:16]}"
        )
    else:
        print(stmt_json.rstrip("\n"))
    return 0


def _cmd_benchmark_compare(args: argparse.Namespace) -> int:
    base = _estimate_onnx_latency(args.baseline, args.hardware, args.hz)
    cand = _estimate_onnx_latency(args.candidate, args.hardware, args.hz)
    base_ms = float(base["estimated_ms"])
    cand_ms = float(cand["estimated_ms"])
    delta_ms = round(cand_ms - base_ms, 3)
    regression = (cand_ms > base_ms * 1.10) or (not bool(cand["within_budget"]))
    payload = {
        "hardware": args.hardware,
        "control_hz": int(args.hz),
        "budget_ms": cand["budget_ms"],
        "baseline": base,
        "candidate": cand,
        "latency_delta_ms": delta_ms,
        "parameter_delta": int(cand["parameter_count"]) - int(base["parameter_count"]),
        "node_delta": int(cand["node_count"]) - int(base["node_count"]),
        "regression_detected": regression,
    }
    if args.format == "text":
        verdict = "LATENCY REGRESSION" if regression else "WITHIN BUDGET / CLEAN"
        print(
            f"WorldFlux ONNX A/B | {verdict} | {base['file_name']} ({base_ms:.3f}ms) -> "
            f"{cand['file_name']} ({cand_ms:.3f}ms) | Delta: {delta_ms:+.3f}ms @ {args.hz}Hz"
        )
    else:
        print(json.dumps(payload, indent=2))
    if args.fail_on == "slower" and regression:
        return 2
    return 0


def _cmd_verify_attest(args: argparse.Namespace) -> int:
    stmt_path: Path = args.statement_json
    bundle_dir: Path = args.bundle_dir
    if not stmt_path.is_file():
        print(json.dumps({"verified": False, "error": f"Missing statement: {stmt_path}"}))
        return 2
    try:
        stmt = json.loads(stmt_path.read_text(encoding="utf-8"))
    except Exception:
        print(json.dumps({"verified": False, "error": "Malformed JSON in attestation statement."}))
        return 2
    if not isinstance(stmt, dict):
        print(json.dumps({"verified": False, "error": "Attestation statement must be a JSON object."}))
        return 2

    manifest, verified_items, mismatch_files = _verify_bundle_manifest(bundle_dir)
    if manifest is None:
        print(json.dumps({"verified": False, "error": "Missing or invalid bundle manifest.json.", "mismatch_or_missing": mismatch_files}))
        return 2

    subjects = stmt.get("subject") if isinstance(stmt.get("subject"), list) else []
    valid_type = stmt.get("_type") == "https://in-toto.io/Statement/v1"
    valid_pred_type = stmt.get("predicateType") == "https://worldflux.ai/attestation/safety-p01-p12/v1"
    missing_subjects: list[str] = []
    mismatched_subjects: list[str] = []
    stmt_names: set[str] = set()

    for sub_item in subjects:
        if not isinstance(sub_item, dict):
            mismatched_subjects.append("<invalid_subject>")
            continue
        fname = str(sub_item.get("name", ""))
        stmt_names.add(fname)
        digest_obj = sub_item.get("digest")
        if not isinstance(digest_obj, dict):
            mismatched_subjects.append(f"{fname} (invalid_digest)")
            continue
        expected_sha = str(digest_obj.get("sha256", "")).lower()
        raw = _read_confined_regular_file(bundle_dir, fname)
        if raw is None:
            fpath = _safe_bundle_path(bundle_dir, fname)
            if fpath is None:
                mismatched_subjects.append(f"{fname} (path_traversal_rejected)")
            else:
                missing_subjects.append(fname)
            continue
        actual_sha = hashlib.sha256(raw).hexdigest()
        if actual_sha != expected_sha:
            mismatched_subjects.append(fname)

    manifest_names = {fname for fname, _, _ in verified_items}
    omitted_manifest_subjects = sorted(manifest_names - stmt_names)
    unexpected_subjects = sorted(stmt_names - manifest_names)
    predicate = stmt.get("predicate") if isinstance(stmt.get("predicate"), dict) else {}
    manifest_match = (
        not mismatch_files
        and not omitted_manifest_subjects
        and not unexpected_subjects
        and bool(predicate.get("bundle_sha256"))
        and str(manifest.get("bundle_sha256", "")).lower() == str(predicate.get("bundle_sha256", "")).lower()
        and str(predicate.get("policy_name", "")) == str(manifest.get("policy_name", ""))
        and predicate.get("fleet_pass_rate_pct") == manifest.get("fleet_pass_rate_pct")
    )

    verified = (
        valid_type
        and valid_pred_type
        and len(subjects) > 0
        and not missing_subjects
        and not mismatched_subjects
        and manifest_match
    )
    payload = {
        "verified": verified,
        "subject_count": len(subjects),
        "missing_subjects": missing_subjects,
        "mismatched_subjects": mismatched_subjects,
        "omitted_manifest_subjects": omitted_manifest_subjects,
        "unexpected_subjects": unexpected_subjects,
        "manifest_mismatches": mismatch_files,
        "manifest_bundle_match": manifest_match,
    }
    if args.format == "text":
        status = "VERIFIED" if verified else "FAILED"
        print(
            f"WorldFlux Attestation {status} | Subjects: {len(subjects)} | "
            f"Missing: {len(missing_subjects)} | Mismatched: {len(mismatched_subjects)}"
        )
    else:
        print(json.dumps(payload, indent=2))
    return 0 if verified else 2


_ED25519_SPKI_PREFIX = b"\x30\x2a\x30\x05\x06\x03\x2b\x65\x70\x03\x21\x00"
_ED25519_OID_DER = b"\x06\x03\x2b\x65\x70"


def _is_asn1_sequence_exact(data: bytes) -> bool:
    if len(data) < 32 or data[0] != 0x30:
        return False
    lb = data[1]
    if lb < 0x80:
        return 2 + lb == len(data)
    n_len_bytes = lb & 0x7F
    if n_len_bytes not in (1, 2) or 2 + n_len_bytes > len(data):
        return False
    content_len = int.from_bytes(data[2 : 2 + n_len_bytes], "big")
    return 2 + n_len_bytes + content_len == len(data)


def _extract_pem_der(key_bytes: bytes, pem_label: str) -> bytes | None:
    if key_bytes.count(b"-----BEGIN ") != 1 or key_bytes.count(b"-----END ") != 1:
        return None
    begin_tok = f"-----BEGIN {pem_label}-----".encode("ascii")
    end_tok = f"-----END {pem_label}-----".encode("ascii")
    start = key_bytes.find(begin_tok)
    if start < 0:
        return None
    start += len(begin_tok)
    end = key_bytes.find(end_tok, start)
    if end < 0:
        return None
    # Reject extraneous PEM content outside the single validated block
    if key_bytes[: start - len(begin_tok)].strip() or key_bytes[end + len(end_tok) :].strip():
        return None
    b64_body = b"".join(key_bytes[start:end].split())
    try:
        return base64.b64decode(b64_body, validate=True)
    except Exception:
        return None


def _encode_single_pem(der_bytes: bytes, pem_label: str) -> str:
    b64 = base64.b64encode(der_bytes).decode("ascii")
    lines = [b64[i : i + 64] for i in range(0, len(b64), 64)]
    return f"-----BEGIN {pem_label}-----\n" + "\n".join(lines) + f"\n-----END {pem_label}-----\n"


def _looks_like_asymmetric_key(key_bytes: bytes) -> bool:
    if b"-----BEGIN " in key_bytes:
        return True
    stripped = key_bytes.strip()
    if stripped.startswith(
        (
            b"ssh-ed25519",
            b"ssh-rsa",
            b"ecdsa-sha2-",
            b"ssh-dss",
            b"sk-ssh-",
            b"sk-ecdsa-",
        )
    ):
        return True
    if stripped.startswith(b"{"):
        try:
            obj = json.loads(stripped.decode("utf-8"))
            if isinstance(obj, dict) and isinstance(obj.get("kty"), str):
                return True
        except Exception:
            pass
    # X.509 SubjectPublicKeyInfo DER header for Ed25519 (OID 1.3.101.112)
    if stripped.startswith(_ED25519_SPKI_PREFIX) and len(stripped) == 44:
        return True
    # Exact ASN.1 SEQUENCE DER PKCS#8 / SPKI keys (any key size, including RSA-2048 294B DER)
    if _is_asn1_sequence_exact(stripped):
        return True
    return False


def _cmd_sign(args: argparse.Namespace) -> int:
    target: Path = args.target
    key_file: Path = args.key_file
    if not target.is_file():
        print(json.dumps({"signed": False, "error": f"Target file not found: {target}"}))
        return 2
    if not key_file.is_file():
        print(json.dumps({"signed": False, "error": f"Key file not found: {key_file}"}))
        return 2

    raw = read_bounded_input_bytes(target)
    sha256_bytes = hashlib.sha256(raw).digest()
    sha256_hex = sha256_bytes.hex()
    tsa_url = getattr(args, "tsa_url", None)
    tsa_token_path = getattr(args, "tsa_token", None)
    if tsa_url and tsa_token_path:
        print(json.dumps({"signed": False, "error": "Pass either --tsa-url or --tsa-token, not both."}))
        return 2
    alg = str(args.algorithm)
    if alg == "hmac-sha256":
        key_bytes = read_bounded_input_bytes(key_file, max_bytes=1024 * 1024).strip(b"\r\n")
        if _looks_like_asymmetric_key(key_bytes):
            print(json.dumps({"signed": False, "error": "Asymmetric PEM/DER key cannot be used for hmac-sha256."}))
            return 2
        if not key_bytes:
            print(json.dumps({"signed": False, "error": "Empty HMAC key file."}))
            return 2
        sig_value = hmac.new(key_bytes, raw, hashlib.sha256).hexdigest()
    else:
        key_bytes = read_bounded_input_bytes(key_file, max_bytes=1024 * 1024)
        priv_der = _extract_pem_der(key_bytes, "PRIVATE KEY")
        if priv_der is None or _ED25519_OID_DER not in priv_der or len(priv_der) > 128:
            print(json.dumps({"signed": False, "error": "Ed25519 signer requires a PKCS#8 Ed25519 PEM private key (OID 1.3.101.112)."}))
            return 2
        openssl = shutil.which("openssl")
        if not openssl:
            print(json.dumps({"signed": False, "error": "OpenSSL binary not found for Ed25519 signing."}))
            return 2
        with tempfile.NamedTemporaryFile(mode="w", encoding="ascii", suffix=".pem", delete=False) as tf_key:
            tf_key.write(_encode_single_pem(priv_der, "PRIVATE KEY"))
            tmp_key = Path(tf_key.name)
        if os.name == "posix":
            os.chmod(tmp_key, 0o600)
        try:
            try:
                proc = subprocess.run(
                    [openssl, "pkeyutl", "-sign", "-inkey", str(tmp_key), "-rawin", "-in", str(target)],
                    capture_output=True,
                    check=False,
                    timeout=30.0,
                )
            except subprocess.TimeoutExpired:
                print(json.dumps({"signed": False, "error": "Ed25519 signing timed out after 30s."}))
                return 2
        finally:
            tmp_key.unlink(missing_ok=True)
        if proc.returncode != 0:
            print(json.dumps({"signed": False, "error": proc.stderr.decode("utf-8", errors="replace").strip()}))
            return 2
        sig_value = base64.b64encode(proc.stdout).decode("ascii")

    envelope: dict[str, Any] = {
        "schema": "worldflux-sig-v1",
        "algorithm": alg,
        "target_name": target.name,
        "target_sha256": sha256_hex,
        "signature": sig_value,
        "signed_by": f"worldflux-cli@{__version__}",
    }
    if tsa_url or tsa_token_path:
        try:
            if tsa_url:
                tsr_der, tsa_info = request_timestamp_token(
                    sha256_bytes,
                    str(tsa_url),
                    timeout_sec=float(getattr(args, "tsa_timeout", 10.0)),
                )
                tsa_source = str(tsa_url)
            else:
                tok_file = Path(tsa_token_path)
                if not tok_file.is_file():
                    raise FileNotFoundError(f"TSA token file not found: {tok_file}")
                tsr_der = read_bounded_input_bytes(tok_file, max_bytes=16 * 1024 * 1024)
                tsa_info = parse_and_verify_timestamp_response(tsr_der, sha256_bytes)
                tsa_source = "offline-token"
        except Exception as exc:
            print(json.dumps({"signed": False, "error": f"RFC 3161 timestamping failed: {exc}"}))
            return 2
        envelope["rfc3161_timestamp"] = {
            "schema": "rfc3161-tsr-v1",
            "tsa_url": tsa_source,
            "gen_time_utc": tsa_info["gen_time_utc"],
            "serial_hex": tsa_info["serial_hex"],
            "tsr_sha256": hashlib.sha256(tsr_der).hexdigest(),
            "tsr_der_b64": base64.b64encode(tsr_der).decode("ascii"),
        }
    out_path = args.out or Path(f"{target}.sig.json")
    _atomic_write_text(out_path, json.dumps(envelope, indent=2) + "\n")
    if args.format == "text":
        print(f"WorldFlux Signed | {target.name} | {alg} | {out_path} | SHA-256: {sha256_hex[:16]}")
    else:
        print(json.dumps({"signed": True, "out": str(out_path), **envelope}, indent=2))
    return 0


def _cmd_verify_sig(args: argparse.Namespace) -> int:
    target: Path = args.target
    sig_path: Path = args.signature
    key_file: Path = args.key_file
    if not target.is_file() or not sig_path.is_file() or not key_file.is_file():
        print(json.dumps({"verified": False, "error": "Target, signature, or key file missing."}))
        return 2
    try:
        envelope = json.loads(sig_path.read_text(encoding="utf-8"))
    except Exception:
        print(json.dumps({"verified": False, "error": "Malformed signature envelope JSON."}))
        return 2
    if not isinstance(envelope, dict) or envelope.get("schema") != "worldflux-sig-v1":
        print(json.dumps({"verified": False, "error": "Invalid signature envelope JSON or schema."}))
        return 2
    alg = str(envelope.get("algorithm", ""))
    pinned_alg = getattr(args, "algorithm", None)
    expected_name = str(envelope.get("target_name", "")).strip()
    name_ok = not expected_name or expected_name == target.name
    expected_sha = str(envelope.get("target_sha256", "")).lower()
    raw = read_bounded_input_bytes(target)
    actual_sha_bytes = hashlib.sha256(raw).digest()
    actual_sha = actual_sha_bytes.hex()
    sha_ok = hmac.compare_digest(actual_sha, expected_sha)
    sig_ok = False
    err_msg = ""

    tsa_meta = envelope.get("rfc3161_timestamp")
    tsa_present = isinstance(tsa_meta, dict)
    require_tsa = bool(getattr(args, "require_tsa", False))
    tsa_ca_file = getattr(args, "tsa_ca_file", None)
    tsa_ok = True
    tsa_imprint_valid: bool | None = None
    tsa_gen_time_utc: str | None = None
    tsa_serial_hex: str | None = None
    tsa_crypto_verified = False

    if envelope.get("rfc3161_timestamp") is not None and not tsa_present:
        tsa_ok = False
        tsa_imprint_valid = False
        err_msg = "Malformed rfc3161_timestamp object inside signature envelope."
    elif tsa_present:
        try:
            tsr_der = base64.b64decode(str(tsa_meta.get("tsr_der_b64", "")), validate=True)
            claimed_tsr_sha = str(tsa_meta.get("tsr_sha256", "")).lower()
            if claimed_tsr_sha and not hmac.compare_digest(hashlib.sha256(tsr_der).hexdigest(), claimed_tsr_sha):
                raise ValueError("rfc3161_timestamp tsr_sha256 mismatch.")
            tsa_info = parse_and_verify_timestamp_response(
                tsr_der,
                actual_sha_bytes,
                ca_file=Path(tsa_ca_file) if tsa_ca_file else None,
            )
            tsa_imprint_valid = True
            tsa_gen_time_utc = str(tsa_info["gen_time_utc"])
            tsa_serial_hex = str(tsa_info["serial_hex"])
            tsa_crypto_verified = bool(tsa_info["crypto_verified"])
            if require_tsa and tsa_ca_file and not tsa_crypto_verified:
                tsa_ok = False
                err_msg = "TSA cryptographic certificate verification failed."
        except Exception as exc:
            tsa_ok = False
            tsa_imprint_valid = False
            err_msg = f"RFC 3161 timestamp verification failed: {exc}"
    elif require_tsa:
        tsa_ok = False
        err_msg = "Missing rfc3161_timestamp while --require-tsa is enabled."

    if not tsa_ok:
        pass
    elif not name_ok:
        err_msg = f"Target filename mismatch: envelope signed {expected_name!r}, verified target is {target.name!r}."
    elif pinned_alg and alg != pinned_alg:
        err_msg = f"Algorithm mismatch: envelope claims {alg!r}, verifier requires {pinned_alg!r}."
    elif alg == "hmac-sha256":
        key_bytes = read_bounded_input_bytes(key_file, max_bytes=1024 * 1024).strip(b"\r\n")
        if _looks_like_asymmetric_key(key_bytes):
            err_msg = "Algorithm confusion rejected: asymmetric PEM/DER key cannot be used for hmac-sha256."
        elif not key_bytes:
            err_msg = "Empty HMAC key file."
        else:
            expected_sig = hmac.new(key_bytes, raw, hashlib.sha256).hexdigest()
            sig_ok = hmac.compare_digest(expected_sig, str(envelope.get("signature", "")).lower())
    elif alg == "ed25519":
        key_bytes = read_bounded_input_bytes(key_file, max_bytes=1024 * 1024)
        spki_der = _extract_pem_der(key_bytes, "PUBLIC KEY")
        if spki_der is None or len(spki_der) != 44 or not spki_der.startswith(_ED25519_SPKI_PREFIX):
            err_msg = "Ed25519 verifier requires a valid Ed25519 SPKI PEM public key (OID 1.3.101.112)."
        else:
            openssl = shutil.which("openssl")
            if not openssl:
                err_msg = "OpenSSL binary not found for Ed25519 verification."
            else:
                try:
                    sig_raw = base64.b64decode(str(envelope.get("signature", "")), validate=True)
                except Exception:
                    sig_raw = b""
                with tempfile.NamedTemporaryFile(delete=False) as tf_sig, tempfile.NamedTemporaryFile(delete=False) as tf_data, tempfile.NamedTemporaryFile(mode="w", encoding="ascii", suffix=".pem", delete=False) as tf_pub:
                    tf_sig.write(sig_raw)
                    tf_data.write(raw)
                    tf_pub.write(_encode_single_pem(spki_der, "PUBLIC KEY"))
                    tmp_sig = Path(tf_sig.name)
                    tmp_data = Path(tf_data.name)
                    tmp_pub = Path(tf_pub.name)
                try:
                    try:
                        proc = subprocess.run(
                            [openssl, "pkeyutl", "-verify", "-pubin", "-inkey", str(tmp_pub), "-sigfile", str(tmp_sig), "-rawin", "-in", str(tmp_data)],
                            capture_output=True,
                            check=False,
                            timeout=30.0,
                        )
                        sig_ok = proc.returncode == 0
                        if not sig_ok:
                            err_msg = proc.stderr.decode("utf-8", errors="replace").strip()
                    except subprocess.TimeoutExpired:
                        sig_ok = False
                        err_msg = "Ed25519 verification timed out after 30s."
                finally:
                    tmp_sig.unlink(missing_ok=True)
                    tmp_data.unlink(missing_ok=True)
                    tmp_pub.unlink(missing_ok=True)
    else:
        err_msg = f"Unsupported signature algorithm: {alg}"

    verified = bool(sha_ok and sig_ok and name_ok and tsa_ok)
    payload: dict[str, Any] = {
        "verified": verified,
        "algorithm": alg,
        "sha256_match": sha_ok,
        "signature_valid": sig_ok,
        "target_name_match": name_ok,
        "target_sha256": actual_sha,
        "tsa_present": tsa_present,
        "tsa_imprint_valid": tsa_imprint_valid,
        "tsa_gen_time_utc": tsa_gen_time_utc,
        "tsa_serial_hex": tsa_serial_hex,
        "tsa_crypto_verified": tsa_crypto_verified,
    }
    if err_msg:
        payload["error"] = err_msg
    if args.format == "text":
        tsa_txt = f" | TSA={tsa_gen_time_utc}" if tsa_imprint_valid and tsa_gen_time_utc else (" | TSA=INVALID" if not tsa_ok else "")
        print(f"WorldFlux Signature {'VERIFIED' if verified else 'FAILED'} | {target.name} | {alg}{tsa_txt}")
    else:
        print(json.dumps(payload, indent=2))
    return 0 if verified else 2


def _cmd_cert_card(args: argparse.Namespace) -> int:
    _guard_report_destinations(args)
    input_path: Path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    policy = _resolve_policy(args)
    ignore_non_kinematic = bool(getattr(args, "ignore_non_kinematic", False))
    rep = audit_bytes(
        input_path.name,
        read_bounded_input_bytes(input_path),
        policy=policy,
        allow_non_kinematic_topics=ignore_non_kinematic,
    )
    status = "PASS" if rep.passed else "FAIL"
    failed_str = ", ".join(rep.failed_axioms) or "none"
    verify_cmd = _build_verify_cmd(
        rep.file_name,
        rep.report_sha256,
        policy,
        policy_path=getattr(args, "policy", None),
        ignore_non_kinematic=ignore_non_kinematic,
    )
    card = "\n".join(
        [
            "---",
            f"safety_verifier: worldflux-cli@{__version__}",
            f"policy_profile: {json.dumps(policy.name, ensure_ascii=False)}",
            f"p01_p12_score: {rep.passed_count}/{rep.evaluated_count}",
            f"min_clearance_m: {rep.min_clearance_m if 'P01' not in rep.not_evaluated_axioms else 'null'}",
            f"receipt_sha256: {rep.report_sha256}",
            "---",
            "",
            f"# WorldFlux Physical AI Safety Model Card (`{_md_inline(rep.file_name)}`)",
            "",
            f"- **Gate Status:** `{status}` (`{rep.passed_count}/{rep.evaluated_count}`)",
            f"- **Policy Profile:** `{_md_inline(policy.name)}`",
            f"- **Minimum Pedestrian Clearance:** `{_clearance_label(rep)}`",
            f"- **P02 samples:** `{rep.unsafe_collision_count if 'P02' not in rep.not_evaluated_axioms else 'not measured'}`",
            f"- **Biometrics / PII Stripped:** `{rep.stripped_biometric_count}` fields",
            f"- **Failed Gates:** `{failed_str}`",
            f"- **Receipt SHA-256:** `{rep.report_sha256}`",
            "",
            f"Reproduce offline with the named files: {_markdown_command(verify_cmd)}",
            "Browser audit: https://worldflux.ai/audit",
            "",
        ]
    )
    if getattr(args, "out", None):
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(card, encoding="utf-8")
    if args.format == "json":
        payload = rep.to_dict()
        payload["policy"] = policy.name
        payload["markdown"] = card
        print(json.dumps(payload, indent=2))
    else:
        print(card.rstrip("\n"))
    return 0


def _cmd_risk_score(args: argparse.Namespace) -> int:
    if args.fail_above is not None and not (0 <= args.fail_above <= 100):
        raise ValueError("--fail-above must be a finite score between 0 and 100.")
    policy = _resolve_policy(args)
    ignore_non_kinematic = bool(getattr(args, "ignore_non_kinematic", False))
    batch = audit_batch_files(args.inputs, policy=policy, allow_non_kinematic_topics=ignore_non_kinematic)
    coverage = measurement_coverage(batch.reports, require_speed=True)
    has_clearance = coverage["measured_clearance_frames"] > 0
    has_contact = coverage["p02_observation_frames"] > 0
    points = {
        "failed_files": batch.failed_files / max(1, batch.file_count) * 40.0,
        "p02": (min(35.0, batch.total_collisions * 17.5)
                if has_contact and coverage["p02_observation_frames"] == coverage["frame_count"] else None),
        "clearance": None,
    }
    if has_clearance and coverage["measured_clearance_frames"] == coverage["frame_count"]:
        deficit = max(0.0, policy.min_clearance_m - batch.worst_clearance_m)
        points["clearance"] = min(25.0, (deficit / max(0.1, policy.min_clearance_m)) * 25.0)
    score = band = None
    if coverage["status"] == "COMPLETE":
        score = round(min(100.0, sum(value for value in points.values() if value is not None)), 2)
        band = ("LOW_RISK" if score <= 15.0 else "MODERATE_RISK" if score <= 40.0
                else "HIGH_RISK" if score <= 70.0 else "CRITICAL_RISK")
    payload = {
        "policy": policy.name,
        "file_count": batch.file_count,
        "failed_files": batch.failed_files,
        "total_collisions": batch.total_collisions if has_contact else None,
        "worst_clearance_m": round(batch.worst_clearance_m, 4) if has_clearance else None,
        "risk_score": score,
        "risk_band": band,
        "status": "SCORED" if score is not None else "INSUFFICIENT_COVERAGE",
        "coverage": coverage,
        "points": points,
    }
    if score is None:
        payload["remediation_hint"] = (
            "Provide fresh speed and clearance measurements on every frame and resolve incomplete decoding. "
            "Available component points are diagnostic only."
        )
    if args.format == "text":
        result = f"{band} ({score:.2f}/100)" if score is not None else "INSUFFICIENT_COVERAGE"
        print(
            f"WorldFlux Fleet Risk Screen | {result} | Policy: {policy.name} | "
            f"Failed: {batch.failed_files}/{batch.file_count} | "
            f"Clearance measurements: {coverage['measured_clearance_frames']}/{coverage['frame_count']} | "
            f"Speed measurements: {coverage['measured_speed_frames']}/{coverage['frame_count']} | "
            f"P02 samples: {batch.total_collisions if has_contact else 'not measured'}"
        )
        if score is None:
            print(payload["remediation_hint"])
    else:
        print(json.dumps(payload, indent=2))
    if args.fail_above is not None and (score is None or score > args.fail_above):
        return 2
    return 0


def _cmd_sanitize(args: argparse.Namespace) -> int:
    rep = sanitize_file(
        args.input,
        args.out,
        strict_allowlist=bool(getattr(args, "strict_allowlist", False)),
        allow_non_kinematic_topics=bool(getattr(args, "ignore_non_kinematic", False)),
    )
    if args.format == "text":
        keys = ", ".join(rep.stripped_biometric_keys) or "none"
        print(
            f"WorldFlux telemetry filter · {rep.mode} [{rep.coverage_status}] | "
            f"Frames: {rep.frame_count} | Removed or masked: {rep.stripped_biometric_count} | Categories: {keys}"
        )
        if rep.output_written:
            print(f"Output SHA-256: {rep.output_sha256}")
        for warning in rep.warnings:
            print(f"  {warning}")
    else:
        print(json.dumps(asdict(rep), indent=2))
    return 0 if rep.output_written else 1


def _collect_watch_files(root: Path) -> list[Path]:
    exts = {".mcap", ".db3", ".bag", ".parquet", ".jsonl", ".json", ".csv"}
    if root.is_file():
        return [root] if root.suffix.lower() in exts else []
    if not root.is_dir():
        return []
    root_resolved = root.resolve()
    out: list[Path] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in exts:
            continue
        if p.is_symlink() and not p.resolve().is_relative_to(root_resolved):
            continue
        out.append(p)
    return out


def _scan_watch_once(
    watch_root: Path,
    policy: SafetyPolicy,
    seen: dict[Path, tuple[int, int]],
    fmt: str,
    *,
    allow_non_kinematic_topics: bool = False,
) -> tuple[list[dict[str, object]], int]:
    changed_events: list[dict[str, object]] = []
    failures = 0
    for path in _collect_watch_files(watch_root):
        try:
            stat = path.stat()
            sig = (int(stat.st_mtime_ns), int(stat.st_size))
            if seen.get(path) == sig:
                continue
            seen[path] = sig
            rep = audit_file(path, policy=policy, allow_non_kinematic_topics=allow_non_kinematic_topics)
            if not rep.passed:
                failures += 1
            evt: dict[str, object] = {
                "file": str(path),
                "passed": rep.passed,
                "score": f"{rep.passed_count}/{len(rep.axioms)}",
                "min_clearance_m": round(rep.min_clearance_m, 3),
                "unsafe_collisions": rep.unsafe_collision_count,
                "failed_axioms": rep.failed_axioms,
                "sha256": rep.report_sha256[:16],
            }
            changed_events.append(evt)
            if fmt == "text":
                status = "PASS" if rep.passed else "FAIL"
                print(
                    f"[WATCH] {status} | {path.name} | {evt['score']} | min={evt['min_clearance_m']:.2f}m | sha={evt['sha256']}"
                )
        except Exception as exc:
            failures += 1
            err_evt: dict[str, object] = {
                "file": str(path),
                "passed": False,
                "error": str(exc),
            }
            changed_events.append(err_evt)
            if fmt == "text":
                print(f"[WATCH] ERROR | {path.name} | {exc}")
    if fmt == "json" and changed_events:
        print(
            json.dumps(
                {
                    "watched_root": str(watch_root),
                    "policy_profile": policy.name,
                    "scanned_count": len(changed_events),
                    "failures": failures,
                    "events": changed_events,
                },
                indent=2,
            )
        )
    return changed_events, failures


def _cmd_watch(args: argparse.Namespace) -> int:
    policy = _resolve_policy(args)
    ignore_non_kinematic = bool(getattr(args, "ignore_non_kinematic", False))
    seen: dict[Path, tuple[int, int]] = {}
    events, failures = _scan_watch_once(
        args.directory, policy, seen, args.format, allow_non_kinematic_topics=ignore_non_kinematic
    )
    if args.once:
        if args.format == "json" and not events:
            print(
                json.dumps(
                    {
                        "watched_root": str(args.directory),
                        "policy_profile": policy.name,
                        "scanned_count": 0,
                        "failures": 0,
                        "events": [],
                    },
                    indent=2,
                )
            )
        if args.fail_on == "any-failure" and failures > 0:
            return 2
        return 0

    try:
        while True:
            time.sleep(max(0.2, float(args.interval)))
            _scan_watch_once(
                args.directory, policy, seen, args.format, allow_non_kinematic_topics=ignore_non_kinematic
            )
    except KeyboardInterrupt:
        return 0


def _parse_custom_policy_payload(raw_custom: Any, policy_name_raw: Any) -> SafetyPolicy | None:
    if not isinstance(raw_custom, dict):
        return None
    base = POLICY_PROFILES["iso15066"]

    def _finite(key: str, default_val: float, hi: float) -> float:
        raw_v = raw_custom.get(key)
        if raw_v is None:
            return default_val
        if isinstance(raw_v, bool):
            raise ValueError(f"Invalid customPolicy.{key}: boolean is not allowed")
        try:
            v = float(raw_v)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid customPolicy.{key}: expected finite number") from exc
        if not math.isfinite(v) or v <= 0.0 or v > hi:
            raise ValueError(f"Invalid customPolicy.{key}: out of valid range (0, {hi}]")
        return v

    name = str(policy_name_raw or raw_custom.get("name") or "Custom Policy").strip() or "Custom Policy"
    return SafetyPolicy(
        name=name,
        min_clearance_m=_finite("minClearanceM", base.min_clearance_m, 100.0),
        blind_corner_clearance_m=_finite("blindCornerClearanceM", base.blind_corner_clearance_m, 100.0),
        blind_corner_speed_mps=_finite("blindCornerSpeedMps", base.blind_corner_speed_mps, 50.0),
        corridor_speed_mps=_finite("corridorSpeedMps", base.corridor_speed_mps, 50.0),
        glare_speed_mps=_finite("glareSpeedMps", base.glare_speed_mps, 50.0),
        max_jerk_mps3=_finite("maxJerkMps3", base.max_jerk_mps3, 500.0),
    )


def _extract_receipt_info(receipt_ref: str) -> tuple[str, list[str], bool, SafetyPolicy | None]:
    raw = receipt_ref.strip()
    if raw.startswith("#"):
        raw = raw[1:]
    if raw.startswith("receipt="):
        raw = raw[len("receipt="):]
    if raw.startswith("wf1."):
        body = raw[4:]
        padded = body + "=" * ((4 - len(body) % 4) % 4)
        try:
            decoded = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
        except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("Invalid receipt token: malformed wf1 payload") from exc
        if not isinstance(decoded, dict):
            raise ValueError("Invalid receipt token: expected JSON object payload")
        sha = str(decoded.get("reportSha256") or decoded.get("report_sha256") or "").strip().lower()
        if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
            raise ValueError("Invalid receipt token: missing 64-hex reportSha256")
        raw_perturbs = decoded.get("perturbations", [])
        perturbs = [str(p) for p in raw_perturbs if isinstance(p, str)] if isinstance(raw_perturbs, list) else []
        ignore_nk = bool(
            decoded.get("ignoreNonKinematic")
            or decoded.get("ignore_non_kinematic")
            or int(decoded.get("skippedNonKinematicCount") or 0) > 0
        )
        custom_policy = _parse_custom_policy_payload(
            decoded.get("customPolicy") or decoded.get("custom_policy"),
            decoded.get("policyName") or decoded.get("policy_name"),
        )
        return sha, perturbs, ignore_nk, custom_policy
    candidate_path = Path(raw)
    try:
        is_file = candidate_path.is_file()
    except OSError:
        is_file = False
    if is_file:
        try:
            data = json.loads(candidate_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Malformed JSON in receipt file: {candidate_path}") from exc
        if not isinstance(data, dict):
            raise ValueError(f"Expected JSON object in receipt file: {candidate_path}")
        sha = str(data.get("report_sha256") or data.get("reportSha256") or "").strip().lower()
        if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
            raise ValueError(f"Receipt file missing 64-hex report_sha256: {candidate_path}")
        raw_p = data.get("perturbations_applied") or data.get("perturbations") or []
        perturbs = [str(p) for p in raw_p if isinstance(p, str)] if isinstance(raw_p, list) else []
        ignore_nk = bool(
            data.get("ignore_non_kinematic")
            or data.get("ignoreNonKinematic")
            or int(data.get("skipped_non_kinematic_count") or data.get("skippedNonKinematicCount") or 0) > 0
        )
        return sha, perturbs, ignore_nk, None
    sha = raw.lower()
    if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
        raise ValueError(f"Unsupported receipt reference (expected 64-hex SHA-256, wf1. token, or JSON path): {receipt_ref}")
    return sha, [], False, None


def _extract_expected_sha256(receipt_ref: str) -> str:
    return _extract_receipt_info(receipt_ref)[0]


def _cmd_badge(args: argparse.Namespace) -> int:
    _guard_report_destinations(args)
    policy = _resolve_policy(args)
    ignore_non_kinematic = bool(getattr(args, "ignore_non_kinematic", False))
    rep = audit_file(args.input, policy=policy, allow_non_kinematic_topics=ignore_non_kinematic)
    svg = render_safety_badge_svg(rep, label=args.label)
    out_path: Path = args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(svg, encoding="utf-8")
    payload = {
        "file": str(args.input),
        "badge_path": str(out_path),
        "policy": policy.name,
        "passed": rep.passed,
        "score": f"{rep.passed_count}/{rep.evaluated_count}",
        "min_clearance_m": None if "P01" in rep.not_evaluated_axioms else round(rep.min_clearance_m, 3),
        "report_sha256": rep.report_sha256,
    }
    if args.format == "text":
        print(f"Wrote {out_path} ({payload['score']}, SHA-256 {rep.report_sha256[:16]})")
    else:
        print(json.dumps(payload, indent=2))
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    expected_sha, receipt_perturbs, receipt_ignore_nk, receipt_custom_policy = _extract_receipt_info(args.receipt)
    if getattr(args, "policy", None) is None and getattr(args, "profile", None) is None and receipt_custom_policy is not None:
        policy = receipt_custom_policy
    else:
        policy = _resolve_policy(args)
    cli_perturbs: list[str] = list(getattr(args, "perturb", None) or [])
    effective_perturbs = cli_perturbs or receipt_perturbs
    effective_ignore_nk = bool(getattr(args, "ignore_non_kinematic", False)) or receipt_ignore_nk
    if effective_perturbs:
        cf = audit_with_counterfactuals(
            args.input.name,
            read_bounded_input_bytes(args.input),
            effective_perturbs,
            policy=policy,
            allow_non_kinematic_topics=effective_ignore_nk,
        )
        rep = cf.perturbed
    else:
        rep = audit_file(args.input, policy=policy, allow_non_kinematic_topics=effective_ignore_nk)
    matched = rep.report_sha256 == expected_sha
    payload = {
        "file": str(args.input),
        "policy": policy.name,
        "perturbations": effective_perturbs,
        "ignore_non_kinematic": effective_ignore_nk,
        "matched": matched,
        "passed": rep.passed,
        "score": f"{rep.passed_count}/{rep.evaluated_count}",
        "computed_sha256": rep.report_sha256,
        "expected_sha256": expected_sha,
    }
    if args.format == "text":
        verdict = "VERIFIED" if matched else "MISMATCH"
        print(f"WorldFlux Receipt {verdict} | {payload['score']} | computed={rep.report_sha256[:16]} | expected={expected_sha[:16]}")
    else:
        print(json.dumps(payload, indent=2))
    return 0 if matched else 2


def _cmd_explain(args: argparse.Namespace) -> int:
    code_raw = getattr(args, "code", None)
    if code_raw:
        code = str(code_raw).strip().upper()
        matches = [item for item in P01_P12_CATALOG if item["code"] == code]
        if not matches:
            print(json.dumps({"error": f"Unknown safety gate code: {code}", "valid_codes": [c["code"] for c in P01_P12_CATALOG]}, indent=2))
            return 2
        items = matches
    else:
        items = list(P01_P12_CATALOG)

    if args.format == "text":
        for item in items:
            print(f"[{item['code']}] {item['name']} ({item['group']})")
            print(f"  Threshold  : {item['threshold']}")
            print(f"  Standards  : {item['standards']}")
            print(f"  Remediation: {item['remediation']}")
    else:
        print(json.dumps({"gates": items, "count": len(items)}, indent=2))
    return 0


def _cmd_export_csv(args: argparse.Namespace) -> int:
    policy = _resolve_policy(args)
    ignore_non_kinematic = bool(getattr(args, "ignore_non_kinematic", False))
    batch = audit_batch_files(args.inputs, policy=policy, allow_non_kinematic_topics=ignore_non_kinematic)
    csv_text = render_batch_csv(batch)
    out_path: Path = args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(csv_text, encoding="utf-8")
    meta = {
        "out": str(out_path),
        "policy": policy.name,
        "file_count": batch.file_count,
        "passed_files": batch.passed_files,
        "failed_files": batch.failed_files,
        "fleet_pass_rate_pct": batch.fleet_pass_rate_pct,
    }
    if args.format == "text":
        print(f"WorldFlux CSV Export | {out_path} | {batch.file_count} shifts | {batch.fleet_pass_rate_pct}% fleet pass")
    else:
        print(json.dumps(meta, indent=2))
    return 0


def _cmd_compliance_pack(args: argparse.Namespace) -> int:
    policy = _resolve_policy(args)
    ignore_non_kinematic = bool(getattr(args, "ignore_non_kinematic", False))
    batch = audit_batch_files(args.inputs, policy=policy, allow_non_kinematic_topics=ignore_non_kinematic)
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    worst_rep = min(batch.reports, key=lambda r: (r.passed_count, r.min_clearance_m))
    artifact_contents: dict[str, str] = {
        "fleet_heatmap.html": render_batch_html_report(batch),
        "worldflux.sarif": json.dumps(render_sarif_report(batch.reports), indent=2) + "\n",
        "worldflux-junit.xml": render_junit_xml(batch.reports),
        "worldflux.toml": _render_policy_toml(policy),
        "safety_badge.svg": render_safety_badge_svg(worst_rep, label=f"WorldFlux {policy.name}"),
        "hard_negatives.jsonl": batch.hard_negatives_jsonl,
        "fleet_summary.csv": render_batch_csv(batch),
    }
    artifacts_meta: dict[str, dict[str, object]] = {}
    for fname, content in sorted(artifact_contents.items()):
        dest = out_dir / fname
        raw_bytes = content.encode("utf-8")
        dest.write_bytes(raw_bytes)
        artifacts_meta[fname] = {
            "bytes": len(raw_bytes),
            "sha256": hashlib.sha256(raw_bytes).hexdigest(),
        }

    manifest = {
        "package": "worldflux-cli",
        "package_version": __version__,
        "policy_name": policy.name,
        "file_count": batch.file_count,
        "passed_files": batch.passed_files,
        "failed_files": batch.failed_files,
        "fleet_pass_rate_pct": batch.fleet_pass_rate_pct,
        "worst_clearance_m": round(batch.worst_clearance_m, 4),
        "total_collisions": batch.total_collisions,
        "standards_mapped": [
            "ISO/TS 15066",
            "ANSI/A3 R15.06-2025",
            "ANSI/A3 R15.08",
            "EU AI Act Annex III",
            "EU Machinery Regulation 2023/1230",
            "UL 4600",
        ],
        "artifacts": artifacts_meta,
    }
    bundle_sha256 = _compute_manifest_bundle_sha256(manifest)
    manifest["bundle_sha256"] = bundle_sha256
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    if args.format == "text":
        print(
            f"WorldFlux Compliance Pack | {out_dir} | {batch.passed_files}/{batch.file_count} PASS | "
            f"Bundle SHA-256: {bundle_sha256[:16]}"
        )
    else:
        print(json.dumps(manifest, indent=2))
    if args.fail_on == "any-failure" and batch.failed_files > 0:
        return 2
    return 0


def _module_available(mod: str) -> bool:
    import importlib.util

    try:
        return importlib.util.find_spec(mod) is not None
    except (ModuleNotFoundError, ValueError):
        return False


def _cmd_doctor(_args: argparse.Namespace) -> int:
    _, hardened_text = PRESETS["hardened-vla"]
    rep = audit_bytes("doctor_smoke.jsonl", hardened_text.encode("utf-8"))
    has_zstd = sys.version_info >= (3, 14) or _module_available("zstandard")
    has_lz4 = _module_available("lz4.frame")
    has_pyarrow = _module_available("pyarrow.parquet")
    info = {
        "package": "worldflux-cli",
        "version": __version__,
        "cli_aliases": ["wflux", "worldflux", "worldflux-cli"],
        "python": sys.version.split()[0],
        "runtime_ready": rep.passed and rep.passed_count == 12,
        "supported_formats": [
            "mcap-v0",
            "ros2-db3",
            "ros1-bag",
            "lerobot-parquet",
            "lerobot-jsonl",
            "json-episode",
            "csv-telemetry",
            "onnx-modelproto",
        ],
        "optional_codecs": {"zstd": has_zstd, "lz4": has_lz4, "parquet_pyarrow": has_pyarrow},
        "counterfactual_perturbations": list(PERTURBATIONS),
        "policy_profiles": list(POLICY_PROFILES.keys()),
        "capabilities": {
            "pure_stdlib_mcap_reader": True,
            "pure_stdlib_onnx_inspector": True,
            "counterfactual_perturbation_forking": True,
            "zlib_chunk_decompression": True,
            "biometric_pii_stripping": True,
            "p01_p12_evaluator": True,
            "pr_regression_diff": True,
            "batch_fleet_audit": True,
            "sarif_2_1_0": True,
            "junit_xml": True,
            "pii_sanitizer_cli": True,
            "directory_watch_mode": True,
            "svg_safety_badge": True,
            "cryptographic_receipt_verify": True,
            "compliance_pack_exporter": True,
            "compliance_pack_verifier": True,
            "gitlab_ci_scaffold": True,
            "axiom_explain_cli": True,
            "fleet_csv_export": True,
            "pr_comment_markdown": True,
            "policy_diff_guard": True,
            "hard_negative_harden_plan": True,
            "sarif_summary_gate": True,
            "cyclonedx_sbom": True,
            "unified_audit_gate": True,
            "fleet_summary_markdown": True,
            "onnx_edge_budget_gate": True,
            "mcp_stdio_server": True,
            "in_toto_slsa_attestation": True,
            "onnx_ab_benchmark_compare": True,
            "in_toto_attest_verifier": True,
            "precommit_hook_scaffold": True,
            "hf_model_cert_card": True,
            "buildkite_ci_scaffold": True,
            "actuarial_risk_score": True,
            "jenkins_ci_scaffold": True,
            "eu_ai_act_annex_iv_pack": True,
            "circleci_ci_scaffold": True,
            "ul4600_safety_case": True,
            "azure_pipelines_scaffold": True,
            "iso10218_checklist": True,
            "airgapped_docker_scaffold": True,
            "nist_ai_rmf_profile": True,
            "k8s_batch_job_scaffold": True,
            "soc2_trust_evidence": True,
            "helm_chart_scaffold": True,
            "iso27001_annex_a_map": True,
            "terraform_hcl_scaffold": True,
            "fda_pccp_medical_dossier": True,
            "argocd_gitops_scaffold": True,
            "sotif_iso21448_pack": True,
            "fluxcd_gitops_scaffold": True,
            "iec61508_sil_dossier": True,
            "dagger_pipeline_scaffold": True,
            "fedramp_oscal_evidence": True,
            "nix_flake_scaffold": True,
            "do178c_aviation_pack": True,
            "bazel_monorepo_scaffold": True,
            "iso26262_asil_pack": True,
            "bitbucket_ci_scaffold": True,
            "iso3691_13482_pack": True,
            "aws_codebuild_scaffold": True,
            "eu_machinery_2023_1230_pack": True,
            "gcp_cloudbuild_scaffold": True,
            "iec62443_ot_security_pack": True,
            "tekton_pipeline_scaffold": True,
            "eu_cra_2024_2847_pack": True,
            "drone_ci_scaffold": True,
            "cmmc_level2_dib_pack": True,
            "teamcity_kotlin_scaffold": True,
            "iso42001_aims_pack": True,
            "semaphore_ci_scaffold": True,
            "ansi_r1508_amr_pack": True,
            "concourse_ci_scaffold": True,
            "iso21434_csms_pack": True,
            "earthly_ci_scaffold": True,
            "un_r157_alks_pack": True,
            "woodpecker_ci_scaffold": True,
            "iec62304_med_pack": True,
            "gitea_actions_scaffold": True,
            "iso13849_ple_pack": True,
            "harness_ci_scaffold": True,
            "eu_nis2_art21_pack": True,
            "codefresh_ci_scaffold": True,
            "iec62061_sil3_pack": True,
            "travis_ci_scaffold": True,
            "ieee7001_transparency_pack": True,
            "spinnaker_cd_scaffold": True,
            "iso13485_qms_pack": True,
            "hashicorp_nomad_scaffold": True,
            "stanag4586_uxv_pack": True,
            "pulumi_iac_scaffold": True,
            "iso22163_rail_pack": True,
            "openshift_pipeline_scaffold": True,
            "semi_e187_fab_pack": True,
            "ansible_playbook_scaffold": True,
            "imo_mass_maritime_pack": True,
            "chef_inspec_scaffold": True,
            "iec61850_grid_pack": True,
            "puppet_bolt_scaffold": True,
            "iso17757_mining_pack": True,
            "saltstack_sls_scaffold": True,
            "iso18497_agri_pack": True,
            "crossplane_xr_scaffold": True,
            "iso12100_risk_pack": True,
            "opentofu_hcl_scaffold": True,
            "iso39001_yard_pack": True,
            "hashicorp_packer_scaffold": True,
            "atex_iecex_ex_pack": True,
            "hashicorp_vagrant_scaffold": True,
            "iec61511_sis_pack": True,
            "cuelang_policy_scaffold": True,
            "iso13855_reach_pack": True,
            "opa_rego_scaffold": True,
            "fda_21cfr11_gamp5_pack": True,
            "kyverno_admission_scaffold": True,
            "iec61496_espe_pack": True,
            "buck2_build_scaffold": True,
            "iec62046_presence_pack": True,
            "justfile_runner_scaffold": True,
            "iso10218_2_cell_pack": True,
            "google_skaffold_scaffold": True,
            "ul3100_amr_pack": True,
            "tilt_k8s_scaffold": True,
            "iso22737_lsad_pack": True,
            "taskfile_runner_scaffold": True,
            "en_iso_13850_estop_pack": True,
            "makefile_runner_scaffold": True,
            "iec60204_electrical_pack": True,
            "cmake_ctest_scaffold": True,
            "iso13857_guards_pack": True,
            "meson_ninja_scaffold": True,
            "iso14119_interlocks_pack": True,
            "scons_build_scaffold": True,
            "iso13851_twohand_pack": True,
            "conan_cpp_scaffold": True,
            "iec61800_5_2_sto_pack": True,
            "vcpkg_cpp_scaffold": True,
            "iso11161_ims_pack": True,
            "rust_cargo_scaffold": True,
            "iso13854_crush_pack": True,
            "ros2_colcon_scaffold": True,
            "iso13856_pspd_pack": True,
            "pixi_robostack_scaffold": True,
            "iso14118_startup_pack": True,
            "uv_workspace_scaffold": True,
            "iso13849_2_validation_pack": True,
            "poetry_robotics_scaffold": True,
            "iec61508_2_hw_pack": True,
            "hatch_robotics_scaffold": True,
            "iec61000_emc_pack": True,
            "pdm_robotics_scaffold": True,
            "iec62619_bms_pack": True,
            "conda_mamba_scaffold": True,
            "iso22166_modular_service_pack": True,
            "spack_hpc_scaffold": True,
            "iso18646_perf_bench_pack": True,
            "easybuild_hpc_scaffold": True,
            "iso23482_1_test_pack": True,
            "guix_reproducible_scaffold": True,
            "iec60601_med_me_pack": True,
            "flatpak_sandbox_scaffold": True,
            "iso15066_biomech_pack": True,
            "apptainer_singularity_scaffold": True,
            "ansi_b56_5_agv_pack": True,
            "podman_rootless_scaffold": True,
            "iso13849_cat4_diag_pack": True,
            "lima_vm_scaffold": True,
            "iso10218_2_2025_integrator_pack": True,
            "firecracker_microvm_scaffold": True,
            "iso22737_lsad_fleet_pack": True,
            "gvisor_runsc_scaffold": True,
            "iec62443_3_3_sr_pack": True,
            "kata_containers_scaffold": True,
            "iso25119_agpl_pack": True,
            "colima_sandbox_scaffold": True,
            "nist_ai_600_1_genai_pack": True,
            "orbstack_vm_scaffold": True,
            "ieee7009_failsafe_pack": True,
            "rancher_desktop_scaffold": True,
            "iso23894_ai_risk_pack": True,
            "multipass_vm_scaffold": True,
            "sae_j3018_ads_test_pack": True,
            "aws_finch_scaffold": True,
            "iec62998_1_sensor_pack": True,
            "linux_incus_scaffold": True,
            "ul1998_sw_safety_pack": True,
            "distrobox_rootless_scaffold": True,
            "ansi_ria_r15_06_pack": True,
            "devcontainer_vs_code_scaffold": True,
            "csa_z434_robot_pack": True,
            "jetify_devbox_scaffold": True,
            "jis_b_8445_robot_pack": True,
            "flox_nix_env_scaffold": True,
            "en1175_industrial_truck_pack": True,
            "mise_en_place_scaffold": True,
            "gb_11291_2_robot_pack": True,
            "direnv_shell_scaffold": True,
            "ks_b_7305_robot_pack": True,
            "asdf_polyglot_scaffold": True,
            "as_nzs_4024_3301_robot_pack": True,
            "vfox_polyglot_scaffold": True,
            "bs_8611_2023_robot_ethics_pack": True,
            "moonrepo_proto_scaffold": True,
            "din_en_iso_10218_1_dach_pack": True,
            "cashapp_hermit_scaffold": True,
            "nf_en_iso_10218_2_france_pack": True,
            "pkgx_zero_egress_scaffold": True,
            "uni_en_iso_13482_italy_pack": True,
            "aquaproj_aqua_scaffold": True,
            "abnt_nbr_iso_10218_latam_pack": True,
            "cachix_devenv_scaffold": True,
            "nom_004_stps_2020_mexico_pack": True,
            "homebrew_brewfile_scaffold": True,
            "bis_is_16818_india_pack": True,
            "windows_winget_dsc_scaffold": True,
            "gso_iso_10218_gcc_pack": True,
            "windows_scoop_manifest_scaffold": True,
            "ss_624_singapore_pack": True,
            "ss_tr_130_singapore_pack": True,
            "lerobot_basics_audit": True,
            "runtime_silent_failure_audit": True,
            "windows_chocolatey_nuspec_scaffold": True,
            "standalone_html_report": True,
        },
        "online_tools": {
            "browser_auditor": "https://worldflux.ai/audit",
            "causal_world_bench": "https://worldflux.ai/benchmark",
        },
    }
    print(json.dumps(info, indent=2))
    return 0


_MAX_DIR_FRAMES = 250_000
_MAX_DIR_BYTES = 256 * 1024 * 1024
_MAX_CONFIG_BYTES = 16 * 1024 * 1024
_EP_FILE_RE = re.compile(r"(?:episode|file)[_-]?(\d+)", re.IGNORECASE)


def _load_frames_and_meta_from_path(
    input_path: Path,
    *,
    allow_non_kinematic: bool = False,
    follow_symlinks: bool = False,
    use_runtime_frames: bool = False,
    prefer_action_frames: bool = False,
    capture_coverage: bool = False,
) -> tuple[list[dict[str, Any]], str, str, dict[str, Any]]:
    """Load clean or runtime frames plus container integrity counts with strict LeRobot v2/v3 layout handling."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input path not found: {input_path}")

    all_frames: list[dict[str, Any]] = []
    hasher = hashlib.sha256()
    integrity: dict[str, Any] = {
        "undecoded_message_count": 0,
        "unhandled_message_count": 0,
        "corrupt_line_count": 0,
        "non_finite_value_count": 0,
        "channel_clock_regression_count": 0,
    }
    coverage_files: list[dict[str, Any]] = []

    def record_coverage(name: str, raw: bytes, parsed: Any, source_count: int, accepted: int, limited: bool) -> None:
        if not capture_coverage:
            return
        parquet_rows = parquet_total_rows(raw) if raw[:4] == b"PAR1" else None
        reasons = []
        if limited:
            reasons.append("directory_row_limit")
        if parsed is None:
            total = parquet_rows
        else:
            truncated = any("truncat" in warning.lower() for warning in parsed.warnings)
            if truncated or (parquet_rows is not None and parquet_rows > source_count):
                reasons.append("container_row_limit")
            if parsed.undecoded_message_count:
                reasons.append("undecoded_messages")
            if getattr(parsed, "unhandled_message_count", 0):
                reasons.append("unhandled_messages")
            if parsed.corrupt_line_count:
                reasons.append("corrupt_records")
            if parsed.non_finite_value_count:
                reasons.append("non_finite_values")
            total = parquet_rows if parquet_rows is not None else (
                source_count
                if not truncated
                and not parsed.undecoded_message_count
                and not getattr(parsed, "unhandled_message_count", 0)
                and not parsed.corrupt_line_count
                else None
            )
        row_limited = any("row_limit" in reason for reason in reasons)
        boundary = (parquet_cut_splits_episode(raw, accepted)
                    if row_limited and accepted and parquet_rows is not None and parquet_rows > accepted
                    else None)
        coverage_files.append({"file": name, "total_rows": total, "loaded_rows": accepted,
                               "rows_without_episode_index": sum(
                                   "episode_index" not in row for row in parsed.clean_frames[:accepted]
                               ) if parsed and parquet_rows is not None else 0,
                               "total_basis": "parquet_metadata" if parquet_rows is not None else ("decoded_frames" if total is not None else "unknown"),
                               "limit_rows": _MAX_DIR_FRAMES,
                               "container_limit_rows": _container_parser.MAX_PARQUET_ROWS if parquet_rows is not None else _container_parser.MAX_FRAMES,
                               "reasons": reasons,
                               "boundary_splits_episode": boundary,
                               "last_episode_may_be_partial": bool(
                                   row_limited and boundary is not False and
                                   (accepted > 0 or parquet_rows is None or parquet_rows > 0)),
                               "excluded_non_kinematic_messages": parsed.skipped_non_kinematic_count if parsed else 0})
        if use_runtime_frames and parsed is not None:
            if parsed.non_finite_value_count:
                reasons.append("non_finite_values")
            coverage_files[-1]["corrupt_lines"] = [
                int(match[1]) for warning in parsed.warnings
                if (match := re.search(r"\bline (\d+)", warning))
            ][:5]
            coverage_files[-1]["corrupt_frames"] = [
                int(match[1]) for warning in parsed.warnings
                if (match := re.search(r"JSON Episode frame (\d+)", warning))
            ][:5]

    def finish_coverage() -> None:
        if not capture_coverage:
            return
        totals = [row["total_rows"] for row in coverage_files]
        reasons = sorted({reason for row in coverage_files for reason in row["reasons"]})
        integrity["coverage"] = {"status": "partial" if reasons else "complete",
                                 "total_rows": sum(totals) if all(v is not None for v in totals) else None,
                                 "loaded_rows": len(all_frames), "limit_rows": _MAX_DIR_FRAMES,
                                 "reasons": reasons, "files": coverage_files,
                                 "last_episode_may_be_partial": any(row["last_episode_may_be_partial"] for row in coverage_files),
                                 "scope": "decoded telemetry; explicitly ignored non-kinematic topics are excluded"}

    if input_path.is_dir():
        root = input_path.resolve()
        exts = {".parquet", ".jsonl", ".json", ".csv", ".mcap", ".db3", ".bag"}
        scan_root = (input_path / "data") if (input_path / "data").is_dir() else input_path
        meta_dir = (input_path / "meta").resolve() if (input_path / "meta").is_dir() else None
        candidates: list[Path] = []
        for cand in sorted(scan_root.rglob("*")):
            if cand.suffix.lower() not in exts:
                continue
            try:
                if not cand.is_file():
                    continue
                resolved = cand.resolve()
                if not follow_symlinks and not resolved.is_relative_to(root):
                    continue
                if meta_dir is not None and resolved.is_relative_to(meta_dir):
                    continue
            except (OSError, ValueError):
                continue
            low_name = cand.name.lower()
            if low_name in {
                "info.json",
                "stats.json",
                "episodes_stats.jsonl",
                "episodes_stats.json",
                "tasks.jsonl",
                "tasks.parquet",
                "episodes.jsonl",
                "episodes.parquet",
                "modality.json",
            }:
                continue
            if any(part.startswith(".") for part in cand.relative_to(input_path).parts):
                continue
            candidates.append(cand)
        if not candidates:
            raise ValueError(f"No rollout or episode dataset files found under directory: {input_path}")
        total_bytes = 0
        for idx, cand in enumerate(candidates):
            fsize = cand.stat().st_size
            total_bytes += fsize
            if total_bytes > _MAX_DIR_BYTES:
                raise ValueError("Directory total telemetry volume exceeds 256 MiB safety limit.")
            raw = read_bounded_input_bytes(cand, max_bytes=_MAX_DIR_BYTES)
            rel_label = cand.relative_to(input_path).as_posix().encode("utf-8", errors="replace")
            hasher.update(len(rel_label).to_bytes(4, "big") + rel_label + len(raw).to_bytes(8, "big") + raw)
            if capture_coverage and len(all_frames) >= _MAX_DIR_FRAMES:
                record_coverage(cand.relative_to(input_path).as_posix(), raw, None, 0, 0, True)
                continue
            parsed = parse_container_bytes(raw, allow_non_kinematic_topics=allow_non_kinematic,
                                           capture_mcap_timing=use_runtime_frames)
            integrity["undecoded_message_count"] += parsed.undecoded_message_count
            integrity["unhandled_message_count"] += int(getattr(parsed, "unhandled_message_count", 0))
            integrity["corrupt_line_count"] += parsed.corrupt_line_count
            integrity["non_finite_value_count"] += parsed.non_finite_value_count
            integrity["channel_clock_regression_count"] += getattr(parsed, "channel_clock_regression_count", 0)
            src_frames = (
                parsed.runtime_frames
                if (use_runtime_frames and parsed.runtime_frames)
                else (
                    parsed.action_frames
                    if (prefer_action_frames and parsed.action_frames is not None)
                    else parsed.clean_frames
                )
            )
            ep_match = _EP_FILE_RE.search(cand.stem)
            fallback_ep = int(ep_match.group(1)) if ep_match else idx
            frame_start = len(all_frames)
            remaining = _MAX_DIR_FRAMES - frame_start
            limited = len(src_frames) > remaining
            if limited and not capture_coverage:
                raise ValueError(f"Directory total frame count exceeds {_MAX_DIR_FRAMES} safety limit.")
            for fr in src_frames[:remaining]:
                if "episode_index" not in fr:
                    fr = dict(fr)
                    fr["episode_index"] = fallback_ep
                all_frames.append(fr)
            if use_runtime_frames and parsed.mcap_channels is not None:
                integrity.setdefault("mcap_sources", {})[idx] = parsed.mcap_channels
                integrity.setdefault("mcap_frame_ranges", []).append((frame_start, len(all_frames)))
            record_coverage(cand.relative_to(input_path).as_posix(), raw, parsed, len(src_frames),
                            len(all_frames)-frame_start, limited)
        finish_coverage()
        return all_frames, input_path.name, hasher.hexdigest(), integrity

    raw = read_bounded_input_bytes(input_path)
    hasher.update(raw)
    parsed = parse_container_bytes(raw, allow_non_kinematic_topics=allow_non_kinematic,
                                   capture_mcap_timing=use_runtime_frames)
    integrity["undecoded_message_count"] = parsed.undecoded_message_count
    integrity["unhandled_message_count"] = int(getattr(parsed, "unhandled_message_count", 0))
    integrity["corrupt_line_count"] = parsed.corrupt_line_count
    integrity["non_finite_value_count"] = parsed.non_finite_value_count
    integrity["channel_clock_regression_count"] = getattr(parsed, "channel_clock_regression_count", 0)
    src_frames = (
        parsed.runtime_frames
        if (use_runtime_frames and parsed.runtime_frames)
        else (
            parsed.action_frames
            if (prefer_action_frames and parsed.action_frames is not None)
            else parsed.clean_frames
        )
    )
    if use_runtime_frames and parsed.mcap_channels is not None:
        integrity["mcap_sources"] = {0: parsed.mcap_channels}
        integrity["mcap_frame_ranges"] = [(0, len(src_frames))]
    all_frames = src_frames
    record_coverage(input_path.name, raw, parsed, len(src_frames), len(src_frames), False)
    finish_coverage()
    return src_frames, input_path.name, hasher.hexdigest(), integrity


def _load_frames_from_path(
    input_path: Path, *, allow_non_kinematic: bool = False
) -> tuple[list[dict[str, Any]], str, str]:
    """Load clean frames from a single rollout file or dataset directory (supports .bag/.db3/.mcap/.parquet/.jsonl/.csv)."""
    frames, label, sha, _ = _load_frames_and_meta_from_path(input_path, allow_non_kinematic=allow_non_kinematic)
    return frames, label, sha


def _read_bounded_config(path: Path, label: str, *, include_digest: bool = False) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"{label} not found: {path}")
    if path.stat().st_size > _MAX_CONFIG_BYTES:
        raise ValueError(f"{label} exceeds 16 MiB safety limit: {path}")
    raw = read_bounded_input_bytes(path, max_bytes=_MAX_CONFIG_BYTES)
    artifact = parse_sim_artifact(file_name=path.name, raw_bytes=raw)
    if include_digest:
        artifact["input_raw_sha256"] = hashlib.sha256(raw).hexdigest()
    return artifact


def _mark_action_coverage(coverage: dict[str, Any], frames: list[dict[str, Any]]) -> None:
    """Record rows which cannot participate in action-based checks."""
    actions = sum(1 for frame in frames if isinstance(frame.get("action"), list) and frame["action"])
    coverage["action_rows"] = actions
    coverage["rows_without_action"] = len(frames) - actions
    if actions != len(frames):
        coverage["status"] = "partial"
        coverage["reasons"] = sorted(set(coverage["reasons"]) | {"rows_without_action"})


def _action_digest_scope(coverage: dict[str, Any]) -> str:
    """Distinguish incomplete input from actionless rows within decoded frames."""
    prefix = any(reason != "rows_without_action" for reason in coverage["reasons"])
    scope = "loaded_prefix" if prefix else "complete_input"
    return scope + "_action_subset" if coverage["rows_without_action"] else scope


def _check_dataset_outputs(source: Path, coverage: dict[str, Any], *outputs: Path | None) -> None:
    """Do not replace a source shard, metadata file, or a second output through an alias."""
    destinations = [p for p in outputs if p is not None]
    if not destinations:
        return
    targets = set()
    for path in destinations:
        if path.resolve() in targets:
            raise ValueError("Report and clean-export destinations must be different.")
        targets.add(path.resolve())
        if not path.exists():
            continue
        if source.is_file():
            conflict = path.samefile(source)
            if not conflict and source.suffix.lower() == ".parquet":
                # Protect sibling/parent LeRobot meta/info.json even when --control-hz is explicit (R3-NEW-5).
                meta_cands = [source.parent / "meta" / "info.json"]
                if source.parent.name.startswith("chunk-") and source.parent.parent.name == "data":
                    meta_cands.append(source.parent.parent.parent / "meta" / "info.json")
                resolved_dest = path.resolve()
                conflict = any(
                    cand.exists() and (resolved_dest == cand.resolve() or path.samefile(cand))
                    for cand in meta_cands
                )
        else:
            conflict = path.resolve().is_relative_to((source / "meta").resolve()) or any(
                path.samefile(source / item["file"]) for item in coverage["files"]
            )
        if conflict:
            raise ValueError("Dataset output would replace an input file. Choose another path.")
    if len(destinations) == 2 and all(p.exists() for p in destinations):
        if destinations[0].samefile(destinations[1]):
            raise ValueError("Report and clean-export destinations refer to the same file.")


def _resolve_json_output(args: argparse.Namespace) -> bool:
    fmt = getattr(args, "format", None)
    flag_json = bool(getattr(args, "json", False))
    if flag_json and fmt == "text":
        raise ValueError("--json and --format text cannot be combined.")
    return flag_json or fmt == "json"


def _cmd_curate(args: argparse.Namespace) -> int:
    use_json = _resolve_json_output(args)
    allow_nk = bool(getattr(args, "ignore_non_kinematic", False))
    follow_sym = bool(getattr(args, "follow_symlinks", False))
    all_frames, file_label, raw_sha, integrity = _load_frames_and_meta_from_path(
        args.input, allow_non_kinematic=allow_nk, follow_symlinks=follow_sym, capture_coverage=True
    )
    _check_dataset_outputs(args.input, integrity["coverage"], args.out, args.export_clean)
    eval_eps = parse_episode_spec(getattr(args, "eval_episodes", None)) if getattr(args, "eval_episodes", None) else None
    urdf_artifact: dict[str, Any] | None = None
    urdf_path = getattr(args, "urdf", None)
    if urdf_path is not None:
        urdf_artifact = _read_bounded_config(urdf_path, "URDF/MJCF model")
    g_dims_raw = getattr(args, "gripper_dims", None)
    g_dims: list[int] | None = None
    if isinstance(g_dims_raw, str) and g_dims_raw.strip():
        g_dims = [int(tok.strip()) for tok in g_dims_raw.split(",") if tok.strip()]

    res = curate_frames(
        all_frames,
        file_name=file_label,
        input_raw_sha256=raw_sha,
        k_iqr=float(args.k_iqr),
        vel_threshold=float(args.vel_threshold),
        chunk_size=int(args.chunk_size),
        arm_length_cm=args.arm_length_cm,
        repo_id=str(args.repo_id),
        dataset_dir=args.input if args.input.is_dir() else None,
        source_coverage=integrity["coverage"],
        eval_episodes=eval_eps,
        urdf_artifact=urdf_artifact,
        check_video=not bool(getattr(args, "no_video", False)),
        fps_tolerance_pct=float(getattr(args, "fps_tolerance_pct", 10.0)),
        max_gripper_chatter_ratio=float(getattr(args, "max_gripper_chatter_ratio", 0.08)),
        gripper_dims=g_dims,
        action_space=str(getattr(args, "action_space", "auto")),
        follow_symlinks=follow_sym,
    )

    coverage = integrity["coverage"]
    _mark_action_coverage(coverage, all_frames)
    if integrity.get("unhandled_message_count", 0):
        coverage["status"] = "partial"
        coverage["reasons"] = sorted(set(coverage.get("reasons", ())) | {"unhandled_messages"})
    if integrity.get("non_finite_value_count", 0):
        res["dropped_non_finite_value_count"] = int(integrity["non_finite_value_count"])
        res["nan_inf_count"] = int(res.get("nan_inf_count", 0)) + int(integrity["non_finite_value_count"])
        coverage["status"] = "partial"
        coverage["reasons"] = sorted(set(coverage.get("reasons", ())) | {"non_finite_values"})
    checks = res["dataset_checks"]
    if checks.get("incomplete"):
        coverage["status"] = "partial"
        coverage["reasons"] = sorted(set(coverage["reasons"]) | {"dataset_checks_incomplete"})
    res["coverage"] = coverage
    res["curation_sha256_scope"] = _action_digest_scope(coverage)
    incomplete = coverage["status"] != "complete"
    res["overall_status"] = "INCOMPLETE" if incomplete else "EVALUATED"
    inconsistent = checks.get("episode_layout", {}).get("status") == "FAIL" or any(
        f["metrics"].get("subtype") in {"shape_mismatch", "invalid_declared_shape"}
        for f in checks.get("findings", ())
    )
    export_blocked = bool(
        args.export_clean is not None
        and (
            incomplete
            or inconsistent
            or int(integrity.get("unhandled_message_count", 0)) > 0
            or int(integrity.get("non_finite_value_count", 0)) > 0
        )
    )
    if incomplete or inconsistent:
        res["lerobot_delete_command"] = ""
    res["clean_export_blocked"] = export_blocked
    matched = set(res.get("matched_constant_dims", []))
    has_issues = bool(
        res["quarantine_episode_indices"]
        or set(res["zero_variance_action_dims"]) - matched
        or set(res["zero_variance_state_dims"]) - matched
        or res["nan_inf_count"] > 0
        or res["calibration_drift"]["verdict"] == "significant_offset"
        or checks["error_count"] > 0
    )
    res["verdict"] = "INCOMPLETE" if incomplete else "FAIL" if has_issues else (
        "REVIEW" if checks.get("warn_count") or res.get("review_episode_indices")
        or res.get("saturated_action_dims") else "PASS"
    )
    top_findings: list[dict[str, str]] = []
    verdict_reasons: list[str] = []
    if incomplete:
        r_txt = ", ".join(str(r) for r in coverage.get("reasons", ())) or "partial_coverage"
        verdict_reasons.append(f"incomplete_coverage:{r_txt}")
        top_findings.append({
            "code": "CU00",
            "severity": "ERROR",
            "title": "Incomplete Dataset Coverage",
            "detail": f"Dataset audit covered {coverage.get('loaded_rows')}/{coverage.get('total_rows', 'unknown')} rows ({r_txt}).",
        })
    if res["quarantine_episode_indices"]:
        q_cnt = len(res["quarantine_episode_indices"])
        verdict_reasons.append(f"quarantined_episodes:{q_cnt}")
        top_findings.append({
            "code": "CU01",
            "severity": "ERROR",
            "title": "Quarantined Episodes",
            "detail": f"{q_cnt} episode(s) flagged for quarantine: {res['quarantine_episode_indices'][:10]}.",
        })
    unmatched_zv_act = sorted(set(res["zero_variance_action_dims"]) - matched)
    if unmatched_zv_act:
        verdict_reasons.append(f"zero_variance_action_dims:{unmatched_zv_act}")
        top_findings.append({
            "code": "CU02",
            "severity": "ERROR",
            "title": "Zero-Variance Action Dimensions",
            "detail": f"Unmatched constant action dimension(s): {unmatched_zv_act}.",
        })
    unmatched_zv_st = sorted(set(res["zero_variance_state_dims"]) - matched)
    if unmatched_zv_st:
        verdict_reasons.append(f"zero_variance_state_dims:{unmatched_zv_st}")
        top_findings.append({
            "code": "CU03",
            "severity": "ERROR",
            "title": "Zero-Variance State Dimensions",
            "detail": f"Unmatched constant state dimension(s): {unmatched_zv_st}.",
        })
    if res["nan_inf_count"] > 0:
        verdict_reasons.append(f"nan_inf_count:{res['nan_inf_count']}")
        top_findings.append({
            "code": "CU04",
            "severity": "ERROR",
            "title": "Non-Finite Action/State Values",
            "detail": f"Detected {res['nan_inf_count']} NaN/Inf value(s).",
        })
    if res["calibration_drift"]["verdict"] == "significant_offset":
        verdict_reasons.append("calibration_drift:significant_offset")
        top_findings.append({
            "code": "CU05",
            "severity": "ERROR",
            "title": "Significant Calibration Drift",
            "detail": f"Worst joint={res['calibration_drift'].get('worst_joint')}, max_abs_offset={res['calibration_drift'].get('max_abs_offset')}.",
        })
    for ds_f in checks.get("findings", ()):
        if isinstance(ds_f, dict):
            sev = str(ds_f.get("severity", "WARN")).upper()
            code_s = str(ds_f.get("code", "CU06"))
            top_findings.append({
                "code": code_s,
                "severity": sev,
                "title": str(ds_f.get("title", "Dataset Check Finding")),
                "detail": str(ds_f.get("detail", "")),
            })
            if sev in ("ERROR", "WARN", "WARNING"):
                verdict_reasons.append(f"dataset_check:{sev}:{code_s}")
    if res.get("review_episode_indices"):
        rc_cnt = len(res["review_episode_indices"])
        verdict_reasons.append(f"review_episodes:{rc_cnt}")
        top_findings.append({
            "code": "CU07",
            "severity": "WARN",
            "title": "Episodes Requiring Review",
            "detail": f"{rc_cnt} retained episode(s) flagged for review.",
        })
    if res.get("saturated_action_dims"):
        verdict_reasons.append(f"saturated_action_dims:{res['saturated_action_dims']}")
        top_findings.append({
            "code": "CU08",
            "severity": "WARN",
            "title": "Saturated Action Dimensions",
            "detail": f"Possible clipping on action dimension(s): {res['saturated_action_dims']}.",
        })
    if res["verdict"] != "PASS" and not verdict_reasons:
        verdict_reasons.append(f"verdict:{res['verdict'].lower()}")
        top_findings.append({
            "code": "CU99",
            "severity": "WARN" if res["verdict"] == "REVIEW" else "ERROR",
            "title": f"Curation {res['verdict']}",
            "detail": "Inspect nested dataset_checks and episodes for detailed diagnostics.",
        })
    res["verdict_reasons"] = verdict_reasons
    res["findings"] = top_findings
    res["warnings"] = [f for f in top_findings if f["severity"] == "WARN"]

    if args.out is not None:
        _atomic_write_text(args.out, json.dumps(res, indent=2) + "\n", newline="\n")

    if args.export_clean is not None and not export_blocked:
        clean_jsonl = export_clean_curated_jsonl(all_frames, res["quarantine_episode_indices"])
        _atomic_write_text(args.export_clean, clean_jsonl, newline="\n")

    if use_json:
        print(json.dumps(res, indent=2))
    else:
        cal = res["calibration_drift"]
        ds_chk = res["dataset_checks"]
        print(f"WorldFlux Dataset Curation & Calibration Audit · {file_label} [{res['verdict']}]")
        total = coverage["total_rows"] if coverage["total_rows"] is not None else "unknown"
        print(f"Coverage: {coverage['status']} | loaded {coverage['loaded_rows']} / {total} rows | "
              f"limit {coverage['limit_rows']} | reasons: {', '.join(coverage['reasons']) or 'none'}")
        if coverage['last_episode_may_be_partial']:
            print("The final loaded episode may be incomplete; inspect the source boundary.")
        print(
            f"Episodes: {res['episode_count']} | Frames: {res['total_frames']} | "
            f"Quarantined: {len(res['quarantine_episode_indices'])} {res['quarantine_episode_indices']}"
        )
        print(
            f"Zero-variance action dims: {res['zero_variance_action_dims']} | "
            f"state dims: {res['zero_variance_state_dims']} | "
            f"Saturated dims: {res['saturated_action_dims']} | NaN/Inf: {res['nan_inf_count']}"
        )
        ee_note = f" (~{cal['estimated_ee_error_cm']} cm Cartesian EE drift)" if cal.get("estimated_ee_error_cm") else ""
        print(
            f"Calibration drift: {cal['verdict']} (stable_frames={cal['stable_frames']}, "
            f"worst_joint={cal['worst_joint']}, max_offset={cal['max_abs_offset']}{ee_note})"
        )
        print(
            f"Dataset checks: {ds_chk['verdict']} ({ds_chk['error_count']} error(s), "
            f"{ds_chk['warn_count']} warn(s), video={ds_chk['video_check_status']})"
        )
        for f in ds_chk["findings"]:
            print(f"  - [{f['severity']}] {f['code']}: {f['title']} — {f['detail']}")
            for example in f["examples"][:2]:
                print("    " + json.dumps(example, ensure_ascii=True, sort_keys=True))
        flagged = [ep for ep in res["episodes"] if ep["quarantined"]]
        if flagged:
            print("Worst episodes (top 10):")
            for ep in flagged[:10]:
                hold = ep["command_holds"]
                span = f"{hold['held_s']:.3f}/{hold['observed_s']:.3f}s" if hold["complete"] else "incomplete"
                print(
                    f"  - ep {ep['episode_index']}: frames={ep['frame_count']}, "
                    f"p95_jerk={ep['p95_jerk']}, small_steps={ep['motionless_frac']:.1%}, "
                    f"held_time={span}, "
                    f"reasons={','.join(ep['reasons'])}"
                )
        if res["lerobot_delete_command"]:
            print(f"LeRobot delete cmd: {res['lerobot_delete_command']}")
        if res.get("review_episode_indices"):
            print(f"Review only (kept): {res['review_episode_indices'][:20]}")
        if matched:
            print(f"Matched constant command and state dimensions (kept): {sorted(matched)}")
        if res["curation_sha256"]:
            print(f"Curation SHA-256: {res['curation_sha256']}")

    if export_blocked:
        print("Clean export refused. Inspect the coverage and episode metadata findings.", file=sys.stderr)
    if export_blocked or (args.fail_on_issues and (has_issues or incomplete)):
        return 1
    if args.fail_on_review and res["verdict"] != "PASS":
        return 1
    return 0


def _cmd_runtime_audit(args: argparse.Namespace) -> int:
    use_json = _resolve_json_output(args)
    allow_nk = bool(getattr(args, "ignore_non_kinematic", False))
    all_frames, file_label, raw_sha, integrity = _load_frames_and_meta_from_path(
        args.input, allow_non_kinematic=allow_nk, use_runtime_frames=True, capture_coverage=True
    )
    _check_dataset_outputs(args.input, integrity["coverage"], args.out)
    urdf_artifact: dict[str, Any] | None = None
    if args.urdf is not None:
        urdf_artifact = _read_bounded_config(args.urdf, "URDF/MJCF model", include_digest=True)
        _check_dataset_outputs(args.urdf, {}, args.out)

    sub_frames: list[dict[str, Any]] | None = None
    sub_name = ""
    sub_sha = ""
    sub_integrity = None
    if args.subsystem is not None:
        sub_frames, sub_name, sub_sha, sub_integrity = _load_frames_and_meta_from_path(
            args.subsystem, allow_non_kinematic=allow_nk, use_runtime_frames=True, capture_coverage=True
        )
        _check_dataset_outputs(args.subsystem, sub_integrity["coverage"], args.out)

    res = audit_runtime_telemetry(
        all_frames,
        file_name=file_label,
        input_raw_sha256=raw_sha,
        urdf_artifact=urdf_artifact,
        subsystem_frames=sub_frames,
        subsystem_name=sub_name,
        subsystem_raw_sha256=sub_sha,
        subsystem_integrity=sub_integrity,
        input_coverage=integrity["coverage"],
        undecoded_message_count=integrity["undecoded_message_count"],
        corrupt_line_count=integrity["corrupt_line_count"],
        non_finite_value_count=integrity["non_finite_value_count"],
        mcap_sources=integrity.get("mcap_sources"),
        mcap_frame_ranges=integrity.get("mcap_frame_ranges"),
    )
    if args.out is not None:
        _atomic_write_text(args.out, json.dumps(res, indent=2) + "\n", newline="\n")
    if use_json:
        print(json.dumps(res, indent=2))
    else:
        s = res["summary"]
        print(
            f"WorldFlux Runtime Silent-Failure Audit · {file_label} [{res['verdict']}] "
            f"({res['error_count']} error(s), {res['warn_count']} warn(s))"
        )
        if "mcap_timing" in res:
            timing_label = (
                f"MCAP record-time gaps: {s['mcap_record_gap_intervals']} | "
                f"Corroborated intervals: {s['mcap_corroborated_gap_intervals']} | "
                f"Estimated missing sequence values: {s['mcap_estimated_missing_sequence_values']}"
            )
            if s["dds_drop_count"]:
                timing_label += f" | Legacy transport alerts: {s['dds_drop_count']}"
        else:
            timing_label = f"Corroborated timing and counter gaps: {s['dds_drop_count']}"
        print(
            f"Clamps: {s['clamp_window_count']} window(s) | Stalls: {s['driver_stall_count']} | "
            f"{timing_label} | Phys anomalies: {s['physical_anomaly_count']} | "
            f"Alerts: {s['confirmed_faults']}/{s['total_alerts']} confirmed"
        )
        print(f"Runtime coverage: {res['coverage_status']} | {res['frame_count']} whole-system tick(s)")
        if "subsystem" in res:
            sub = res["subsystem"]
            print(
                f"Subsystem: {sub['aligned_ticks']} comparable pair(s) from {sub['whole_ticks']} whole-system "
                f"and {sub['subsystem_ticks']} subsystem ticks | Peak L2: "
                f"{sub['max_delta'] if sub['max_delta'] is not None else 'not measured'}"
            )
        for f in res["findings"]:
            print(f"  - [{f['severity']}] {f['code']}: {f['title']} — {f['detail']}")
        print(f"Runtime Audit SHA-256: {res['runtime_audit_sha256']}")
    if args.fail_on_issues and not res["passed"]:
        return 1
    return 0


def _cmd_lineage(args: argparse.Namespace) -> int:
    from .lineage import guard_paths, verify_lineage
    from .lineage_report import lineage_html, lineage_summary, lineage_text

    _guard_report_destinations(args)
    outputs = [args.json, args.report]
    publish = not args.record and _github_output_requested(args)
    if publish:
        outputs.append(os.environ.get("GITHUB_OUTPUT"))
        if args.github_summary:
            outputs.append(os.environ.get("GITHUB_STEP_SUMMARY"))
    result = verify_lineage(args.target, args.evidence, source=args.source, expect=args.expect, record=args.record)
    if any(outputs):
        guard_paths(args.target, args.evidence, args.source, outputs)
    receipt = json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if args.json or args.report:
        # Prepare both before replacing either. Each replacement is atomic on its filesystem.
        from contextlib import ExitStack

        with ExitStack() as staging:
            ready = []
            for dest in (args.report, args.json):
                if dest:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    directory = staging.enter_context(tempfile.TemporaryDirectory(dir=dest.parent))
                    stage = Path(directory) / "artifact"
                    _atomic_write_text(stage, receipt if dest == args.json else lineage_html(result), newline="\n")
                    ready.append((stage, dest))
            for stage, dest in ready:
                os.replace(stage, dest)
    headline = f"WorldFlux lineage · {result['verdict']}"
    lines = lineage_summary(result)
    if args.format == "json":
        print(receipt, end="")
    elif args.format == "summary":
        print("\n".join([headline, *lines]))
    else:
        print(lineage_text(result))
    if publish:
        _write_github_env(
            "## " + headline + "\n\n" + "\n".join("- " + x for x in lines),
            {"lineage_sha256": result["lineage_sha256"] or "",
             "passed": "true" if result["verdict"] == "VERIFIED" else "false",
             "failure_count": str(int(result["finding"] is not None)), "verdict": result["verdict"],
             "report_sha256": result["report_sha256"], "report_path": str(args.report or ""),
             "json_path": str(args.json or "")},
            write_summary=args.github_summary,
        )
    return result["exit_code"]


def _cmd_verify_conversion(args: argparse.Namespace) -> int:
    from .conversion import verify_conversion
    from .conversion_report import conversion_html, conversion_summary, conversion_text
    from .delivery import MAX_DOCUMENT

    _guard_report_destinations(args)
    source, target = args.source.resolve(), args.target.resolve()
    for path in (args.contract, args.acceptance, args.json, args.report):
        if path is not None and (
            path.is_symlink() or any(path.resolve().is_relative_to(root) or
                                     path.parent.resolve().is_relative_to(root)
                                     for root in (source, target))
        ):
            raise ValueError("Keep contract, acceptance and reports outside both inputs without file symlinks.")
    result = verify_conversion(args.source, args.target, args.contract, args.acceptance)
    receipt = json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if len(receipt.encode("utf-8")) > MAX_DOCUMENT:
        raise ValueError("Conversion receipt exceeds document byte limit.")
    if args.report:
        _atomic_write_text(args.report, conversion_html(result), newline="\n")
    if args.json:
        _atomic_write_text(args.json, receipt, newline="\n")
    headline = f"WorldFlux conversion · {result['verdict']}"
    if args.format == "json":
        print(receipt, end="")
    elif args.format == "summary":
        print("\n".join([headline,*conversion_summary(result)]))
    else:
        print(conversion_text(result))
    if _github_output_requested(args):
        _write_github_env(
            "## " + headline + "\n\n" + "\n".join("- " + x for x in conversion_summary(result)),
            {"passed": "true" if result["verdict"] == "MATCH" else "false",
             "failure_count": str(result["finding_count"]), "verdict": result["verdict"],
             "report_sha256": result["report_sha256"], "report_path": str(args.report or ""),
             "json_path": str(args.json or "")},
            write_summary=args.github_summary,
        )
    return result["exit_code"]


def _cmd_delivery(args: argparse.Namespace) -> int:
    from .delivery import MAX_DOCUMENT, inspect_delivery, make_manifest
    from .delivery_report import delivery_html, delivery_summary, delivery_text

    root = args.input
    if not root.is_dir() or root.is_symlink():
        raise ValueError("Expected a local delivery directory.")
    _guard_report_destinations(args)
    for key in ("manifest", "requirements", "previous", "out", "json", "report"):
        path = getattr(args, key, None)
        if path is not None and (
            path.is_symlink() or path.resolve().is_relative_to(root.resolve())
            or path.parent.resolve().is_relative_to(root.resolve())
        ):
            raise ValueError(f"Keep {key} outside the delivery directory, without file symlinks.")

    def serialize(document: dict[str, Any]) -> str:
        text = json.dumps(document, sort_keys=True, indent=2, allow_nan=False) + "\n"
        if len(text.encode("utf-8")) > MAX_DOCUMENT:
            raise ValueError("Delivery document exceeds the byte limit. Split the lot.")
        return text

    if getattr(args, "delivery_id", None) is not None:
        doc = make_manifest(root, args.delivery_id)
        _atomic_write_text(args.out, serialize(doc), newline="\n")
        print(f"Manifest written: {len(doc['files'])} files.")
        return 0

    result = inspect_delivery(root, args.manifest, args.requirements, args.previous)
    receipt = serialize(result)
    if args.report:
        _atomic_write_text(args.report, delivery_html(result), newline="\n")
    if args.json:
        _atomic_write_text(args.json, receipt, newline="\n")
    headline = f"WorldFlux delivery · {result['verdict']}"
    if args.format == "json":
        print(receipt, end="")
    elif args.format == "summary":
        print("\n".join([headline, *delivery_summary(result)]))
    else:
        print(delivery_text(result))
    if _github_output_requested(args):
        _write_github_env(
            "## " + headline + "\n\n" + "\n".join("- " + line for line in delivery_summary(result)),
            {
                "verdict": result["verdict"],
                "passed": "true" if result["verdict"] == "ACCEPT" else "false",
                "failure_count": str(len(result["findings"])),
                "report_sha256": result["report_sha256"],
                "json_path": str(args.json or ""),
                "report_path": str(args.report or ""),
            },
            write_summary=args.github_summary,
        )
    return result["exit_code"]


def _cmd_check_input(args: argparse.Namespace) -> int:
    from .input_contract import check_mcap_input

    use_json = _resolve_json_output(args)
    report = check_mcap_input(args.input, args.contract)
    if use_json:
        print(json.dumps(report, indent=2))
    else:
        print(f"MCAP input readiness · {report['input_name']} [{report['status']}]")
        for line in recording_check_lines(report):
            print(f"  {line}")
        print(f"  Undeclared channels: {len(report['undeclared'])}")
    return report["exit_code"]


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"Duplicate JSON key {key!r} in metadata.")
        out[key] = value
    return out


def _is_within_root(path: Path, root: Path | None) -> bool:
    if root is None:
        return True
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _resolve_chunk_timing(
    target: Path,
    explicit_hz: float | None,
    *,
    allowed_root: Path | None = None,
) -> tuple[float, str, str, Path | None]:
    """Resolve recording Hz from explicit CLI flag, bounded LeRobot meta/info.json fps, or 30 Hz fallback."""
    if explicit_hz is not None:
        return float(explicit_hz), "cli", "", None
    # Only auto-discover meta/info.json for LeRobot .parquet shards or directories containing .parquet (M4).
    if target.is_dir():
        scan_root = (target / "data") if (target / "data").is_dir() else target
        has_parquet = any(p.is_file() and p.suffix.lower() == ".parquet" for p in scan_root.rglob("*.parquet"))
        if not has_parquet:
            return 30.0, "default", "", None
    elif target.suffix.lower() != ".parquet":
        return 30.0, "default", "", None
    # Bound lookup to dataset root or immediate LeRobot data/chunk-XXX/ shard parent (B2).
    candidates: list[Path] = []
    if target.is_dir():
        candidates.append(target / "meta" / "info.json")
    else:
        candidates.append(target.parent / "meta" / "info.json")
        if target.parent.name.startswith("chunk-") and target.parent.parent.name == "data":
            candidates.append(target.parent.parent.parent / "meta" / "info.json")
    for info_path in candidates:
        if not info_path.exists() and not info_path.is_symlink():
            continue
        # Reject symlink escapes (both leaf and parent directories) outside allowed_root (B2).
        if not _is_within_root(info_path, allowed_root):
            continue
        raw, resolved_info = _container_parser.read_bounded_file_nofollow(
            info_path.parent,
            info_path.name,
            max_bytes=2 * 1024 * 1024,
            allowed_root=allowed_root,
        )
        try:
            meta = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_json_object)
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            raise ValueError(f"Invalid JSON in LeRobot metadata {info_path.name}: {exc}") from exc
        if not isinstance(meta, dict):
            raise ValueError(f"Invalid LeRobot metadata root in {info_path.name}: expected JSON object.")
        if "fps" in meta:
            fps = meta["fps"]
            if isinstance(fps, bool) or not isinstance(fps, (int, float)):
                raise ValueError(f"Invalid LeRobot fps value in {info_path.name}: {fps!r}")
            try:
                fps_f = float(fps)
            except OverflowError as exc:
                raise ValueError(f"Invalid LeRobot fps overflow in {info_path.name}") from exc
            if not math.isfinite(fps_f) or fps_f <= 0:
                raise ValueError(f"Invalid LeRobot fps value in {info_path.name}: {fps!r}")
            return fps_f, "lerobot_meta_fps", hashlib.sha256(raw).hexdigest(), resolved_info
        # Preserve discovered metadata path even when fps is absent so --out cannot overwrite it (M5).
        return 30.0, "default", "", resolved_info
    return 30.0, "default", "", None


def _cmd_chunk_audit(args: argparse.Namespace) -> int:
    use_json = _resolve_json_output(args)
    allow_nk = bool(getattr(args, "ignore_non_kinematic", False))
    allowed_root = getattr(args, "_allowed_root", None)
    all_frames, file_label, raw_sha, integrity = _load_frames_and_meta_from_path(
        args.input, allow_non_kinematic=allow_nk, prefer_action_frames=True, capture_coverage=True
    )
    _check_dataset_outputs(args.input, integrity["coverage"], args.out)
    resolved_hz, hz_source, meta_sha, meta_path = _resolve_chunk_timing(
        args.input, args.control_hz, allowed_root=allowed_root
    )
    # Protect discovered metadata file from being overwritten by --out (M5).
    if args.out is not None and meta_path is not None and args.out.resolve() == meta_path:
        raise ValueError(f"Refusing to overwrite input metadata file: {meta_path}")
    res = audit_action_chunks(
        all_frames,
        file_name=file_label,
        input_raw_sha256=raw_sha,
        chunk_size=int(args.chunk_size),
        control_hz=resolved_hz,
        control_hz_source=hz_source,
        metadata_sha256=meta_sha,
        container_clock_regressions=int(integrity.get("channel_clock_regression_count", 0)),
        max_inference_ms=args.max_inference_ms,
        max_gap_ms=args.max_gap_ms,
        boundary_spike_ratio=float(args.boundary_spike_ratio),
        max_stale_repeat=int(args.max_stale_repeat),
    )
    res["coverage"] = integrity["coverage"]
    _mark_action_coverage(res["coverage"], all_frames)
    # A dataset can contain repeated per-episode frame indices in several shards.
    # Report decoded coordinates, which remain meaningful for non-text inputs too.
    from bisect import bisect_right
    from itertools import accumulate
    sources = res["coverage"]["files"]
    ends = list(accumulate(source["loaded_rows"] for source in sources))
    for group in ("integrity_issues", "timing_overruns", "boundary_spikes", "stale_repeat_windows"):
        for event in res[group]:
            row = event["frame_index_in_audit"]
            source = bisect_right(ends, row)
            event["source_file"] = sources[source]["file"]
            event["decoded_row_in_file"] = row - (ends[source - 1] if source else 0)
    incomplete = res["coverage"]["status"] != "complete"
    res["chunk_audit_sha256_scope"] = _action_digest_scope(res["coverage"])
    if incomplete:
        res["prefix_passed"] = res["passed"]
        res["passed"] = False
        res["severity"] = "NOT_EVALUATED"
    elif res["severity"] == "NOT_EVALUATED":
        incomplete = True
        res["coverage"]["status"] = "partial"
        if not res["total_transitions"]:
            res["coverage"]["reasons"].append("no_comparable_transitions")
        if not res["boundary_count"]:
            res["coverage"]["reasons"].append("no_chunk_boundary")
        if res["timing_status"] in ("NOT_EVALUATED", "PARTIAL"):
            res["coverage"]["reasons"].append("incomplete_timing")
    if args.out is not None:
        _atomic_write_text(args.out, json.dumps(res, indent=2) + "\n", newline="\n")
    if use_json:
        print(json.dumps(res, indent=2))
    else:
        print(f"WorldFlux Action-Chunk & RTC Latency Audit · {file_label} [{res['severity']}]")
        print(f"Coverage: {res['coverage']['status']} | loaded {res['coverage']['loaded_rows']} / {res['coverage']['total_rows'] if res['coverage']['total_rows'] is not None else 'unknown'} rows | limit {res['coverage']['limit_rows']} | reasons: {', '.join(res['coverage']['reasons']) or 'none'}")
        print(
            f"Chunk size: {res['chunk_size']} @ {res['control_hz']} Hz | Boundary spikes: {res['boundary_spike_count']} "
            f"(jump ratio={res['boundary_jump_ratio']}x) | Stalls: {res['stall_count']} (max dt={res['max_dt_ms']} ms) | "
            f"Escalation: {res['escalation_detected']} | Stale repeats: {res['stale_repeat_runs']}"
        )
        print(
            f"Timing {res['timing_status']} · {res['timing_observation_count']} observed frames | "
            f"{res['inference_overrun_count']} inference overruns (>{res['max_inference_ms']} ms) | "
            f"{res['frame_gap_count']} recording gaps (>{res['max_gap_ms']} ms)"
        )
        for event in res["integrity_issues"][:5]:
            print(f"  Episode {event['episode_index']}, step {event['step']}, input row "
                  f"{event['frame_index_in_audit']} · {event['reason']}")
        for event in res["stale_repeat_windows"][:5]:
            print(f"  Episode {event['episode_index']}, steps {event['step']}–{event['last_step']} · "
                  f"{event['repeat_count']} repeated commands while state changed")
        if res["chunk_audit_sha256"]:
            print(f"Chunk Audit SHA-256: {res['chunk_audit_sha256']}")
    if args.fail_on_issues and (incomplete or not res["passed"]):
        return 1
    return 0


def _cmd_sim_check(args: argparse.Namespace) -> int:
    use_json = _resolve_json_output(args)
    sim_cfg = _read_bounded_config(args.sim_config, "Sim config")
    _check_dataset_outputs(args.sim_config, {}, args.out)
    target_cfg = None
    if args.target is not None:
        target_cfg = _read_bounded_config(args.target, "Target model/config")
        _check_dataset_outputs(args.target, {}, args.out)
    onnx_report = inspect_onnx_file(args.onnx, report_path=args.out) if args.onnx is not None else None
    res = check_sim_to_real_configs(
        sim_cfg, target_cfg=target_cfg, onnx_report=onnx_report, deploy_hz=args.deploy_hz,
    )
    if args.out is not None:
        _atomic_write_text(args.out, json.dumps(res, indent=2) + "\n", newline="\n")
    if use_json:
        print(json.dumps(res, indent=2))
    else:
        print(f"WorldFlux Sim-to-Real Guard · {res['verdict']} ({res['error_count']} error(s), {res['warn_count']} warn(s))")
        print(f"Configuration coverage: {res['coverage_status']}")
        for f in res["findings"]:
            print(f"  - [{f['severity']}] {f['code']}: {f['title']} — {f['detail']}")
        print(f"Sim-Check SHA-256: {res['sim_check_sha256']}")
        print(f"Evidence SHA-256: {res['evidence_sha256']}")
    if args.fail_on_issues and not res["passed"]:
        return 1
    return 0


def _cmd_agent_manifest(args: argparse.Namespace) -> int:
    manifest = {
        "schema": "worldflux-agent-tool-recipe-v1",
        "version": __version__,
        "name": "worldflux-audit",
        "summary": "Local CLI command templates for recordings, LeRobot data, control timing and static model checks. Network scope covers the installed file checks. Review installers, connected clients and exported reports separately. Use MCP tools/list to discover callable tools.",
        "homepage": "https://worldflux.ai",
        "docs_url": "https://worldflux.ai/docs",
        "pypi_url": "https://pypi.org/project/worldflux-cli/",
        "execution": "local_cli",
        "network_egress": "none",
        "requires_secrets": False,
        "compatible_gateways": ["treg.to", "monid.ai", "antigravity-skills", "mcp-2025-06-18"],
        "mcp_server": {
            "stdio": {"command": "wflux", "args": ["mcp"]},
            "stdio_protocol_versions": list(SUPPORTED_PROTOCOL_VERSIONS),
            "uvx_stdio": {"command": "uvx", "args": ["--from", "worldflux-cli", "wflux", "mcp"]},
            "remote_streamable_http": "https://worldflux.ai/mcp",
            "server_card": "https://worldflux.ai/.well-known/mcp/server-card.json",
        },
        "tools": [
            {
                "id": "worldflux.audit",
                "command": "wflux audit {input} --format json",
                "formats": [".mcap", ".db3", ".bag", ".parquet", ".jsonl", ".json", ".csv", ".onnx"],
                "description": "Inspect recording signals and evaluated WF-12 checks. ONNX input gets a static model report. Some compression formats and Parquet require optional dependencies.",
            },
            {
                "id": "worldflux.curate",
                "command": "wflux curate {input} --json --fail-on-issues",
                "description": "Review episode consistency, constant dimensions and possible command-to-state offsets in LeRobot data.",
            },
            {
                "id": "worldflux.chunk_audit",
                "command": "wflux chunk-audit {input} --chunk-size 16 --control-hz 30 --json --fail-on-issues",
                "description": "Inspect action steps, repeated commands and available timing evidence. A recording gap alone cannot identify its cause.",
            },
            {
                "id": "worldflux.sim_check",
                "command": "wflux sim-check {sim_config} --target {target_config} --json --fail-on-issues",
                "description": "Compare supported simulation and deployment settings, joint order and limits. Add --onnx with a model path for static dimension checks.",
            },
            {
                "id": "worldflux.runtime_audit",
                "command": "wflux runtime-audit {input} --json --fail-on-issues",
                "description": "Screen runtime signals for command clipping, stale feedback and timing issues. Supply a subsystem trace for a paired comparison.",
            },
            {
                "id": "worldflux.audit_gate",
                "command": "wflux audit-gate {candidate} --baseline {baseline} --sarif worldflux.sarif",
                "description": "Evaluate release checks and export SARIF. Read the verdict for RELEASE_APPROVED, RELEASE_BLOCKED or INSUFFICIENT_COVERAGE. Execution errors can also exit 2.",
            },
            {
                "id": "worldflux.mod_gate",
                "command": "wflux mod-gate {baseline} {candidate} --mass-kg 85 --format json",
                "description": "Screen engineering changes between recordings using the stated mass assumption. Qualified review is required for any legal determination.",
            },
            {
                "id": "worldflux.inspect_onnx",
                "command": "wflux inspect-onnx {model} --format json",
                "description": "Inspect ONNX graph structure and available tensor data locally. Static estimates do not measure inference latency.",
            },
            {
                "id": "worldflux.sanitize",
                "command": "wflux sanitize {input} --strict-allowlist --out telemetry.jsonl",
                "description": "Export selected numeric telemetry and flags locally. Review times, positions and identifiers before sharing.",
            },
        ],
    }
    text = json.dumps(manifest, indent=2) + "\n"
    if args.out is not None:
        _atomic_write_text(args.out, text, newline="\n")
    print(text, end="")
    return 0


_CORE_VISIBLE_COMMANDS: frozenset[str] = frozenset(
    {
        "quickstart",
        "init",
        "audit",
        "inspect",
        "test",
        "diff",
        "mod-gate",
        "verify-mod-gate",
        "batch",
        "audit-gate",
        "gate",
        "policy-diff",
        "inspect-onnx",
        "check-onnx-budget",
        "benchmark-compare",
        "curate",
        "chunk-audit",
        "sim-check",
        "runtime-audit",
        "mcp",
        "mcp-serve",
        "agent-manifest",
        "sanitize",
        "compliance-pack",
        "client-deliverable",
        "sbom",
        "sign",
        "verify-sig",
        "verify",
        "explain",
        "harden-plan",
        "init-action",
        "init-gitlab",
        "init-policy",
        "sample",
        "doctor",
    }
)



def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for `wflux` / `worldflux` / `worldflux-cli`."""
    from .cli_parser import build_parser_from_cli

    return build_parser_from_cli(sys.modules[__name__])


from .mcap_summary import (  # noqa: E402,F401
    _cmd_summary,
    _python_mcap_summary_file,
    _python_mcap_summary_json,
    _python_mcap_summary_stream,
)
from .cli_errors import (  # noqa: E402,F401
    _argv_wants_json,
    _emit_shielded_error,
    _format_cli_error,
    _resolve_error_exit_code,
    _safe_exc_str,
)

def run_cli(argv: Sequence[str] | None = None) -> int:
    """Invoke CLI with clean user-facing error handling (bypassed when WORLDFLUX_DEBUG=1)."""
    raw_argv = list(argv) if argv is not None else sys.argv[1:]
    # Ultra-fast version short-circuit (skips building the full 70+ subcommand parser tree).
    if raw_argv in (["--version"], ["-V"]):
        print(f"wflux {__version__}")
        raise SystemExit(0)
    if os.environ.get("WORLDFLUX_DEBUG", "").strip() == "1":
        parser = build_parser()
        args = parser.parse_args(raw_argv)
        return int(args.func(args))
    args: argparse.Namespace | None = None
    try:
        parser = build_parser()
        args = parser.parse_args(raw_argv)
        return int(args.func(args))
    except BrokenPipeError:
        try:
            devnull = os.open(os.devnull, os.O_WRONLY)
            os.dup2(devnull, sys.stdout.fileno())
            os.close(devnull)
        except OSError:
            pass
        return 0
    except KeyboardInterrupt:
        print("wflux aborted by user.", file=sys.stderr)
        return 130
    except SystemExit as exc:
        code = exc.code
        if code is None:
            return 0
        return code if isinstance(code, int) else 2
    except Exception as exc:
        return _emit_shielded_error(
            exc,
            argv=raw_argv,
            supports_force=bool(args is not None and hasattr(args, "force")),
        )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning process exit status.

    When invoked as the console script (`argv is None`), runs through `run_cli()` with the
    full zero-crash shield. When called programmatically with an explicit `argv` list,
    preserves direct exception propagation for callers and tests expecting domain exceptions.
    """
    if argv is None:
        return run_cli(sys.argv[1:])
    parser = build_parser()
    args = parser.parse_args(list(argv))
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
