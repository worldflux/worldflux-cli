"""Command-line entrypoint for `worldflux` and `worldflux-cli`."""

from __future__ import annotations

import argparse
import base64
from dataclasses import asdict
import errno
import hashlib
import hmac
import importlib.util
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
from .mcp_server import SUPPORTED_PROTOCOL_VERSIONS, build_mcp_config_snippet, serve_mcp_stdio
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
from .samples import ALL_PRESET_NAMES, PRESETS, build_warehouse_mcap_bytes
from .screening import measurement_coverage, regime_severity
from .compliance_packs import (
    _cmd_abnt_nbr_iso_10218,
    _cmd_ansi_b56_5,
    _cmd_ansi_r1508_pack,
    _cmd_ansi_ria_r15_06,
    _cmd_as_nzs_4024_3301,
    _cmd_atex_iecex_ex,
    _cmd_bis_is_16818,
    _cmd_bs_8611_2023,
    _cmd_cmmc_l2_pack,
    _cmd_csa_z434,
    _cmd_din_en_iso_10218_1,
    _cmd_do178c_dal,
    _cmd_en_1175,
    _cmd_en_iso_13850_estop,
    _cmd_eu_ai_act_pack,
    _cmd_eu_cra_pack,
    _cmd_eu_machinery_pack,
    _cmd_fda_21cfr11_gamp5,
    _cmd_fda_pccp_pack,
    _cmd_fedramp_oscal,
    _cmd_gb_11291_2,
    _cmd_gso_iso_10218,
    _cmd_iec60204_electrical,
    _cmd_iec60601_med,
    _cmd_iec61000_emc,
    _cmd_iec61496_espe,
    _cmd_iec61508_2_hw,
    _cmd_iec61508_sil,
    _cmd_iec61511_sis,
    _cmd_iec61800_5_2_sto,
    _cmd_iec61850_grid,
    _cmd_iec62046_presence,
    _cmd_iec62061_sil,
    _cmd_iec62304_med,
    _cmd_iec62443_3_3,
    _cmd_iec62443_pack,
    _cmd_iec62619_bms,
    _cmd_iec_62998_1,
    _cmd_ieee7001_transp,
    _cmd_ieee_7009,
    _cmd_imo_mass_maritime,
    _cmd_iso10218_2_2025,
    _cmd_iso10218_2_cell,
    _cmd_iso10218_check,
    _cmd_iso11161_ims,
    _cmd_iso12100_risk,
    _cmd_iso13482_pack,
    _cmd_iso13485_qms,
    _cmd_iso13849_2_valid,
    _cmd_iso13849_cat4,
    _cmd_iso13849_pl,
    _cmd_iso13851_twohand,
    _cmd_iso13854_crush,
    _cmd_iso13855_reach,
    _cmd_iso13856_pspd,
    _cmd_iso13857_guards,
    _cmd_iso14118_startup,
    _cmd_iso14119_interlocks,
    _cmd_iso15066_bio,
    _cmd_iso17757_mining,
    _cmd_iso18497_agri,
    _cmd_iso18646_perf,
    _cmd_iso21434_csms,
    _cmd_iso22163_rail,
    _cmd_iso22166_mod,
    _cmd_iso22737_2025,
    _cmd_iso22737_lsad,
    _cmd_iso23482_1_test,
    _cmd_iso25119_agpl,
    _cmd_iso26262_asil,
    _cmd_iso27001_annex_a,
    _cmd_iso39001_yard,
    _cmd_iso42001_aims,
    _cmd_iso_23894,
    _cmd_jis_b_8445,
    _cmd_ks_b_7305,
    _cmd_nf_en_iso_10218_2,
    _cmd_nis2_eu_pack,
    _cmd_nist_ai_600_1,
    _cmd_nist_rmf_map,
    _cmd_nom_004_stps_2020,
    _cmd_sae_j3018,
    _cmd_semi_e187_fab,
    _cmd_soc2_evidence,
    _cmd_sotif_pack,
    _cmd_ss_624,
    _cmd_ss_tr_130,
    _cmd_stanag4586_uxv,
    _cmd_ul3100_amr,
    _cmd_ul4600_case,
    _cmd_ul_1998,
    _cmd_un_r157_alks,
    _cmd_uni_en_iso_13482,
    _resolve_policy,
)
from .scaffolds import (
    _cmd_init_action,
    _cmd_init_ansible,
    _cmd_init_apptainer,
    _cmd_init_aqua,
    _cmd_init_argocd,
    _cmd_init_asdf,
    _cmd_init_azure,
    _cmd_init_bazel,
    _cmd_init_bitbucket,
    _cmd_init_brew,
    _cmd_init_buck2,
    _cmd_init_buildkite,
    _cmd_init_cargo,
    _cmd_init_chef,
    _cmd_init_choco,
    _cmd_init_circleci,
    _cmd_init_cloudbuild,
    _cmd_init_cmake,
    _cmd_init_codebuild,
    _cmd_init_codefresh,
    _cmd_init_colcon,
    _cmd_init_colima,
    _cmd_init_conan,
    _cmd_init_concourse,
    _cmd_init_conda,
    _cmd_init_crossplane,
    _cmd_init_cuelang,
    _cmd_init_dagger,
    _cmd_init_devbox,
    _cmd_init_devcontainer,
    _cmd_init_devenv,
    _cmd_init_direnv,
    _cmd_init_distrobox,
    _cmd_init_docker,
    _cmd_init_drone,
    _cmd_init_earthly,
    _cmd_init_easybuild,
    _cmd_init_finch,
    _cmd_init_firecracker,
    _cmd_init_flatpak,
    _cmd_init_flox,
    _cmd_init_flux,
    _cmd_init_gitea,
    _cmd_init_gitlab,
    _cmd_init_guix,
    _cmd_init_gvisor,
    _cmd_init_harness,
    _cmd_init_hatch,
    _cmd_init_helm,
    _cmd_init_hermit,
    _cmd_init_incus,
    _cmd_init_jenkins,
    _cmd_init_justfile,
    _cmd_init_k8s_job,
    _cmd_init_kata,
    _cmd_init_kyverno,
    _cmd_init_lima,
    _cmd_init_makefile,
    _cmd_init_meson,
    _cmd_init_mise,
    _cmd_init_multipass,
    _cmd_init_nix,
    _cmd_init_nomad,
    _cmd_init_opa,
    _cmd_init_openshift,
    _cmd_init_opentofu,
    _cmd_init_orbstack,
    _cmd_init_packer,
    _cmd_init_pdm,
    _cmd_init_pixi,
    _cmd_init_pkgx,
    _cmd_init_podman,
    _cmd_init_poetry,
    _cmd_init_policy,
    _cmd_init_precommit,
    _cmd_init_proto,
    _cmd_init_pulumi,
    _cmd_init_puppet,
    _cmd_init_rancher,
    _cmd_init_saltstack,
    _cmd_init_scons,
    _cmd_init_scoop,
    _cmd_init_semaphore,
    _cmd_init_skaffold,
    _cmd_init_spack,
    _cmd_init_spinnaker,
    _cmd_init_taskfile,
    _cmd_init_teamcity,
    _cmd_init_tekton,
    _cmd_init_terraform,
    _cmd_init_tilt,
    _cmd_init_travis,
    _cmd_init_uv,
    _cmd_init_vagrant,
    _cmd_init_vcpkg,
    _cmd_init_vfox,
    _cmd_init_winget,
    _cmd_init_woodpecker,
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
                   "baseline_meta", "candidate_meta")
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
    if perturb_raw:
        base_path: Path = args.baseline
        cand_path: Path = args.candidate
        if not base_path.exists():
            raise FileNotFoundError(f"Baseline file not found: {base_path}")
        if not cand_path.exists():
            raise FileNotFoundError(f"Candidate file not found: {cand_path}")
        baseline_rep = apply_sidecar_metadata(
            audit_with_counterfactuals(
                base_path.name,
                read_bounded_input_bytes(base_path),
                perturb_raw,
                policy=policy,
                allow_non_kinematic_topics=ignore_non_kinematic,
            ).perturbed,
            load_sidecar_metadata(base_path, explicit_meta_path=base_meta_path),
        )
        candidate_rep = apply_sidecar_metadata(
            audit_with_counterfactuals(
                cand_path.name,
                read_bounded_input_bytes(cand_path),
                perturb_raw,
                policy=policy,
                allow_non_kinematic_topics=ignore_non_kinematic,
            ).perturbed,
            load_sidecar_metadata(cand_path, explicit_meta_path=cand_meta_path),
        )
    else:
        baseline_rep = audit_file(
            args.baseline,
            policy=policy,
            allow_non_kinematic_topics=ignore_non_kinematic,
            meta_path=base_meta_path,
        )
        candidate_rep = audit_file(
            args.candidate,
            policy=policy,
            allow_non_kinematic_topics=ignore_non_kinematic,
            meta_path=cand_meta_path,
        )
    diff = diff_reports(
        baseline_rep,
        candidate_rep,
        assume_comparable=bool(getattr(args, "assume_comparable", False)),
    )
    payload = diff.to_dict()

    if getattr(args, "sarif", None) is not None:
        _atomic_write_text(args.sarif, json.dumps(render_diff_sarif_report(diff, fail_on=args.fail_on), indent=2) + "\n")
        payload["sarif_path"] = str(args.sarif)

    if getattr(args, "junit", None) is not None:
        _atomic_write_text(args.junit, render_junit_xml([baseline_rep, candidate_rep]))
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
        ci_status = diff.comparability.ci_status if diff.comparability is not None else comp_status
        verdict_txt = (
            "INCONCLUSIVE (INCOMPARABLE)"
            if diff.verdict == "INCOMPARABLE"
            else ("REGRESSION DETECTED" if diff.regression_detected else "CLEAN / IMPROVED")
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
        summary_lines.extend(diff.comparability.remediation)
        if diff.comparability is not None and diff.comparability.missing_or_mismatched:
            summary_lines.append(f"- Missing/Mismatched: `{'; '.join(diff.comparability.missing_or_mismatched)}`")
        if diff.localization is not None:
            summary_lines.append(f"- Fault Window: `{diff.localization.explanation}`")
        diff_md = "\n".join(summary_lines)
        _write_github_env(
            diff_md,
            {
                "passed": "false" if (diff.regression_detected or diff.verdict == "INCOMPARABLE") else "true",
                "verdict": diff.verdict,
                "ci_status": "REGRESSION_DETECTED" if diff.regression_detected else ci_status,
                "comparability_status": comp_status,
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

    if args.fail_on == "regression-or-incomparable":
        if diff.verdict == "INCOMPARABLE":
            return 3
        if diff.regression_detected:
            return 2
    elif args.fail_on == "regression" and diff.regression_detected:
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


def _estimate_onnx_latency(model_path: Path, hardware: str, hz: int) -> dict[str, object]:
    if hz <= 0 or hz.bit_length() > 1023:
        raise ValueError("--hz must be a positive, finite control rate.")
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
    bw_l4_ms = ((weight_bytes + float(act_bytes)) / 120_000_000_000.0) * 1000.0
    launch_l4_ms = 0.20 + effective_nodes * 0.006
    base_l4_ms = max(0.25, max(compute_l4_ms, bw_l4_ms) + launch_l4_ms)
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
    integrity_ok = report.nan_inf_weight_count == 0 and report.numeric_coverage == "COMPLETE"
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
        "estimator_model": "roofline-macs-v2",
        "hardware": hardware,
        "hardware_label": hw_label,
        "control_hz": int(hz),
        "budget_ms": budget_ms,
        "estimated_ms": estimated_ms,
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
        "heuristic_estimate": True,
        "disclaimer": "Static roofline MACs/bandwidth/dtype heuristic — run --measure on target hardware for measured latency.",
        "file_sha256": report.file_sha256,
    }


def _measure_onnx_latency(
    model_path: Path,
    report: object,
    hardware: str,
    hz: int,
    runs: int,
) -> dict[str, object]:
    """Measure live local ONNX Runtime inference latency (p50/p95/mean) with fail-closed integrity checks."""
    import time

    if hz <= 0 or hz.bit_length() > 1023:
        raise ValueError("--hz must be a positive, finite control rate.")
    if runs < 1 or runs > 200:
        raise ValueError("--measure-runs must be between 1 and 200.")

    hw_label, _mult, vram_budget_mb = _EDGE_HARDWARE_MULTIPLIERS[hardware]
    budget_ms = round(1000.0 / float(hz), 3)
    est_bytes = max(report.bytes_processed, getattr(report, "estimated_weights_bytes", report.bytes_processed))
    estimated_vram_mb = round(est_bytes / (1024.0 * 1024.0), 3)
    vram_within_budget = estimated_vram_mb <= vram_budget_mb
    integrity_ok = report.nan_inf_weight_count == 0 and report.numeric_coverage == "COMPLETE"

    if not integrity_ok:
        return {
            "file_name": report.file_name,
            "parameter_count": report.parameter_count,
            "node_count": report.node_count,
            "hardware": hardware,
            "hardware_label": hw_label,
            "control_hz": int(hz),
            "budget_ms": budget_ms,
            "estimated_ms": 0.0,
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
        "tensor(float)": np.float32,
        "tensor(float16)": np.float16,
        "tensor(double)": np.float64,
        "tensor(int64)": np.int64,
        "tensor(int32)": np.int32,
        "tensor(int16)": np.int16,
        "tensor(int8)": np.int8,
        "tensor(uint8)": np.uint8,
        "tensor(bool)": np.bool_,
    }
    session = ort.InferenceSession(str(model_path))
    feed: dict[str, object] = {}
    for inp in session.get_inputs():
        shape = [d if isinstance(d, int) and d > 0 else 1 for d in inp.shape]
        dtype = dtype_map.get(inp.type, np.float32)
        feed[inp.name] = np.zeros(shape, dtype=dtype)
    for _ in range(3):
        session.run(None, feed)
    latencies_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        session.run(None, feed)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    latencies_ms.sort()
    p50_ms = round(latencies_ms[int(0.50 * (len(latencies_ms) - 1))], 3)
    p95_idx = min(len(latencies_ms) - 1, math.ceil(0.95 * len(latencies_ms)) - 1)
    p95_ms = round(latencies_ms[p95_idx], 3)
    mean_ms = round(sum(latencies_ms) / len(latencies_ms), 3)
    utilization_pct = round(p95_ms * (hz / 10.0), 2)
    providers = session.get_providers()
    provider = providers[0] if providers else "unknown"
    within_budget = (p95_ms * hz <= 1000.0) and vram_within_budget and integrity_ok
    return {
        "file_name": report.file_name,
        "parameter_count": report.parameter_count,
        "node_count": report.node_count,
        "hardware": hardware,
        "hardware_label": hw_label,
        "control_hz": int(hz),
        "budget_ms": budget_ms,
        "estimated_ms": p95_ms,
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
    if getattr(args, "json", None):
        _atomic_write_text(args.json, json.dumps(payload, indent=2) + "\n")
        payload["json_path"] = str(args.json)
    if _github_output_requested(args):
        status = "WITHIN BUDGET" if within_budget else "OVER BUDGET"
        budget_md = "\n".join(
            [
                f"## WorldFlux ONNX Edge Latency Budget (`{_md_inline(payload['file_name'])}`)",
                "",
                f"- Verdict: **`{status}`** (`{payload['estimated_ms']:.3f} ms` / `{payload['budget_ms']:.3f} ms` · `{payload['utilization_pct']:.1f}%` on `{args.hardware}` @ `{args.hz} Hz`)",
            ]
        )
        _write_github_env(
            budget_md,
            {
                "passed": "true" if within_budget else "false",
                "verdict": "WITHIN_BUDGET" if within_budget else "OVER_BUDGET",
                "failure_count": "0" if within_budget else "1",
                "report_sha256": str(payload["file_sha256"]),
                "report_path": "",
                "json_path": str(args.json) if getattr(args, "json", None) else "",
                "sarif_path": "",
            },
            write_summary=bool(getattr(args, "github_summary", False)),
        )
    if args.format == "text":
        status = "WITHIN BUDGET" if within_budget else "OVER BUDGET"
        print(
            f"WorldFlux ONNX Budget | {status} | {payload['file_name']} on {args.hardware} @ {args.hz}Hz | "
            f"{payload['estimated_ms']:.3f}ms / {payload['budget_ms']:.3f}ms ({payload['utilization_pct']:.1f}%)"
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
            if parsed.corrupt_line_count:
                reasons.append("corrupt_records")
            total = parquet_rows if parquet_rows is not None else (
                source_count if not truncated and not parsed.undecoded_message_count and not parsed.corrupt_line_count else None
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
    res["coverage"] = coverage
    res["curation_sha256_scope"] = _action_digest_scope(coverage)
    checks = res["dataset_checks"]
    if checks.get("incomplete"):
        coverage["status"] = "partial"
        coverage["reasons"] = sorted(set(coverage["reasons"]) | {"dataset_checks_incomplete"})
    incomplete = coverage["status"] != "complete"
    res["overall_status"] = "INCOMPLETE" if incomplete else "EVALUATED"
    inconsistent = checks.get("episode_layout", {}).get("status") == "FAIL" or any(
        f["metrics"].get("subtype") in {"shape_mismatch", "invalid_declared_shape"}
        for f in checks.get("findings", ())
    )
    export_blocked = bool(args.export_clean is not None and (incomplete or inconsistent))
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


def _cmd_check_input(args: argparse.Namespace) -> int:
    from .input_contract import check_mcap_input

    use_json = _resolve_json_output(args)
    report = check_mcap_input(args.input, args.contract)
    if use_json:
        print(json.dumps(report, indent=2))
    else:
        print(f"MCAP input readiness · {report['input_name']} [{report['status']}]")
        for error in report["errors"]:
            print(f"  {error['code']}  {error['detail']}")
        for role in ("required", "optional"):
            for item in report[role]:
                print(f"  {role} {item['topic']}  {item['status']}")
                for channel in item["channels"]:
                    reasons = ", ".join(issue["code"] for issue in channel["issues"])
                    if reasons:
                        print(f"    channel {channel['channel_id']}: {reasons}")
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
    parser = argparse.ArgumentParser(
        prog="wflux",
        description="Zero-dependency WF-12 (P01-P12) safety auditor for ROS 2 .mcap, LeRobot .parquet/.jsonl, and .onnx checkpoints.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True, metavar="<command>")
    _raw_add_parser = sub.add_parser

    def _scoped_add_parser(name: str, **kwargs: Any) -> argparse.ArgumentParser:
        if name not in _CORE_VISIBLE_COMMANDS:
            kwargs.pop("help", None)
        return _raw_add_parser(name, **kwargs)

    sub.add_parser = _scoped_add_parser  # type: ignore[method-assign]

    for cmd_name, help_text in (
        ("audit", "Inspect a .mcap/.jsonl/.json robot log or .onnx checkpoint locally"),
        ("inspect", "Alias for `audit` to inspect .mcap/.jsonl/.onnx locally"),
        ("test", "Alias for `audit` to gate logs cleanly in CI"),
    ):
        p_audit = sub.add_parser(cmd_name, help=help_text)
        p_audit.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, .json episode, or .onnx model")
        p_audit.add_argument(
            "--perturb",
            action="append",
            default=None,
            help=f"Comma-separated counterfactual hazard(s): {', '.join(PERTURBATIONS)}",
        )
        p_audit.add_argument(
            "--scenarios",
            action="append",
            default=None,
            help="Alias for --perturb",
        )
        p_audit.add_argument(
            "--profile",
            choices=tuple(POLICY_PROFILES.keys()),
            default=None,
            help="Safety threshold preset profile (defaults to ./worldflux.toml if present, else iso15066)",
        )
        p_audit.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
        p_audit.add_argument("--format", choices=("json", "text"), default="json", help="Stdout format (json or text)")
        p_audit.add_argument("--report", type=Path, default=None, help="Write standalone CSP-safe HTML report")
        p_audit.add_argument("--sarif", type=Path, default=None, help="Write SARIF 2.1.0 security scan JSON")
        p_audit.add_argument("--junit", type=Path, default=None, help="Write JUnit XML CI test report")
        p_audit.add_argument("--json", type=Path, default=None, help="Write machine-readable JSON receipt")
        p_audit.add_argument("--export-fixes", type=Path, default=None, help="Export failing boundary ticks to .jsonl")
        p_audit.add_argument(
            "--fail-on",
            choices=("none", "unsafe-collision", "any-failure"),
            default="none",
            help="Exit with code 2 when safety gates fail (default: none)",
        )
        p_audit.add_argument(
            "--ignore-non-kinematic",
            action="store_true",
            help="Explicitly skip non-kinematic auxiliary ROS 2 topics (/tf, /rosout, /clock, /diagnostics, CameraInfo) instead of failing closed.",
        )
        p_audit.add_argument(
            "--github-summary",
            action="store_true",
            help="Append Markdown summary to $GITHUB_STEP_SUMMARY and write $GITHUB_OUTPUT",
        )
        p_audit.set_defaults(func=_cmd_audit)

    p_onnx = sub.add_parser("inspect-onnx", help="Inspect an .onnx checkpoint zero-upload via pure Python protobuf decoder")
    p_onnx.add_argument("input", type=Path, help="Path to .onnx model file")
    p_onnx.add_argument("--format", choices=("json", "text"), default="json", help="Stdout format (json or text)")
    p_onnx.add_argument("--json", type=Path, default=None, help="Optional JSON receipt output path")
    p_onnx.add_argument("--fail-on", choices=("none", "nan-weights", "any-issue"), default="none", help="Exit 2 for nonfinite values or incomplete tensor inspection. any-issue also blocks verified external data.")
    p_onnx.set_defaults(func=_cmd_inspect_onnx)

    p_diff = sub.add_parser("diff", help="Compare Baseline vs Candidate rollouts/MCAPs to catch PR safety regressions")
    p_diff.add_argument("baseline", type=Path, help="Baseline rollout (.mcap/.jsonl/.json)")
    p_diff.add_argument("candidate", type=Path, help="Candidate PR rollout (.mcap/.jsonl/.json)")
    p_diff.add_argument("--perturb", action="append", default=None, help=f"Comma-separated counterfactual hazard(s): {', '.join(PERTURBATIONS)}")
    p_diff.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_diff.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_diff.add_argument("--format", choices=("json", "text"), default="json", help="Stdout format (json or text)")
    p_diff.add_argument("--report", type=Path, default=None, help="Write standalone PR Regression Diff HTML report")
    p_diff.add_argument("--json", type=Path, default=None, help="Write machine-readable diff JSON receipt")
    p_diff.add_argument("--sarif", type=Path, default=None, help="Write SARIF 2.1.0 report")
    p_diff.add_argument("--junit", type=Path, default=None, help="Write JUnit XML report")
    p_diff.add_argument("--export-fixes", type=Path, default=None, help="Export candidate failed frames as JSONL")
    p_diff.add_argument(
        "--export-repro",
        type=Path,
        default=None,
        help="Export a compact reproduction slice with timing, measurements and affected topic names",
    )
    p_diff.add_argument(
        "--fail-on",
        choices=("none", "regression", "regression-or-incomparable"),
        default="none",
        help="Exit 2 on regression, or 3 on INCOMPARABLE with regression-or-incomparable (default: none)",
    )
    p_diff.add_argument(
        "--baseline-meta",
        type=Path,
        default=None,
        help="Optional sidecar JSON metadata for baseline (defaults to <baseline>.meta.json if present)",
    )
    p_diff.add_argument(
        "--candidate-meta",
        type=Path,
        default=None,
        help="Optional sidecar JSON metadata for candidate (defaults to <candidate>.meta.json if present)",
    )
    p_diff.add_argument(
        "--assume-comparable",
        action="store_true",
        help="Explicitly override soft duration/start-offset drift warnings on legacy logs (still refuses disjoint topics/IDs)",
    )
    p_diff.add_argument(
        "--ignore-non-kinematic",
        action="store_true",
        help="Explicitly skip non-kinematic auxiliary ROS 2 topics (/tf, /rosout, /clock, /diagnostics, CameraInfo).",
    )
    p_diff.add_argument(
        "--github-summary",
        action="store_true",
        help="Append PR Diff Markdown summary to $GITHUB_STEP_SUMMARY",
    )
    p_diff.set_defaults(func=_cmd_diff)

    p_batch = sub.add_parser("batch", help="Audit a fleet directory or multiple .mcap/.jsonl files in one sweep")
    p_batch.add_argument("inputs", nargs="+", type=Path, help="Directories or rollout files (.mcap/.jsonl/.json)")
    p_batch.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_batch.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_batch.add_argument("--format", choices=("json", "text"), default="json", help="Stdout format (json or text)")
    p_batch.add_argument("--report", type=Path, default=None, help="Write standalone Fleet Compliance Heatmap HTML")
    p_batch.add_argument("--sarif", type=Path, default=None, help="Write combined SARIF 2.1.0 JSON")
    p_batch.add_argument("--junit", type=Path, default=None, help="Write combined JUnit XML CI test report")
    p_batch.add_argument("--csv", type=Path, default=None, help="Write combined RFC-4180 P01-P12 Fleet CSV")
    p_batch.add_argument("--json", type=Path, default=None, help="Write machine-readable batch JSON receipt")
    p_batch.add_argument("--export-fixes", type=Path, default=None, help="Export combined hard negatives .jsonl")
    p_batch.add_argument("--fail-on", choices=("none", "any-failure"), default="none")
    p_batch.add_argument(
        "--ignore-non-kinematic",
        action="store_true",
        help="Explicitly skip non-kinematic auxiliary ROS 2 topics (/tf, /rosout, /clock, /diagnostics, CameraInfo).",
    )
    p_batch.add_argument(
        "--github-summary",
        action="store_true",
        help="Append Fleet Batch Markdown summary to $GITHUB_STEP_SUMMARY and write $GITHUB_OUTPUT",
    )
    p_batch.set_defaults(func=_cmd_batch)

    p_sample = sub.add_parser("sample", help="Write a calibrated .jsonl or binary .mcap rollout for testing")
    p_sample.add_argument("--preset", choices=ALL_PRESET_NAMES, default="sunset-glare")
    p_sample.add_argument("--out", type=Path, default=None, help="Destination file path")
    p_sample.set_defaults(func=_cmd_sample)

    p_init = sub.add_parser("init-action", help="Create a pull request workflow comparing two recordings")
    p_init.add_argument("--output", type=Path, default=Path(".github/workflows/worldflux-safety.yml"))
    p_init.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_init.add_argument("--baseline", default="rollouts/main_baseline.mcap", help="Recording on the protected base ref")
    p_init.add_argument("--candidate", default="rollouts/pr_candidate.mcap", help="Recording in the PR checkout")
    p_init.add_argument("--fail-on", choices=("none", "regression", "regression-or-incomparable"),
                        default="regression-or-incomparable", help="Use none for advisory findings only")
    p_init.add_argument("--publish-sarif", action="store_true",
                        help="Allow uploading results to GitHub code scanning on same-repository pull requests")
    p_init.add_argument("--force", action="store_true", help="Replace an existing workflow at --output")
    p_init.add_argument("--ignore-non-kinematic", action="store_true", help="Include ignore-non-kinematic: 'true' for ROS 2 auxiliary topics.")
    p_init.set_defaults(func=_cmd_init_action)

    p_gl = sub.add_parser("init-gitlab", help="Create a ready-to-run .gitlab-ci.yml compliance bundle gate")
    p_gl.add_argument("--output", type=Path, default=Path(".gitlab-ci.yml"))
    p_gl.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_gl.add_argument("--ignore-non-kinematic", action="store_true", help="Include --ignore-non-kinematic in the generated compliance-pack command.")
    p_gl.set_defaults(func=_cmd_init_gitlab)

    p_exp = sub.add_parser("explain", help="Inspect P01-P12 safety gate thresholds, regulatory standards, and fixes")
    p_exp.add_argument("code", nargs="?", default=None, help="Optional axiom code (e.g. P01..P12); omit to list all 12")
    p_exp.add_argument("--format", choices=("json", "text"), default="json")
    p_exp.set_defaults(func=_cmd_explain)

    p_csv = sub.add_parser("export-csv", help="Export fleet P01-P12 audit summary matrix to RFC-4180 CSV")
    p_csv.add_argument("inputs", nargs="+", type=Path, help="Directories or rollout files (.mcap/.jsonl/.json)")
    p_csv.add_argument("--out", type=Path, default=Path("worldflux_fleet_summary.csv"), help="Destination CSV path")
    p_csv.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_csv.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_csv.add_argument("--ignore-non-kinematic", action="store_true", help="Explicitly skip non-kinematic auxiliary ROS 2 topics.")
    p_csv.add_argument("--format", choices=("json", "text"), default="json")
    p_csv.set_defaults(func=_cmd_export_csv)

    p_init_pol = sub.add_parser("init-policy", help="Generate a customizable worldflux.toml safety threshold file")
    p_init_pol.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_init_pol.add_argument("--out", type=Path, default=Path("worldflux.toml"))
    p_init_pol.set_defaults(func=_cmd_init_policy)

    p_san = sub.add_parser("sanitize", help="Filter recognized sensitive fields in local .mcap/.jsonl/.json exports")
    p_san.add_argument("input", type=Path, help="Source .mcap, .parquet, .jsonl, or .json log")
    p_san.add_argument("--out", type=Path, required=True, help="Clean sanitized destination path (.mcap/.jsonl/.json)")
    p_san.add_argument("--strict-allowlist", action="store_true",
                       help="Keep only known numeric, boolean and vector telemetry paths, excluding text and receipt paths")
    p_san.add_argument("--ignore-non-kinematic", action="store_true",
                       help="Skip recognized auxiliary non-kinematic ROS topics (e.g., /tf, /rosout, /parameter_events)")
    p_san.add_argument("--format", choices=("json", "text"), default="json")
    p_san.set_defaults(func=_cmd_sanitize)

    p_watch = sub.add_parser("watch", help="Watch a fleet log spool directory for new/updated .mcap/.parquet/.jsonl rollouts")
    p_watch.add_argument("directory", type=Path, help="Fleet log spool directory to monitor")
    p_watch.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_watch.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_watch.add_argument("--interval", type=float, default=2.0, help="Polling interval in seconds (default: 2.0)")
    p_watch.add_argument("--once", action="store_true", help="Run a single non-blocking watch sweep and exit")
    p_watch.add_argument("--format", choices=("json", "text"), default="json")
    p_watch.add_argument("--fail-on", choices=("none", "any-failure"), default="none")
    p_watch.set_defaults(func=_cmd_watch)

    p_badge = sub.add_parser("badge", help="Generate a crisp self-contained P01-P12 SVG safety badge for READMEs and release notes")
    p_badge.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_badge.add_argument("--out", type=Path, default=Path("worldflux-safety.svg"), help="Output SVG path")
    p_badge.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_badge.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_badge.add_argument("--label", type=str, default="WorldFlux P01-P12", help="Left badge label")
    p_badge.add_argument("--ignore-non-kinematic", action="store_true", help="Explicitly skip non-kinematic auxiliary ROS 2 topics.")
    p_badge.add_argument("--format", choices=("json", "text"), default="json")
    p_badge.set_defaults(func=_cmd_badge)

    p_verify = sub.add_parser("verify", help="Verify a robot log against a SHA-256 digest, #receipt=wf1... URL token, or receipt JSON")
    p_verify.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_verify.add_argument("--receipt", type=str, required=True, help="64-hex SHA-256, wf1./#receipt=wf1... permalink, or JSON receipt path")
    p_verify.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_verify.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_verify.add_argument("--perturb", action="append", default=None, help="Replay counterfactual regime(s) when verifying counterfactual receipts")
    p_verify.add_argument(
        "--ignore-non-kinematic",
        action="store_true",
        help="Explicitly skip non-kinematic auxiliary ROS 2 topics when verifying opt-in receipts.",
    )
    p_verify.add_argument("--format", choices=("json", "text"), default="json")
    p_verify.set_defaults(func=_cmd_verify)

    p_pack = sub.add_parser("compliance-pack", help="Export regulator-ready EU AI Act / ISO 15066 / ANSI R15.06 audit bundle")
    p_pack.add_argument("inputs", nargs="+", type=Path, help="Directories or rollout files (.mcap/.jsonl/.json)")
    p_pack.add_argument("--out-dir", type=Path, default=Path("worldflux_compliance_pack"), help="Destination compliance bundle folder")
    p_pack.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_pack.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_pack.add_argument("--format", choices=("json", "text"), default="json")
    p_pack.add_argument("--fail-on", choices=("none", "any-failure"), default="none")
    p_pack.add_argument("--ignore-non-kinematic", action="store_true", help="Explicitly skip non-kinematic auxiliary ROS 2 topics.")
    p_pack.set_defaults(func=_cmd_compliance_pack)

    p_vpack = sub.add_parser("verify-pack", help="Verify every artifact and bundle_sha256 inside a compliance-pack folder")
    p_vpack.add_argument("bundle_dir", type=Path, help="Path to compliance-pack output directory containing manifest.json")
    p_vpack.add_argument("--format", choices=("json", "text"), default="json")
    p_vpack.set_defaults(func=_cmd_verify_pack)

    p_prc = sub.add_parser("pr-comment", help="Render a GitHub/GitLab-ready Markdown safety diff comment for a PR")
    p_prc.add_argument("baseline", type=Path, help="Baseline rollout (.mcap/.jsonl/.json)")
    p_prc.add_argument("candidate", type=Path, help="Candidate PR rollout (.mcap/.jsonl/.json)")
    p_prc.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_prc.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_prc.add_argument("--out", type=Path, default=None, help="Optional Markdown file output path")
    p_prc.add_argument("--baseline-meta", type=Path, help="Baseline run metadata JSON")
    p_prc.add_argument("--candidate-meta", type=Path, help="Candidate run metadata JSON")
    p_prc.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_prc.add_argument("--fail-on", choices=("none", "regression", "regression-or-incomparable"), default="none")
    p_prc.add_argument("--ignore-non-kinematic", action="store_true", help="Explicitly skip non-kinematic auxiliary ROS 2 topics.")
    p_prc.set_defaults(func=_cmd_pr_comment)

    p_pdiff = sub.add_parser("policy-diff", help="Detect stealth safety threshold loosening between two worldflux.toml files")
    p_pdiff.add_argument("baseline", type=Path, help="Baseline worldflux.toml policy file")
    p_pdiff.add_argument("candidate", type=Path, help="Candidate PR worldflux.toml policy file")
    p_pdiff.add_argument("--format", choices=("json", "text"), default="json")
    p_pdiff.add_argument("--fail-on", choices=("none", "relaxed"), default="none")
    p_pdiff.set_defaults(func=_cmd_policy_diff)

    p_harden = sub.add_parser("harden-plan", help="Sweep all 4 counterfactual regimes and rank hard-negative VLA remediation priorities")
    p_harden.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_harden.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_harden.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_harden.add_argument("--out", type=Path, default=None, help="Optional JSON or Markdown output path")
    p_harden.add_argument("--format", choices=("json", "markdown"), default="json")
    p_harden.add_argument("--fail-on", choices=("none", "unready"), default="none")
    p_harden.add_argument(
        "--ignore-non-kinematic",
        action="store_true",
        help="Explicitly skip non-kinematic auxiliary ROS 2 topics across nominal and counterfactual sweeps.",
    )
    p_harden.set_defaults(func=_cmd_harden_plan)

    p_sarif = sub.add_parser("sarif-summary", help="Aggregate SARIF 2.1.0 findings by severity and enforce CI error/warning gates")
    p_sarif.add_argument("sarif_json", type=Path, help="Path to WorldFlux or external SARIF 2.1.0 JSON report")
    p_sarif.add_argument("--format", choices=("json", "text"), default="json")
    p_sarif.add_argument("--fail-on", choices=("none", "warning", "error"), default="none")
    p_sarif.set_defaults(func=_cmd_sarif_summary)

    p_sbom = sub.add_parser("sbom", help="Generate a CycloneDX 1.5 JSON SBOM from any compliance-pack bundle")
    p_sbom.add_argument("bundle_dir", type=Path, help="Path to compliance-pack directory containing manifest.json")
    p_sbom.add_argument("--out", type=Path, default=None, help="Optional CycloneDX JSON output path")
    p_sbom.add_argument("--format", choices=("cyclonedx", "text"), default="cyclonedx")
    p_sbom.set_defaults(func=_cmd_sbom)

    p_gate = sub.add_parser(
        "audit-gate",
        aliases=["gate"],
        help="Single-command unified release gate combining WF-12 audit, baseline diff, and policy guard",
    )
    p_gate.add_argument("input", type=Path, help="Candidate rollout (.mcap/.jsonl/.json)")
    p_gate.add_argument("--baseline", type=Path, default=None, help="Optional baseline rollout for PR regression check")
    p_gate.add_argument("--baseline-meta", type=Path, help="Baseline run metadata JSON for comparison")
    p_gate.add_argument("--candidate-meta", type=Path, help="Candidate run metadata JSON for comparison")
    p_gate.add_argument("--policy-base", type=Path, default=None, help="Optional baseline worldflux.toml for relaxation check")
    p_gate.add_argument("--policy-cand", type=Path, default=None, help="Optional candidate worldflux.toml for relaxation check")
    p_gate.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_gate.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_gate.add_argument(
        "--perturb",
        action="append",
        default=None,
        help=f"Optional counterfactual subset ({', '.join(PERTURBATIONS)}); defaults to all {len(PERTURBATIONS)} regimes",
    )
    p_gate.add_argument("--format", choices=("json", "text"), default="json")
    p_gate.add_argument("--sarif", type=Path, default=None, help="Write candidate SARIF 2.1.0 findings")
    p_gate.add_argument("--junit", type=Path, default=None, help="Write candidate JUnit XML report")
    p_gate.add_argument("--report", type=Path, default=None, help="Write standalone CSP-safe HTML report")
    p_gate.add_argument("--json", type=Path, default=None, help="Write machine-readable JSON gate receipt")
    p_gate.add_argument("--export-fixes", type=Path, default=None, help="Export candidate failing boundary ticks to .jsonl")
    p_gate.add_argument("--min-evaluated", type=int, default=12, help="Minimum evaluated P01-P12 gates required in nominal & counterfactual runs (default 12)")
    p_gate.add_argument(
        "--ignore-non-kinematic",
        action="store_true",
        help="Explicitly skip non-kinematic auxiliary ROS 2 topics (/tf, /rosout, /clock, /diagnostics, CameraInfo).",
    )
    p_gate.add_argument(
        "--github-summary",
        action="store_true",
        help="Append Unified Gate summary to $GITHUB_STEP_SUMMARY and write $GITHUB_OUTPUT",
    )
    p_gate.set_defaults(func=_cmd_audit_gate)

    p_sum = sub.add_parser("summary-md", help="Emit an executive Fleet Release Summary Markdown table for PRs or release notes")
    p_sum.add_argument("inputs", nargs="+", type=Path, help="Directories or rollout files (.mcap/.jsonl/.json)")
    p_sum.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_sum.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_sum.add_argument("--out", type=Path, default=None, help="Optional Markdown file output path")
    p_sum.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_sum.add_argument("--ignore-non-kinematic", action="store_true", help="Explicitly skip non-kinematic auxiliary ROS 2 topics.")
    p_sum.set_defaults(func=_cmd_summary_md)

    p_budget = sub.add_parser("check-onnx-budget", help="Gate .onnx checkpoint latency against real-time edge control Hz budgets offline")
    p_budget.add_argument("input", type=Path, help="Path to .onnx policy checkpoint")
    p_budget.add_argument("--hardware", choices=tuple(_EDGE_HARDWARE_MULTIPLIERS.keys()), default="thor-humanoid")
    p_budget.add_argument("--hz", type=int, default=200, help="Positive integer control rate in Hz")
    p_budget.add_argument("--fail-on", choices=("none", "over-budget"), default="none")
    p_budget.add_argument("--measure", action="store_true", help="Benchmark live local ONNX Runtime p50/p95 inference latency (requires onnxruntime & numpy)")
    p_budget.add_argument("--measure-runs", type=int, default=20, help="Number of timed inference runs for --measure (1-200, default: 20)")
    p_budget.add_argument("--json", type=Path, default=None, help="Write machine-readable ONNX latency budget JSON receipt")
    p_budget.add_argument("--github-summary", action="store_true", help="Append ONNX edge budget summary to $GITHUB_STEP_SUMMARY and write $GITHUB_OUTPUT")
    p_budget.add_argument("--format", choices=("json", "text"), default="json")
    p_budget.set_defaults(func=_cmd_check_onnx_budget)

    p_attest = sub.add_parser("attest", help="Emit an in-toto v1.0 / SLSA provenance statement for any compliance-pack bundle")
    p_attest.add_argument("bundle_dir", type=Path, help="Path to compliance-pack directory containing manifest.json")
    p_attest.add_argument("--out", type=Path, default=None, help="Optional in-toto JSON output path")
    p_attest.add_argument("--format", choices=("in-toto", "text"), default="in-toto")
    p_attest.set_defaults(func=_cmd_attest)

    p_bcmp = sub.add_parser("benchmark-compare", help="Compare baseline vs candidate .onnx edge latency offline")
    p_bcmp.add_argument("baseline", type=Path, help="Baseline .onnx checkpoint")
    p_bcmp.add_argument("candidate", type=Path, help="Candidate .onnx checkpoint")
    p_bcmp.add_argument("--hardware", choices=tuple(_EDGE_HARDWARE_MULTIPLIERS.keys()), default="thor-humanoid")
    p_bcmp.add_argument("--hz", type=int, default=200, help="Positive integer control rate in Hz")
    p_bcmp.add_argument("--fail-on", choices=("none", "slower"), default="none")
    p_bcmp.add_argument("--format", choices=("json", "text"), default="json")
    p_bcmp.set_defaults(func=_cmd_benchmark_compare)

    p_vat = sub.add_parser("verify-attest", help="Verify an in-toto v1.0 / SLSA attestation statement against a compliance bundle")
    p_vat.add_argument("statement_json", type=Path, help="Path to worldflux.intoto.json statement")
    p_vat.add_argument("bundle_dir", type=Path, help="Path to compliance-pack bundle directory")
    p_vat.add_argument("--format", choices=("json", "text"), default="json")
    p_vat.set_defaults(func=_cmd_verify_attest)

    p_sign = sub.add_parser("sign", help="Cryptographically sign an audit receipt or bundle file (HMAC-SHA256 or Ed25519)")
    p_sign.add_argument("target", type=Path, help="Artifact file to sign")
    p_sign.add_argument("--key-file", type=Path, required=True, help="Secret HMAC key file or Ed25519 private PEM file")
    p_sign.add_argument("--algorithm", choices=("hmac-sha256", "ed25519"), default="hmac-sha256")
    p_sign.add_argument("--out", type=Path, default=None, help="Signature envelope output path (.sig.json)")
    p_sign.add_argument("--tsa-url", type=str, default=None, help="Optional RFC 3161 TSA URL (posts ONLY the 32-byte SHA-256 hash; zero log egress)")
    p_sign.add_argument("--tsa-token", type=Path, default=None, help="Optional pre-acquired RFC 3161 .tsr response file for air-gapped attachment")
    p_sign.add_argument("--tsa-timeout", type=float, default=10.0, help="Timeout in seconds for --tsa-url request (default: 10.0)")
    p_sign.add_argument("--format", choices=("json", "text"), default="json")
    p_sign.set_defaults(func=_cmd_sign)

    p_vsig = sub.add_parser("verify-sig", help="Verify HMAC-SHA256 or Ed25519 signature over an artifact")
    p_vsig.add_argument("target", type=Path, help="Original artifact file")
    p_vsig.add_argument("signature", type=Path, help="Signature envelope (.sig.json)")
    p_vsig.add_argument("--key-file", type=Path, required=True, help="Secret HMAC key file or Ed25519 public PEM file")
    p_vsig.add_argument("--algorithm", choices=("hmac-sha256", "ed25519"), default=None, help="Pin required signature algorithm (recommended)")
    p_vsig.add_argument("--require-tsa", action="store_true", help="Fail closed unless a valid rfc3161_timestamp matches target SHA-256")
    p_vsig.add_argument("--tsa-ca-file", type=Path, default=None, help="CA PEM file for full OpenSSL CMS chain verification (`openssl ts -verify`); recommended with --require-tsa")
    p_vsig.add_argument("--format", choices=("json", "text"), default="json")
    p_vsig.set_defaults(func=_cmd_verify_sig)

    p_pre = sub.add_parser("init-precommit", help="Scaffold a .pre-commit-config.yaml running WorldFlux safety gates locally")
    p_pre.add_argument("--output", type=Path, default=Path(".pre-commit-config.yaml"))
    p_pre.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_pre.set_defaults(func=_cmd_init_precommit)

    p_card = sub.add_parser("cert-card", help="Emit a Hugging Face / GitHub Safety Model Card Markdown receipt")
    p_card.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_card.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_card.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_card.add_argument("--out", type=Path, default=None, help="Optional SAFETY_CARD.md output path")
    p_card.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_card.add_argument("--ignore-non-kinematic", action="store_true", help="Explicitly skip non-kinematic auxiliary ROS 2 topics.")
    p_card.set_defaults(func=_cmd_cert_card)

    p_bk = sub.add_parser("init-buildkite", help="Scaffold a Buildkite pipeline running audit-gate, sbom, and attest")
    p_bk.add_argument("--output", type=Path, default=Path(".buildkite/pipeline.yml"))
    p_bk.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_bk.set_defaults(func=_cmd_init_buildkite)

    p_risk = sub.add_parser("risk-score", help="Compute a 0-100 fleet screening score when required signals are present")
    p_risk.add_argument("inputs", nargs="+", type=Path, help="Directories or rollout files (.mcap/.jsonl/.json)")
    p_risk.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_risk.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_risk.add_argument("--fail-above", type=float, default=None,
                        help="Exit 2 on insufficient coverage or a score above this threshold (0–100)")
    p_risk.add_argument("--ignore-non-kinematic", action="store_true", help="Explicitly skip non-kinematic auxiliary ROS 2 topics.")
    p_risk.add_argument("--format", choices=("json", "text"), default="json")
    p_risk.set_defaults(func=_cmd_risk_score)

    p_jnk = sub.add_parser("init-jenkins", help="Scaffold a declarative Jenkinsfile running audit-gate, risk-score, sbom, and attest")
    p_jnk.add_argument("--output", type=Path, default=Path("Jenkinsfile"))
    p_jnk.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_jnk.set_defaults(func=_cmd_init_jenkins)

    p_eu = sub.add_parser("eu-ai-act-pack", help="Emit EU AI Act Annex IV High-Risk Technical Documentation Markdown or JSON")
    p_eu.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_eu.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_eu.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_eu.add_argument("--out", type=Path, default=None, help="Optional ANNEX_IV_DOSSIER.md output path")
    p_eu.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_eu.set_defaults(func=_cmd_eu_ai_act_pack)

    p_cci = sub.add_parser("init-circleci", help="Scaffold a CircleCI 2.1 config running audit-gate, risk-score, and eu-ai-act-pack")
    p_cci.add_argument("--output", type=Path, default=Path(".circleci/config.yml"))
    p_cci.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_cci.set_defaults(func=_cmd_init_circleci)

    p_ul = sub.add_parser("ul4600-case", help="Emit an ANSI/UL 4600 Goal Structuring Notation Safety Case Markdown or JSON receipt")
    p_ul.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_ul.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_ul.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_ul.add_argument("--out", type=Path, default=None, help="Optional UL4600_SAFETY_CASE.md output path")
    p_ul.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_ul.set_defaults(func=_cmd_ul4600_case)

    p_az = sub.add_parser("init-azure", help="Scaffold an Azure DevOps pipeline YAML running ul4600-case, risk-score, and compliance-pack")
    p_az.add_argument("--output", type=Path, default=Path("azure-pipelines.yml"))
    p_az.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_az.set_defaults(func=_cmd_init_azure)

    p_iso = sub.add_parser("iso10218-check", help="Emit an ISO 10218-1:2025 / ISO/TS 15066 clause conformance checklist")
    p_iso.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_iso.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_iso.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_iso.add_argument("--out", type=Path, default=None, help="Optional ISO10218_CHECKLIST.md output path")
    p_iso.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_iso.set_defaults(func=_cmd_iso10218_check)

    p_dck = sub.add_parser("init-docker", help="Scaffold a hardened non-root air-gapped Dockerfile running worldflux-cli")
    p_dck.add_argument("--output", type=Path, default=Path("Dockerfile.worldflux"))
    p_dck.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_dck.set_defaults(func=_cmd_init_docker)

    p_nist = sub.add_parser("nist-rmf-map", help="Emit a NIST AI RMF 1.0 (GOVERN, MAP, MEASURE, MANAGE) alignment profile")
    p_nist.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_nist.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_nist.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_nist.add_argument("--out", type=Path, default=None, help="Optional NIST_AI_RMF_PROFILE.md output path")
    p_nist.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_nist.set_defaults(func=_cmd_nist_rmf_map)

    p_k8s = sub.add_parser("init-k8s-job", help="Scaffold a hardened non-root Kubernetes batch/v1 Job manifest running worldflux-cli")
    p_k8s.add_argument("--output", type=Path, default=Path("worldflux-audit-job.yaml"))
    p_k8s.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_k8s.set_defaults(func=_cmd_init_k8s_job)

    p_soc2 = sub.add_parser("soc2-evidence", help="Emit AICPA SOC 2 Type II Trust Services Criteria control evidence Markdown or JSON")
    p_soc2.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_soc2.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_soc2.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_soc2.add_argument("--out", type=Path, default=None, help="Optional SOC2_EVIDENCE.md output path")
    p_soc2.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_soc2.set_defaults(func=_cmd_soc2_evidence)

    p_helm = sub.add_parser("init-helm", help="Scaffold a Helm v2 chart running hardened WorldFlux safety jobs")
    p_helm.add_argument("--out-dir", type=Path, default=Path("charts/worldflux-gate"))
    p_helm.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_helm.set_defaults(func=_cmd_init_helm)

    p_27001 = sub.add_parser("iso27001-annex-a", help="Emit ISO/IEC 27001:2022 Annex A control evidence Markdown or JSON")
    p_27001.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_27001.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_27001.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_27001.add_argument("--out", type=Path, default=None, help="Optional ISO27001_ANNEX_A.md output path")
    p_27001.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_27001.set_defaults(func=_cmd_iso27001_annex_a)

    p_tf = sub.add_parser("init-terraform", help="Scaffold a Terraform HCL Kubernetes Job running worldflux-cli")
    p_tf.add_argument("--output", type=Path, default=Path("worldflux_gate.tf"))
    p_tf.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_tf.set_defaults(func=_cmd_init_terraform)

    p_fda = sub.add_parser("fda-pccp-pack", help="Emit FDA PCCP medical/surgical AI/ML verification dossier Markdown or JSON")
    p_fda.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_fda.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default="hospital-sidewalk")
    p_fda.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_fda.add_argument("--out", type=Path, default=None, help="Optional FDA_PCCP_DOSSIER.md output path")
    p_fda.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_fda.set_defaults(func=_cmd_fda_pccp_pack)

    p_argo = sub.add_parser("init-argocd", help="Scaffold an ArgoCD GitOps Application manifest running worldflux-gate Helm chart")
    p_argo.add_argument("--output", type=Path, default=Path("argocd-worldflux-app.yaml"))
    p_argo.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_argo.set_defaults(func=_cmd_init_argocd)

    p_sotif = sub.add_parser("sotif-pack", help="Emit ISO 21448:2022 (SOTIF) triggering-condition & Area 2/3 verification dossier")
    p_sotif.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_sotif.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_sotif.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_sotif.add_argument("--out", type=Path, default=None, help="Optional ISO21448_SOTIF_PACK.md output path")
    p_sotif.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_sotif.set_defaults(func=_cmd_sotif_pack)

    p_flux = sub.add_parser("init-flux", help="Scaffold a FluxCD Kustomization and hardened pre-reconcile safety Job")
    p_flux.add_argument("--output", type=Path, default=Path("flux-worldflux-kustomization.yaml"))
    p_flux.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_flux.set_defaults(func=_cmd_init_flux)

    p_iec = sub.add_parser("iec61508-sil", help="Emit IEC 61508-3 / ISO 13849-1 SIL-3 / PL-e functional safety dossier")
    p_iec.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_iec.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_iec.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_iec.add_argument("--out", type=Path, default=None, help="Optional IEC61508_SIL_DOSSIER.md output path")
    p_iec.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_iec.set_defaults(func=_cmd_iec61508_sil)

    p_dag = sub.add_parser("init-dagger", help="Scaffold a reproducible Dagger Python SDK container-native safety gate")
    p_dag.add_argument("--output", type=Path, default=Path("worldflux_dagger.py"))
    p_dag.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_dag.set_defaults(func=_cmd_init_dagger)

    p_fed = sub.add_parser("fedramp-oscal", help="Emit FedRAMP / NIST SP 800-53 Rev. 5 OSCAL 1.1.2 control evidence")
    p_fed.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_fed.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_fed.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_fed.add_argument("--out", type=Path, default=None, help="Optional FEDRAMP_OSCAL_ASSESSMENT.md or .json path")
    p_fed.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_fed.set_defaults(func=_cmd_fedramp_oscal)

    p_nix = sub.add_parser("init-nix", help="Scaffold a hermetic Nix Flake safety verification runner")
    p_nix.add_argument("--output", type=Path, default=Path("flake.nix"))
    p_nix.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_nix.set_defaults(func=_cmd_init_nix)

    p_do = sub.add_parser("do178c-dal", help="Emit RTCA DO-178C / ED-12C autonomous aviation verification tables")
    p_do.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_do.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_do.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_do.add_argument("--out", type=Path, default=None, help="Optional DO178C_VERIFICATION_PACK.md output path")
    p_do.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_do.set_defaults(func=_cmd_do178c_dal)

    p_bzl = sub.add_parser("init-bazel", help="Scaffold a hermetic Bazel sh_test safety target")
    p_bzl.add_argument("--output", type=Path, default=Path("BUILD.worldflux.bazel"))
    p_bzl.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_bzl.set_defaults(func=_cmd_init_bazel)

    p_26262 = sub.add_parser("iso26262-asil", help="Emit ISO 26262-6:2018 (ASIL-D) automotive safety evidence")
    p_26262.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_26262.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_26262.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_26262.add_argument("--out", type=Path, default=None, help="Optional ISO26262_ASIL_PACK.md output path")
    p_26262.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_26262.set_defaults(func=_cmd_iso26262_asil)

    p_bb = sub.add_parser("init-bitbucket", help="Scaffold a Bitbucket Pipelines YAML safety gate")
    p_bb.add_argument("--output", type=Path, default=Path("bitbucket-pipelines.yml"))
    p_bb.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_bb.set_defaults(func=_cmd_init_bitbucket)

    p_13482 = sub.add_parser("iso13482-pack", help="Emit ISO 3691-4 / ISO 13482 industrial truck & service robot evidence")
    p_13482.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_13482.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_13482.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_13482.add_argument("--out", type=Path, default=None, help="Optional ISO3691_13482_PACK.md output path")
    p_13482.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_13482.set_defaults(func=_cmd_iso13482_pack)

    p_cb = sub.add_parser("init-codebuild", help="Scaffold an AWS CodeBuild private-VPC safety buildspec")
    p_cb.add_argument("--output", type=Path, default=Path("buildspec.worldflux.yml"))
    p_cb.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_cb.set_defaults(func=_cmd_init_codebuild)

    p_eum = sub.add_parser("eu-machinery-pack", help="Emit Regulation (EU) 2023/1230 Annex III EHSR & Annex IV safety evidence")
    p_eum.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_eum.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_eum.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_eum.add_argument("--out", type=Path, default=None, help="Optional EU_MACHINERY_2023_1230_PACK.md output path")
    p_eum.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_eum.set_defaults(func=_cmd_eu_machinery_pack)

    p_gcb = sub.add_parser("init-cloudbuild", help="Scaffold a Google Cloud Build private-pool safety pipeline")
    p_gcb.add_argument("--output", type=Path, default=Path("cloudbuild.worldflux.yaml"))
    p_gcb.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_gcb.set_defaults(func=_cmd_init_cloudbuild)

    p_62443 = sub.add_parser("iec62443-pack", help="Emit IEC 62443-4-2 (SL-3) industrial robotics OT security evidence")
    p_62443.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_62443.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_62443.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_62443.add_argument("--out", type=Path, default=None, help="Optional IEC62443_SL3_PACK.md output path")
    p_62443.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_62443.set_defaults(func=_cmd_iec62443_pack)

    p_tek = sub.add_parser("init-tekton", help="Scaffold a Tekton Pipelines v1 non-root OT safety gate Task")
    p_tek.add_argument("--output", type=Path, default=Path("worldflux-tekton-task.yaml"))
    p_tek.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_tek.set_defaults(func=_cmd_init_tekton)

    p_cra = sub.add_parser("eu-cra-pack", help="Emit Regulation (EU) 2024/2847 (EU CRA) Annex I cybersecurity safety evidence")
    p_cra.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_cra.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_cra.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_cra.add_argument("--out", type=Path, default=None, help="Optional EU_CRA_ANNEX_I_PACK.md output path")
    p_cra.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_cra.set_defaults(func=_cmd_eu_cra_pack)

    p_drn = sub.add_parser("init-drone", help="Scaffold a Drone CI / Harness docker pipeline running eu-cra-pack and audit-gate")
    p_drn.add_argument("--output", type=Path, default=Path(".drone.yml"))
    p_drn.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_drn.set_defaults(func=_cmd_init_drone)

    p_cmmc = sub.add_parser("cmmc-l2-pack", help="Emit DoD CMMC 2.0 Level 2 / NIST SP 800-171 defense robotics evidence")
    p_cmmc.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_cmmc.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_cmmc.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_cmmc.add_argument("--out", type=Path, default=None, help="Optional CMMC_L2_ASSESSMENT.md output path")
    p_cmmc.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_cmmc.set_defaults(func=_cmd_cmmc_l2_pack)

    p_tc = sub.add_parser("init-teamcity", help="Scaffold a JetBrains TeamCity Kotlin DSL safety gate")
    p_tc.add_argument("--output", type=Path, default=Path(".teamcity/settings.kts"))
    p_tc.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_tc.set_defaults(func=_cmd_init_teamcity)

    p_42001 = sub.add_parser("iso42001-aims", help="Emit ISO/IEC 42001:2023 AI Management System (AIMS) evidence")
    p_42001.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_42001.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_42001.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_42001.add_argument("--out", type=Path, default=None, help="Optional ISO42001_AIMS_PACK.md output path")
    p_42001.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_42001.set_defaults(func=_cmd_iso42001_aims)

    p_sem = sub.add_parser("init-semaphore", help="Scaffold a Semaphore CI safety gate workflow")
    p_sem.add_argument("--output", type=Path, default=Path(".semaphore/semaphore.yml"))
    p_sem.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_sem.set_defaults(func=_cmd_init_semaphore)

    p_r1508 = sub.add_parser("ansi-r1508-pack", help="Emit ANSI/A3 R15.08 Industrial Mobile Robot (IMR) safety evidence")
    p_r1508.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_r1508.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_r1508.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_r1508.add_argument("--out", type=Path, default=None, help="Optional ANSI_R1508_PACK.md output path")
    p_r1508.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_r1508.set_defaults(func=_cmd_ansi_r1508_pack)

    p_conc = sub.add_parser("init-concourse", help="Scaffold a Concourse CI pipeline running ansi-r1508-pack and audit-gate")
    p_conc.add_argument("--output", type=Path, default=Path("concourse-worldflux-pipeline.yml"))
    p_conc.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_conc.set_defaults(func=_cmd_init_concourse)

    p_21434 = sub.add_parser("iso21434-csms", help="Emit ISO/SAE 21434:2021 Automotive & Autonomous Fleet CSMS evidence")
    p_21434.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_21434.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_21434.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_21434.add_argument("--out", type=Path, default=None, help="Optional ISO21434_CSMS_PACK.md output path")
    p_21434.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_21434.add_argument("--fail-on-hold", action="store_true", help="Exit 2 when CSMS conformance is on remediation hold (default)")
    p_21434.set_defaults(func=_cmd_iso21434_csms)

    p_earth = sub.add_parser("init-earthly", help="Scaffold an Earthly Earthfile running iso21434-csms and audit-gate")
    p_earth.add_argument("--output", type=Path, default=Path("Earthfile"))
    p_earth.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_earth.set_defaults(func=_cmd_init_earthly)

    p_r157 = sub.add_parser("un-r157-alks", help="Emit UNECE Regulation No. 157 (ALKS & DSSAD) verification evidence")
    p_r157.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_r157.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_r157.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_r157.add_argument("--out", type=Path, default=None, help="Optional UN_R157_ALKS_PACK.md output path")
    p_r157.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_r157.add_argument("--fail-on-hold", action="store_true", help="Exit 2 when UN R157 conformance is on remediation hold (default)")
    p_r157.set_defaults(func=_cmd_un_r157_alks)

    p_wp = sub.add_parser("init-woodpecker", help="Scaffold a Woodpecker CI pipeline running un-r157-alks and audit-gate")
    p_wp.add_argument("--output", type=Path, default=Path(".woodpecker.yml"))
    p_wp.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_wp.set_defaults(func=_cmd_init_woodpecker)

    p_62304 = sub.add_parser("iec62304-med", help="Emit IEC 62304:2006+A1:2015 Class C Medical Robotics Software evidence")
    p_62304.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_62304.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_62304.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_62304.add_argument("--out", type=Path, default=None, help="Optional IEC62304_CLASS_C_PACK.md output path")
    p_62304.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_62304.add_argument("--fail-on-hold", action="store_true", help="Exit 2 when IEC 62304 conformance is on remediation hold (default)")
    p_62304.set_defaults(func=_cmd_iec62304_med)

    p_gitea = sub.add_parser("init-gitea", help="Scaffold a Gitea Actions workflow running iec62304-med and audit-gate")
    p_gitea.add_argument("--output", type=Path, default=Path(".gitea/workflows/worldflux-iec62304.yml"))
    p_gitea.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default="hospital-sidewalk")
    p_gitea.set_defaults(func=_cmd_init_gitea)

    p_13849 = sub.add_parser("iso13849-pl", help="Emit ISO 13849-1:2023 Performance Level PL-e / Cat 4 evidence")
    p_13849.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_13849.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_13849.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_13849.add_argument("--out", type=Path, default=None, help="Optional ISO13849_PLE_PACK.md output path")
    p_13849.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_13849.add_argument("--fail-on-hold", action="store_true", help="Exit 2 when ISO 13849 conformance is on remediation hold (default)")
    p_13849.set_defaults(func=_cmd_iso13849_pl)

    p_harn = sub.add_parser("init-harness", help="Scaffold a Harness CI pipeline running iso13849-pl and audit-gate")
    p_harn.add_argument("--output", type=Path, default=Path(".harness/worldflux-pipeline.yaml"))
    p_harn.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_harn.set_defaults(func=_cmd_init_harness)

    p_nis2 = sub.add_parser("nis2-eu-pack", help="Emit EU NIS2 Directive (EU) 2022/2555 Article 21 supply-chain evidence")
    p_nis2.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_nis2.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_nis2.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_nis2.add_argument("--out", type=Path, default=None, help="Optional EU_NIS2_ART21_PACK.md output path")
    p_nis2.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_nis2.add_argument("--fail-on-hold", action="store_true", help="Exit 2 when NIS2 conformance is on remediation hold (default)")
    p_nis2.set_defaults(func=_cmd_nis2_eu_pack)

    p_cf = sub.add_parser("init-codefresh", help="Scaffold a Codefresh CI workflow running nis2-eu-pack and audit-gate")
    p_cf.add_argument("--output", type=Path, default=Path("codefresh.yml"))
    p_cf.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_cf.set_defaults(func=_cmd_init_codefresh)

    p_62061 = sub.add_parser("iec62061-sil", help="Emit IEC 62061:2021 SIL-3 Machinery Safety Control evidence")
    p_62061.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_62061.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_62061.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_62061.add_argument("--out", type=Path, default=None, help="Optional IEC62061_SIL3_PACK.md output path")
    p_62061.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_62061.add_argument("--fail-on-hold", action="store_true", help="Exit 2 when IEC 62061 conformance is on remediation hold (default)")
    p_62061.set_defaults(func=_cmd_iec62061_sil)

    p_tr = sub.add_parser("init-travis", help="Scaffold a Travis CI .travis.yml running iec62061-sil and audit-gate")
    p_tr.add_argument("--output", type=Path, default=Path(".travis.yml"))
    p_tr.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_tr.set_defaults(func=_cmd_init_travis)

    p_7001 = sub.add_parser("ieee7001-transp", help="Emit IEEE 7001-2021 Autonomous Systems Transparency evidence")
    p_7001.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_7001.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_7001.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_7001.add_argument("--out", type=Path, default=None, help="Optional IEEE7001_TRANSPARENCY_PACK.md output path")
    p_7001.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_7001.add_argument("--fail-on-hold", action="store_true", help="Exit 2 when IEEE 7001 conformance is on remediation hold (default)")
    p_7001.set_defaults(func=_cmd_ieee7001_transp)

    p_spin = sub.add_parser("init-spinnaker", help="Scaffold a Spinnaker CD pipeline running ieee7001-transp and audit-gate")
    p_spin.add_argument("--output", type=Path, default=Path("spinnaker-worldflux-pipeline.json"))
    p_spin.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_spin.set_defaults(func=_cmd_init_spinnaker)

    p_13485 = sub.add_parser("iso13485-qms", help="Emit ISO 13485:2016 Medical & Surgical Robotics QMS evidence")
    p_13485.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_13485.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_13485.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_13485.add_argument("--out", type=Path, default=None, help="Optional ISO13485_QMS_PACK.md output path")
    p_13485.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_13485.add_argument("--fail-on-hold", action="store_true", help="Exit 2 when ISO 13485 QMS conformance is on remediation hold (default)")
    p_13485.set_defaults(func=_cmd_iso13485_qms)

    p_nomad = sub.add_parser("init-nomad", help="Scaffold a HashiCorp Nomad batch job running iso13485-qms and audit-gate")
    p_nomad.add_argument("--output", type=Path, default=Path("worldflux-gate.nomad.hcl"))
    p_nomad.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_nomad.set_defaults(func=_cmd_init_nomad)

    p_stanag = sub.add_parser("stanag4586-uxv", help="Emit NATO STANAG 4586 UxV interoperability & autonomous safety evidence")
    p_stanag.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_stanag.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_stanag.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_stanag.add_argument("--out", type=Path, default=None, help="Optional STANAG4586_UXV_PACK.md output path")
    p_stanag.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_stanag.add_argument("--fail-on-hold", action="store_true", help="Exit 2 when STANAG 4586 conformance is on remediation hold (default)")
    p_stanag.set_defaults(func=_cmd_stanag4586_uxv)

    p_pulumi = sub.add_parser("init-pulumi", help="Scaffold a Pulumi IaC safety gate running stanag4586-uxv and audit-gate")
    p_pulumi.add_argument("--output", type=Path, default=Path("pulumi_worldflux_gate.py"))
    p_pulumi.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_pulumi.set_defaults(func=_cmd_init_pulumi)

    p_22163 = sub.add_parser("iso22163-rail", help="Emit ISO 22163:2023 & EN 50128 SIL-4 Autonomous Rail safety evidence")
    p_22163.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_22163.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_22163.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_22163.add_argument("--out", type=Path, default=None, help="Optional ISO22163_RAIL_PACK.md output path")
    p_22163.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_22163.add_argument("--fail-on-hold", action="store_true", help="Exit 2 when ISO 22163 Rail conformance is on remediation hold (default)")
    p_22163.set_defaults(func=_cmd_iso22163_rail)

    p_os = sub.add_parser("init-openshift", help="Scaffold a Red Hat OpenShift Tekton PipelineRun running iso22163-rail and audit-gate")
    p_os.add_argument("--output", type=Path, default=Path("openshift-worldflux-pipeline.yaml"))
    p_os.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_os.set_defaults(func=_cmd_init_openshift)

    p_semi = sub.add_parser("semi-e187-fab", help="Emit SEMI E187 & SEMI S2 semiconductor fab robotics verification evidence")
    p_semi.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_semi.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_semi.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_semi.add_argument("--out", type=Path, default=None, help="Optional SEMI_E187_FAB_PACK.md output path")
    p_semi.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_semi.add_argument("--fail-on-hold", action="store_true", help="Exit 2 when SEMI E187 conformance is on remediation hold (default)")
    p_semi.set_defaults(func=_cmd_semi_e187_fab)

    p_ans = sub.add_parser("init-ansible", help="Scaffold an Ansible playbook running semi-e187-fab and audit-gate")
    p_ans.add_argument("--output", type=Path, default=Path("worldflux-ansible-playbook.yml"))
    p_ans.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_ans.set_defaults(func=_cmd_init_ansible)

    p_imo = sub.add_parser("imo-mass-maritime", help="Emit IMO MASS Code & COLREGs autonomous maritime safety evidence")
    p_imo.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_imo.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_imo.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_imo.add_argument("--out", type=Path, default=None, help="Optional IMO_MASS_MARITIME_PACK.md output path")
    p_imo.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_imo.add_argument("--fail-on-hold", action="store_true", help="Exit 2 when IMO MASS conformance is on remediation hold (default)")
    p_imo.set_defaults(func=_cmd_imo_mass_maritime)

    p_chef = sub.add_parser("init-chef", help="Scaffold a Chef InSpec control running imo-mass-maritime and audit-gate")
    p_chef.add_argument("--output", type=Path, default=Path("worldflux_inspec_control.rb"))
    p_chef.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_chef.set_defaults(func=_cmd_init_chef)

    p_61850 = sub.add_parser("iec61850-grid", help="Emit IEC 61850 & NERC CIP-007 autonomous grid robotics safety evidence")
    p_61850.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_61850.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_61850.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_61850.add_argument("--out", type=Path, default=None, help="Optional IEC61850_GRID_PACK.md output path")
    p_61850.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_61850.add_argument("--fail-on-hold", action="store_true", help="Exit 2 when IEC 61850 conformance is on remediation hold (default)")
    p_61850.set_defaults(func=_cmd_iec61850_grid)

    p_pup = sub.add_parser("init-puppet", help="Scaffold a Puppet Bolt plan running iec61850-grid and audit-gate")
    p_pup.add_argument("--output", type=Path, default=Path("worldflux_puppet_plan.pp"))
    p_pup.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_pup.set_defaults(func=_cmd_init_puppet)

    p_17757 = sub.add_parser("iso17757-mining", help="Emit ISO 17757:2019 & MSHA 30 CFR autonomous mining safety evidence")
    p_17757.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_17757.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_17757.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_17757.add_argument("--out", type=Path, default=None, help="Optional ISO17757_MINING_PACK.md output path")
    p_17757.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_17757.add_argument("--fail-on-hold", action="store_true", help="Exit 2 when ISO 17757 conformance is on remediation hold (default)")
    p_17757.set_defaults(func=_cmd_iso17757_mining)

    p_salt = sub.add_parser("init-saltstack", help="Scaffold a SaltStack SLS air-gapped state running iso17757-mining and audit-gate")
    p_salt.add_argument("--output", type=Path, default=Path("worldflux_salt_state.sls"))
    p_salt.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_salt.set_defaults(func=_cmd_init_saltstack)

    p_18497 = sub.add_parser("iso18497-agri", help="Emit ISO 18497:2018 & ASABE S653 autonomous agriculture safety evidence")
    p_18497.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_18497.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_18497.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_18497.add_argument("--out", type=Path, default=None, help="Optional ISO18497_AGRI_PACK.md output path")
    p_18497.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_18497.add_argument("--fail-on-hold", action="store_true", help="Exit 2 when ISO 18497 conformance is on remediation hold (default)")
    p_18497.set_defaults(func=_cmd_iso18497_agri)

    p_xp = sub.add_parser("init-crossplane", help="Scaffold a Crossplane SafetyGateXR running iso18497-agri and audit-gate")
    p_xp.add_argument("--output", type=Path, default=Path("crossplane-worldflux-xr.yaml"))
    p_xp.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_xp.set_defaults(func=_cmd_init_crossplane)

    p_12100 = sub.add_parser("iso12100-risk", help="Emit ISO 12100:2010 machinery risk assessment & reduction evidence")
    p_12100.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_12100.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_12100.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_12100.add_argument("--out", type=Path, default=None, help="Optional ISO12100_RISK_PACK.md output path")
    p_12100.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_12100.add_argument("--fail-on-hold", action="store_true", help="Exit 2 when ISO 12100 conformance is on remediation hold (default)")
    p_12100.set_defaults(func=_cmd_iso12100_risk)

    p_tofu = sub.add_parser("init-opentofu", help="Scaffold an OpenTofu HCL air-gapped gate running iso12100-risk and audit-gate")
    p_tofu.add_argument("--output", type=Path, default=Path("worldflux_gate.tofu"))
    p_tofu.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_tofu.set_defaults(func=_cmd_init_opentofu)

    p_39001 = sub.add_parser("iso39001-yard", help="Emit ISO 39001:2012 & OSHA 1910.178 autonomous yard truck safety evidence")
    p_39001.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_39001.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_39001.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_39001.add_argument("--out", type=Path, default=None, help="Optional ISO39001_YARD_PACK.md output path")
    p_39001.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_39001.add_argument("--fail-on-hold", action="store_true", help="Exit 2 when ISO 39001 conformance is on remediation hold (default)")
    p_39001.set_defaults(func=_cmd_iso39001_yard)

    p_pkr = sub.add_parser("init-packer", help="Scaffold a HashiCorp Packer HCL golden-image gate running iso39001-yard and audit-gate")
    p_pkr.add_argument("--output", type=Path, default=Path("worldflux-gate.pkr.hcl"))
    p_pkr.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_pkr.set_defaults(func=_cmd_init_packer)

    p_atex = sub.add_parser("atex-iecex-ex", help="Emit ATEX 2014/34/EU & IECEx Zone 1/2 hazardous-atmosphere safety evidence")
    p_atex.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_atex.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_atex.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_atex.add_argument("--out", type=Path, default=None, help="Optional ATEX_IECEX_PACK.md output path")
    p_atex.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_atex.add_argument("--fail-on-hold", action="store_true", help="Exit 2 when ATEX/IECEx conformance is on remediation hold (default)")
    p_atex.set_defaults(func=_cmd_atex_iecex_ex)

    p_vg = sub.add_parser("init-vagrant", help="Scaffold a HashiCorp Vagrant air-gapped sandbox running atex-iecex-ex and audit-gate")
    p_vg.add_argument("--output", type=Path, default=Path("Vagrantfile.worldflux"))
    p_vg.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_vg.set_defaults(func=_cmd_init_vagrant)

    p_sis = sub.add_parser("iec61511-sis", help="Verify IEC 61511-1:2016 SIL-3 and NRC 10 CFR 50 App B process/nuclear SIS compliance")
    p_sis.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_sis.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_sis.add_argument("--policy", type=Path, default=None)
    p_sis.add_argument("--out", type=Path, default=None)
    p_sis.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_sis.set_defaults(func=_cmd_iec61511_sis)

    p_cue = sub.add_parser("init-cuelang", help="Scaffold a CUE Lang policy-as-code module running iec61511-sis and audit-gate")
    p_cue.add_argument("--output", type=Path, default=Path("worldflux_gate.cue"))
    p_cue.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_cue.set_defaults(func=_cmd_init_cuelang)

    p_reach = sub.add_parser("iso13855-reach", help="Verify ISO 13855:2024 and ANSI/RIA R15.06 safeguard positioning & separation distance")
    p_reach.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_reach.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_reach.add_argument("--policy", type=Path, default=None)
    p_reach.add_argument("--out", type=Path, default=None)
    p_reach.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_reach.set_defaults(func=_cmd_iso13855_reach)

    p_opa = sub.add_parser("init-opa", help="Scaffold an Open Policy Agent Rego v1 policy enforcing iso13855-reach and audit-gate")
    p_opa.add_argument("--output", type=Path, default=Path("worldflux_gate.rego"))
    p_opa.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_opa.set_defaults(func=_cmd_init_opa)

    p_cfr = sub.add_parser("fda-21cfr11-gamp5", help="Verify FDA 21 CFR Part 11 and ISPE GAMP 5 2nd Ed. biopharma robotics compliance")
    p_cfr.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_cfr.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_cfr.add_argument("--policy", type=Path, default=None)
    p_cfr.add_argument("--out", type=Path, default=None)
    p_cfr.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_cfr.set_defaults(func=_cmd_fda_21cfr11_gamp5)

    p_kyv = sub.add_parser("init-kyverno", help="Scaffold a Kyverno ClusterPolicy enforcing fda-21cfr11-gamp5 and audit-gate")
    p_kyv.add_argument("--output", type=Path, default=Path("kyverno-worldflux-policy.yaml"))
    p_kyv.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_kyv.set_defaults(func=_cmd_init_kyverno)

    p_espe = sub.add_parser("iec61496-espe", help="Verify IEC 61496-1/-2/-3 safety LiDAR/AOPD and EN ISO 13850 E-Stop compliance")
    p_espe.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_espe.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_espe.add_argument("--policy", type=Path, default=None)
    p_espe.add_argument("--out", type=Path, default=None)
    p_espe.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_espe.set_defaults(func=_cmd_iec61496_espe)

    p_b2 = sub.add_parser("init-buck2", help="Scaffold a Meta Buck2 Starlark genrule running iec61496-espe and audit-gate")
    p_b2.add_argument("--output", type=Path, default=Path("BUCK.worldflux"))
    p_b2.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_b2.set_defaults(func=_cmd_init_buck2)

    p_pr = sub.add_parser("iec62046-presence", help="Verify IEC/TS 62046:2018 presence-sensing and ISO 13857:2019 reach safety distances")
    p_pr.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_pr.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_pr.add_argument("--policy", type=Path, default=None)
    p_pr.add_argument("--out", type=Path, default=None)
    p_pr.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_pr.set_defaults(func=_cmd_iec62046_presence)

    p_jf = sub.add_parser("init-justfile", help="Scaffold a justfile.worldflux runner executing iec62046-presence and audit-gate")
    p_jf.add_argument("--output", type=Path, default=Path("justfile.worldflux"))
    p_jf.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_jf.set_defaults(func=_cmd_init_justfile)

    p_c2 = sub.add_parser("iso10218-2-cell", help="Verify ISO 10218-2:2025 robot system integration & collaborative workspace compliance")
    p_c2.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_c2.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_c2.add_argument("--policy", type=Path, default=None)
    p_c2.add_argument("--out", type=Path, default=None)
    p_c2.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_c2.set_defaults(func=_cmd_iso10218_2_cell)

    p_sk = sub.add_parser("init-skaffold", help="Scaffold a Google Skaffold Kubernetes verify gate running iso10218-2-cell and audit-gate")
    p_sk.add_argument("--output", type=Path, default=Path("skaffold.worldflux.yaml"))
    p_sk.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_sk.set_defaults(func=_cmd_init_skaffold)

    p_ul31 = sub.add_parser("ul3100-amr", help="Verify ANSI/UL 3100 & IEEE 1872.2 automated mobile platform / AMR safety compliance")
    p_ul31.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_ul31.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_ul31.add_argument("--policy", type=Path, default=None)
    p_ul31.add_argument("--out", type=Path, default=None)
    p_ul31.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_ul31.set_defaults(func=_cmd_ul3100_amr)

    p_tl = sub.add_parser("init-tilt", help="Scaffold a Tiltfile.worldflux resource running ul3100-amr and audit-gate")
    p_tl.add_argument("--output", type=Path, default=Path("Tiltfile.worldflux"))
    p_tl.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_tl.set_defaults(func=_cmd_init_tilt)

    p_ls = sub.add_parser("iso22737-lsad", help="Verify ISO 22737:2021 low-speed automated driving & SAE J3016 L4 shuttle safety")
    p_ls.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_ls.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_ls.add_argument("--policy", type=Path, default=None)
    p_ls.add_argument("--out", type=Path, default=None)
    p_ls.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_ls.set_defaults(func=_cmd_iso22737_lsad)

    p_tf = sub.add_parser("init-taskfile", help="Scaffold a Taskfile.worldflux.yml runner executing iso22737-lsad and audit-gate")
    p_tf.add_argument("--output", type=Path, default=Path("Taskfile.worldflux.yml"))
    p_tf.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_tf.set_defaults(func=_cmd_init_taskfile)

    p_es = sub.add_parser("en-iso-13850-estop", help="Verify EN ISO 13850:2015 emergency stop (Cat 0/Cat 1) and ISO 13851 safe-state")
    p_es.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_es.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_es.add_argument("--policy", type=Path, default=None)
    p_es.add_argument("--out", type=Path, default=None)
    p_es.add_argument("--fail-on-warn", action="store_true")
    p_es.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_es.set_defaults(func=_cmd_en_iso_13850_estop)

    p_mk = sub.add_parser("init-makefile", help="Scaffold a Makefile.worldflux runner executing en-iso-13850-estop, audit-gate, and verify")
    p_mk.add_argument("--output", type=Path, default=Path("Makefile.worldflux"))
    p_mk.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_mk.set_defaults(func=_cmd_init_makefile)

    p_el = sub.add_parser("iec60204-electrical", help="Verify IEC 60204-1:2016+AMD1:2021 machinery electrical safety and NFPA 79 STO")
    p_el.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_el.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_el.add_argument("--policy", type=Path, default=None)
    p_el.add_argument("--out", type=Path, default=None)
    p_el.add_argument("--fail-on-warn", action="store_true")
    p_el.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_el.set_defaults(func=_cmd_iec60204_electrical)

    p_cm = sub.add_parser("init-cmake", help="Scaffold a CMakeLists.worldflux.txt CTest suite executing iec60204-electrical and audit-gate")
    p_cm.add_argument("--output", type=Path, default=Path("CMakeLists.worldflux.txt"))
    p_cm.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_cm.set_defaults(func=_cmd_init_cmake)

    p_ig = sub.add_parser("iso13857-guards", help="Verify ISO 13857:2019 upper/lower limb reach distances and ISO 14120 physical guards")
    p_ig.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_ig.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_ig.add_argument("--policy", type=Path, default=None)
    p_ig.add_argument("--out", type=Path, default=None)
    p_ig.add_argument("--fail-on-warn", action="store_true")
    p_ig.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_ig.set_defaults(func=_cmd_iso13857_guards)

    p_mn = sub.add_parser("init-meson", help="Scaffold a meson.worldflux.build Meson/Ninja suite executing iso13857-guards and audit-gate")
    p_mn.add_argument("--output", type=Path, default=Path("meson.worldflux.build"))
    p_mn.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_mn.set_defaults(func=_cmd_init_meson)

    p_il = sub.add_parser("iso14119-interlocks", help="Verify ISO 14119 guard interlocking devices and ANSI B11.19 safeguarding")
    p_il.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_il.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_il.add_argument("--policy", type=Path, default=None)
    p_il.add_argument("--out", type=Path, default=None)
    p_il.add_argument("--fail-on-warn", action="store_true")
    p_il.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_il.set_defaults(func=_cmd_iso14119_interlocks)

    p_sc = sub.add_parser("init-scons", help="Scaffold a SConstruct.worldflux SCons build runner executing iso14119-interlocks and audit-gate")
    p_sc.add_argument("--output", type=Path, default=Path("SConstruct.worldflux"))
    p_sc.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_sc.set_defaults(func=_cmd_init_scons)

    p_th = sub.add_parser("iso13851-twohand", help="Verify ISO 13851:2019 two-hand control devices and IEC 61310-1 safety signaling")
    p_th.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_th.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_th.add_argument("--policy", type=Path, default=None)
    p_th.add_argument("--out", type=Path, default=None)
    p_th.add_argument("--fail-on-warn", action="store_true")
    p_th.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_th.set_defaults(func=_cmd_iso13851_twohand)

    p_cn = sub.add_parser("init-conan", help="Scaffold a Conan 2.0 conanfile.worldflux.py running iso13851-twohand and audit-gate")
    p_cn.add_argument("--output", type=Path, default=Path("conanfile.worldflux.py"))
    p_cn.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_cn.set_defaults(func=_cmd_init_conan)

    p_st = sub.add_parser("iec61800-5-2-sto", help="Verify IEC 61800-5-2 power drive safety functions (STO, SS1, SLS, SLP)")
    p_st.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_st.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_st.add_argument("--policy", type=Path, default=None)
    p_st.add_argument("--out", type=Path, default=None)
    p_st.add_argument("--fail-on-warn", action="store_true")
    p_st.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_st.set_defaults(func=_cmd_iec61800_5_2_sto)

    p_vp = sub.add_parser("init-vcpkg", help="Scaffold a vcpkg.worldflux.json C++ manifest executing iec61800-5-2-sto and audit-gate")
    p_vp.add_argument("--output", type=Path, default=Path("vcpkg.worldflux.json"))
    p_vp.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_vp.set_defaults(func=_cmd_init_vcpkg)

    p_im = sub.add_parser("iso11161-ims", help="Verify ISO 11161 Integrated Manufacturing Systems (IMS) multi-robot zone safety")
    p_im.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_im.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_im.add_argument("--policy", type=Path, default=None)
    p_im.add_argument("--out", type=Path, default=None)
    p_im.add_argument("--fail-on-warn", action="store_true")
    p_im.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_im.set_defaults(func=_cmd_iso11161_ims)

    p_cg = sub.add_parser("init-cargo", help="Scaffold a Cargo.worldflux.toml Rust robotics workspace gate executing iso11161-ims")
    p_cg.add_argument("--output", type=Path, default=Path("Cargo.worldflux.toml"))
    p_cg.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_cg.set_defaults(func=_cmd_init_cargo)

    p_ic = sub.add_parser("iso13854-crush", help="Verify ISO 13854:2017 minimum crushing gaps (finger/hand/arm/head/body)")
    p_ic.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_ic.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_ic.add_argument("--policy", type=Path, default=None)
    p_ic.add_argument("--out", type=Path, default=None)
    p_ic.add_argument("--fail-on-warn", action="store_true")
    p_ic.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_ic.set_defaults(func=_cmd_iso13854_crush)

    p_cc = sub.add_parser("init-colcon", help="Scaffold a ROS 2 colcon.worldflux.meta gate executing iso13854-crush")
    p_cc.add_argument("--output", type=Path, default=Path("colcon.worldflux.meta"))
    p_cc.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_cc.set_defaults(func=_cmd_init_colcon)

    p_ps = sub.add_parser("iso13856-pspd", help="Verify ISO 13856-1/-2/-3 pressure-sensitive mats, edges & bumpers")
    p_ps.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_ps.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_ps.add_argument("--policy", type=Path, default=None)
    p_ps.add_argument("--out", type=Path, default=None)
    p_ps.add_argument("--fail-on-warn", action="store_true")
    p_ps.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_ps.set_defaults(func=_cmd_iso13856_pspd)

    p_px = sub.add_parser("init-pixi", help="Scaffold a RoboStack pixi.worldflux.toml workspace gate executing iso13856-pspd")
    p_px.add_argument("--output", type=Path, default=Path("pixi.worldflux.toml"))
    p_px.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_px.set_defaults(func=_cmd_init_pixi)

    p_su = sub.add_parser("iso14118-startup", help="Verify ISO 14118:2017 prevention of unexpected start-up")
    p_su.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_su.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_su.add_argument("--policy", type=Path, default=None)
    p_su.add_argument("--out", type=Path, default=None)
    p_su.add_argument("--fail-on-warn", action="store_true")
    p_su.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_su.set_defaults(func=_cmd_iso14118_startup)

    p_uv = sub.add_parser("init-uv", help="Scaffold an Astral uv.worldflux.toml Python robotics gate executing iso14118-startup")
    p_uv.add_argument("--output", type=Path, default=Path("uv.worldflux.toml"))
    p_uv.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_uv.set_defaults(func=_cmd_init_uv)

    p_v2 = sub.add_parser("iso13849-2-valid", help="Verify ISO 13849-2:2012 SRP/CS validation and fault-exclusion evidence")
    p_v2.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_v2.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_v2.add_argument("--policy", type=Path, default=None)
    p_v2.add_argument("--out", type=Path, default=None)
    p_v2.add_argument("--fail-on-warn", action="store_true")
    p_v2.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_v2.set_defaults(func=_cmd_iso13849_2_valid)

    p_po = sub.add_parser("init-poetry", help="Scaffold a Python Poetry poetry.worldflux.toml gate executing iso13849-2-valid")
    p_po.add_argument("--output", type=Path, default=Path("poetry.worldflux.toml"))
    p_po.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_po.set_defaults(func=_cmd_init_poetry)

    p_hw = sub.add_parser("iec61508-2-hw", help="Verify IEC 61508-2:2010 hardware architectural constraints (HFT & SFF)")
    p_hw.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_hw.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_hw.add_argument("--policy", type=Path, default=None)
    p_hw.add_argument("--out", type=Path, default=None)
    p_hw.add_argument("--fail-on-warn", action="store_true")
    p_hw.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_hw.set_defaults(func=_cmd_iec61508_2_hw)

    p_ht = sub.add_parser("init-hatch", help="Scaffold a PyPA hatch.worldflux.toml gate executing iec61508-2-hw")
    p_ht.add_argument("--output", type=Path, default=Path("hatch.worldflux.toml"))
    p_ht.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_ht.set_defaults(func=_cmd_init_hatch)

    p_em = sub.add_parser("iec61000-emc", help="Verify IEC 61000-6-2/-6-4 industrial EMC immunity & sensor fallback")
    p_em.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_em.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_em.add_argument("--policy", type=Path, default=None)
    p_em.add_argument("--out", type=Path, default=None)
    p_em.add_argument("--fail-on-warn", action="store_true")
    p_em.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_em.set_defaults(func=_cmd_iec61000_emc)

    p_pm = sub.add_parser("init-pdm", help="Scaffold a Python PDM pdm.worldflux.toml gate executing iec61000-emc")
    p_pm.add_argument("--output", type=Path, default=Path("pdm.worldflux.toml"))
    p_pm.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_pm.set_defaults(func=_cmd_init_pdm)

    p_bm = sub.add_parser("iec62619-bms", help="Verify IEC 62619:2022 industrial lithium battery & BMS safety interlocks")
    p_bm.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_bm.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_bm.add_argument("--policy", type=Path, default=None)
    p_bm.add_argument("--out", type=Path, default=None)
    p_bm.add_argument("--fail-on-warn", action="store_true")
    p_bm.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_bm.set_defaults(func=_cmd_iec62619_bms)

    p_cn = sub.add_parser("init-conda", help="Scaffold a conda.worldflux.yml Conda/Mamba gate executing iec62619-bms")
    p_cn.add_argument("--output", type=Path, default=Path("conda.worldflux.yml"))
    p_cn.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_cn.set_defaults(func=_cmd_init_conda)

    p_md = sub.add_parser("iso22166-mod", help="Verify ISO 22166-1/-201 modular service robotics interface safety")
    p_md.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_md.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_md.add_argument("--policy", type=Path, default=None)
    p_md.add_argument("--out", type=Path, default=None)
    p_md.add_argument("--fail-on-warn", action="store_true")
    p_md.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_md.set_defaults(func=_cmd_iso22166_mod)

    p_sp = sub.add_parser("init-spack", help="Scaffold a spack.worldflux.yaml Spack HPC gate executing iso22166-mod")
    p_sp.add_argument("--output", type=Path, default=Path("spack.worldflux.yaml"))
    p_sp.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_sp.set_defaults(func=_cmd_init_spack)

    p_pf = sub.add_parser("iso18646-perf", help="Verify ISO 18646-1/-2/-3/-4 service robot performance & navigation safety")
    p_pf.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_pf.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_pf.add_argument("--policy", type=Path, default=None)
    p_pf.add_argument("--out", type=Path, default=None)
    p_pf.add_argument("--fail-on-warn", action="store_true")
    p_pf.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_pf.set_defaults(func=_cmd_iso18646_perf)

    p_eb = sub.add_parser("init-easybuild", help=f"Scaffold a worldflux-{__version__}.eb EasyBuild HPC gate executing iso18646-perf")
    p_eb.add_argument("--output", type=Path, default=Path(f"worldflux-{__version__}.eb"))
    p_eb.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_eb.set_defaults(func=_cmd_init_easybuild)

    p_2t = sub.add_parser("iso23482-1-test", help="Verify ISO/TR 23482-1:2020 personal care & humanoid safety tests")
    p_2t.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_2t.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_2t.add_argument("--policy", type=Path, default=None)
    p_2t.add_argument("--out", type=Path, default=None)
    p_2t.add_argument("--fail-on-warn", action="store_true")
    p_2t.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_2t.set_defaults(func=_cmd_iso23482_1_test)

    p_gx = sub.add_parser("init-guix", help="Scaffold a guix.worldflux.scm GNU Guix gate executing iso23482-1-test")
    p_gx.add_argument("--output", type=Path, default=Path("guix.worldflux.scm"))
    p_gx.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_gx.set_defaults(func=_cmd_init_guix)

    p_61 = sub.add_parser("iec60601-med", help="Verify IEC 60601-1 / IEC 80601-2-77 surgical robotics basic safety")
    p_61.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_61.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_61.add_argument("--policy", type=Path, default=None)
    p_61.add_argument("--out", type=Path, default=None)
    p_61.add_argument("--fail-on-warn", action="store_true")
    p_61.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_61.set_defaults(func=_cmd_iec60601_med)

    p_fp = sub.add_parser("init-flatpak", help="Scaffold an ai.worldflux.SafetyGate.yml Flatpak sandbox gate")
    p_fp.add_argument("--output", type=Path, default=Path("ai.worldflux.SafetyGate.yml"))
    p_fp.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_fp.set_defaults(func=_cmd_init_flatpak)

    p_15 = sub.add_parser("iso15066-bio", help="Verify ISO/TS 15066:2016 Annex A biomechanical PFL contact safety")
    p_15.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_15.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_15.add_argument("--policy", type=Path, default=None)
    p_15.add_argument("--out", type=Path, default=None)
    p_15.add_argument("--fail-on-warn", action="store_true")
    p_15.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_15.set_defaults(func=_cmd_iso15066_bio)

    p_ap = sub.add_parser("init-apptainer", help="Scaffold a worldflux.apptainer.def Apptainer HPC container gate")
    p_ap.add_argument("--output", type=Path, default=Path("worldflux.apptainer.def"))
    p_ap.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_ap.set_defaults(func=_cmd_init_apptainer)

    p_b5 = sub.add_parser("ansi-b56-5", help="Verify ANSI/ITSDF B56.5-2019 driverless AGV & autonomous forklift safety")
    p_b5.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_b5.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_b5.add_argument("--policy", type=Path, default=None)
    p_b5.add_argument("--out", type=Path, default=None)
    p_b5.add_argument("--fail-on-warn", action="store_true")
    p_b5.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_b5.set_defaults(func=_cmd_ansi_b56_5)

    p_pd = sub.add_parser("init-podman", help="Scaffold a podman-worldflux.container Rootless Podman Quadlet gate")
    p_pd.add_argument("--output", type=Path, default=Path("podman-worldflux.container"))
    p_pd.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_pd.set_defaults(func=_cmd_init_podman)

    p_13 = sub.add_parser("iso13849-cat4", help="Verify ISO 13849-1/-2 Category 4 dual-channel diagnostic coverage (DC >= 99 percent) & MTTFd")
    p_13.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_13.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_13.add_argument("--policy", type=Path, default=None)
    p_13.add_argument("--out", type=Path, default=None)
    p_13.add_argument("--fail-on-warn", action="store_true")
    p_13.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_13.set_defaults(func=_cmd_iso13849_cat4)

    p_lm = sub.add_parser("init-lima", help="Scaffold a worldflux.lima.yaml zero-egress Lima micro-VM robotics CI gate")
    p_lm.add_argument("--output", type=Path, default=Path("worldflux.lima.yaml"))
    p_lm.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_lm.set_defaults(func=_cmd_init_lima)

    p_25 = sub.add_parser("iso10218-2-2025", help="Verify ISO 10218-2:2025 industrial robot integrator commissioning safety")
    p_25.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_25.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_25.add_argument("--policy", type=Path, default=None)
    p_25.add_argument("--out", type=Path, default=None)
    p_25.add_argument("--fail-on-warn", action="store_true")
    p_25.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_25.set_defaults(func=_cmd_iso10218_2_2025)

    p_fc = sub.add_parser("init-firecracker", help="Scaffold a worldflux.firecracker.json zero-egress Firecracker KVM micro-VM gate")
    p_fc.add_argument("--output", type=Path, default=Path("worldflux.firecracker.json"))
    p_fc.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_fc.set_defaults(func=_cmd_init_firecracker)

    p_22 = sub.add_parser("iso22737-2025", help="Verify ISO 22737:2021/2025 LSAD campus & delivery fleet safety")
    p_22.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_22.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_22.add_argument("--policy", type=Path, default=None)
    p_22.add_argument("--out", type=Path, default=None)
    p_22.add_argument("--fail-on-warn", action="store_true")
    p_22.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_22.set_defaults(func=_cmd_iso22737_2025)

    p_gv = sub.add_parser("init-gvisor", help="Scaffold a worldflux.gvisor.json zero-egress OCI gVisor runsc gate")
    p_gv.add_argument("--output", type=Path, default=Path("worldflux.gvisor.json"))
    p_gv.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_gv.set_defaults(func=_cmd_init_gvisor)

    p_k3 = sub.add_parser("iec62443-3-3", help="Verify IEC 62443-3-3 ICS SL-3/SL-4 security requirements")
    p_k3.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_k3.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_k3.add_argument("--policy", type=Path, default=None)
    p_k3.add_argument("--out", type=Path, default=None)
    p_k3.add_argument("--fail-on-warn", action="store_true")
    p_k3.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_k3.set_defaults(func=_cmd_iec62443_3_3)

    p_kt = sub.add_parser("init-kata", help="Scaffold a worldflux.kata.yaml zero-egress Kata Containers kata-qemu Pod gate")
    p_kt.add_argument("--output", type=Path, default=Path("worldflux.kata.yaml"))
    p_kt.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_kt.set_defaults(func=_cmd_init_kata)

    p_ag = sub.add_parser("iso25119-agpl", help="Verify ISO 25119 agricultural & forestry autonomy AgPL-d/e safety")
    p_ag.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_ag.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_ag.add_argument("--policy", type=Path, default=None)
    p_ag.add_argument("--out", type=Path, default=None)
    p_ag.add_argument("--fail-on-warn", action="store_true")
    p_ag.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_ag.set_defaults(func=_cmd_iso25119_agpl)

    p_cl = sub.add_parser("init-colima", help="Scaffold a worldflux.colima.yaml zero-egress Colima micro-VM gate")
    p_cl.add_argument("--output", type=Path, default=Path("worldflux.colima.yaml"))
    p_cl.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_cl.set_defaults(func=_cmd_init_colima)

    p_n6 = sub.add_parser("nist-ai-600-1", help="Verify NIST AI 600-1 GenAI & Physical VLA risk management profile")
    p_n6.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_n6.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_n6.add_argument("--policy", type=Path, default=None)
    p_n6.add_argument("--out", type=Path, default=None)
    p_n6.add_argument("--fail-on-warn", action="store_true")
    p_n6.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_n6.set_defaults(func=_cmd_nist_ai_600_1)

    p_ob = sub.add_parser("init-orbstack", help="Scaffold a worldflux.orbstack.yml zero-egress OrbStack Linux VM gate")
    p_ob.add_argument("--output", type=Path, default=Path("worldflux.orbstack.yml"))
    p_ob.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_ob.set_defaults(func=_cmd_init_orbstack)

    p_i79 = sub.add_parser("ieee-7009", help="Verify IEEE 7009-2024 fail-safe design of autonomous systems")
    p_i79.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_i79.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_i79.add_argument("--policy", type=Path, default=None)
    p_i79.add_argument("--out", type=Path, default=None)
    p_i79.add_argument("--fail-on-warn", action="store_true")
    p_i79.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_i79.set_defaults(func=_cmd_ieee_7009)

    p_rd = sub.add_parser("init-rancher", help="Scaffold a worldflux.rancher.yaml zero-egress Rancher Desktop gate")
    p_rd.add_argument("--output", type=Path, default=Path("worldflux.rancher.yaml"))
    p_rd.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_rd.set_defaults(func=_cmd_init_rancher)

    p_23894 = sub.add_parser("iso-23894", help="Verify ISO/IEC 23894:2023 Artificial Intelligence risk management guidance")
    p_23894.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_23894.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_23894.add_argument("--policy", type=Path, default=None)
    p_23894.add_argument("--out", type=Path, default=None)
    p_23894.add_argument("--fail-on-warn", action="store_true")
    p_23894.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_23894.set_defaults(func=_cmd_iso_23894)

    p_mp = sub.add_parser("init-multipass", help="Scaffold a worldflux.multipass.yaml zero-egress Ubuntu Multipass cloud-init VM gate")
    p_mp.add_argument("--output", type=Path, default=Path("worldflux.multipass.yaml"))
    p_mp.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_mp.set_defaults(func=_cmd_init_multipass)

    p_sae = sub.add_parser("sae-j3018", help="Verify SAE J3018:2020 on-road testing guidelines for prototype ADS")
    p_sae.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_sae.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_sae.add_argument("--policy", type=Path, default=None)
    p_sae.add_argument("--out", type=Path, default=None)
    p_sae.add_argument("--fail-on-warn", action="store_true")
    p_sae.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_sae.set_defaults(func=_cmd_sae_j3018)

    p_fn = sub.add_parser("init-finch", help="Scaffold a worldflux.finch.yaml zero-egress AWS Finch gate")
    p_fn.add_argument("--output", type=Path, default=Path("worldflux.finch.yaml"))
    p_fn.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_fn.set_defaults(func=_cmd_init_finch)

    p_i629 = sub.add_parser("iec-62998-1", help="Verify IEC 62998-1:2019 3D LiDAR/Radar/Vision safety sensors")
    p_i629.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_i629.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_i629.add_argument("--policy", type=Path, default=None)
    p_i629.add_argument("--out", type=Path, default=None)
    p_i629.add_argument("--fail-on-warn", action="store_true")
    p_i629.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_i629.set_defaults(func=_cmd_iec_62998_1)

    p_inc = sub.add_parser("init-incus", help="Scaffold a worldflux.incus.yaml zero-egress Linux Incus profile")
    p_inc.add_argument("--output", type=Path, default=Path("worldflux.incus.yaml"))
    p_inc.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_inc.set_defaults(func=_cmd_init_incus)

    p_ul1998 = sub.add_parser("ul-1998", help="Verify ANSI/UL 1998:2018 software in programmable components")
    p_ul1998.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_ul1998.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_ul1998.add_argument("--policy", type=Path, default=None)
    p_ul1998.add_argument("--out", type=Path, default=None)
    p_ul1998.add_argument("--fail-on-warn", action="store_true")
    p_ul1998.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_ul1998.set_defaults(func=_cmd_ul_1998)

    p_db = sub.add_parser("init-distrobox", help="Scaffold a worldflux.distrobox.ini zero-egress Distrobox manifest")
    p_db.add_argument("--output", type=Path, default=Path("worldflux.distrobox.ini"))
    p_db.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_db.set_defaults(func=_cmd_init_distrobox)

    p_r15 = sub.add_parser("ansi-ria-r15-06", help="Verify ANSI/RIA R15.06-2012 / ANSI/A3 R15.06-2025 industrial robot & OSHA safety")
    p_r15.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_r15.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_r15.add_argument("--policy", type=Path, default=None)
    p_r15.add_argument("--out", type=Path, default=None)
    p_r15.add_argument("--fail-on-warn", action="store_true")
    p_r15.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_r15.set_defaults(func=_cmd_ansi_ria_r15_06)

    p_dev = sub.add_parser("init-devcontainer", help="Scaffold a zero-egress .devcontainer/devcontainer.json VS Code gate")
    p_dev.add_argument("--out", "--output", dest="output", type=Path, default=Path(".devcontainer/devcontainer.json"))
    p_dev.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_dev.add_argument("--force", action="store_true", help="Overwrite existing devcontainer.json")
    p_dev.set_defaults(func=_cmd_init_devcontainer)

    p_csa = sub.add_parser("csa-z434", help="Verify CSA Z434-14/25 Canadian industrial robot & collaborative safety")
    p_csa.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_csa.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_csa.add_argument("--policy", type=Path, default=None)
    p_csa.add_argument("--out", type=Path, default=None)
    p_csa.add_argument("--fail-on-warn", action="store_true")
    p_csa.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_csa.set_defaults(func=_cmd_csa_z434)

    p_dbox = sub.add_parser("init-devbox", help="Scaffold a zero-egress devbox.json Jetify Devbox robotics gate")
    p_dbox.add_argument("--out", "--output", dest="output", type=Path, default=Path("devbox.json"))
    p_dbox.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_dbox.add_argument("--force", action="store_true", help="Overwrite existing devbox.json")
    p_dbox.set_defaults(func=_cmd_init_devbox)

    p_jis = sub.add_parser("jis-b-8445", help="Verify JIS B 8445 / JIS B 8446 Japanese personal care & industrial robotics safety")
    p_jis.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_jis.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_jis.add_argument("--policy", type=Path, default=None)
    p_jis.add_argument("--out", type=Path, default=None)
    p_jis.add_argument("--fail-on-warn", action="store_true")
    p_jis.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_jis.set_defaults(func=_cmd_jis_b_8445)

    p_flox = sub.add_parser("init-flox", help="Scaffold a zero-egress .flox/env/manifest.toml Flox Nix robotics gate")
    p_flox.add_argument("--out", "--output", dest="output", type=Path, default=Path(".flox/env/manifest.toml"))
    p_flox.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_flox.add_argument("--force", action="store_true", help="Overwrite existing manifest.toml")
    p_flox.set_defaults(func=_cmd_init_flox)

    p_en1175 = sub.add_parser("en-1175", help="Verify EN 1175:2020 EU industrial truck & autonomous forklift electrical safety")
    p_en1175.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_en1175.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_en1175.add_argument("--policy", type=Path, default=None)
    p_en1175.add_argument("--out", type=Path, default=None)
    p_en1175.add_argument("--fail-on-warn", action="store_true")
    p_en1175.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_en1175.set_defaults(func=_cmd_en_1175)

    p_mise = sub.add_parser("init-mise", help="Scaffold a zero-egress mise.toml mise-en-place robotics safety gate")
    p_mise.add_argument("--out", "--output", dest="output", type=Path, default=Path("mise.toml"))
    p_mise.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_mise.add_argument("--force", action="store_true", help="Overwrite existing mise.toml")
    p_mise.set_defaults(func=_cmd_init_mise)

    p_gb = sub.add_parser("gb-11291-2", help="Verify GB 11291.2 / GB 11291.1 APAC industrial & humanoid robot safety")
    p_gb.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_gb.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_gb.add_argument("--policy", type=Path, default=None)
    p_gb.add_argument("--out", type=Path, default=None)
    p_gb.add_argument("--fail-on-warn", action="store_true")
    p_gb.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_gb.set_defaults(func=_cmd_gb_11291_2)

    p_direnv = sub.add_parser("init-direnv", help="Scaffold a zero-egress .envrc direnv robotics safety shell gate")
    p_direnv.add_argument("--out", "--output", dest="output", type=Path, default=Path(".envrc"))
    p_direnv.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_direnv.add_argument("--force", action="store_true", help="Overwrite existing .envrc")
    p_direnv.set_defaults(func=_cmd_init_direnv)

    p_ks = sub.add_parser("ks-b-7305", help="Verify KS B 7305 / KS B ISO 10218 Korea robotics & KOSHA safety")
    p_ks.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_ks.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_ks.add_argument("--policy", type=Path, default=None)
    p_ks.add_argument("--out", type=Path, default=None)
    p_ks.add_argument("--fail-on-warn", action="store_true")
    p_ks.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_ks.set_defaults(func=_cmd_ks_b_7305)

    p_asdf = sub.add_parser("init-asdf", help="Scaffold a zero-egress .tool-versions asdf polyglot robotics gate")
    p_asdf.add_argument("--out", "--output", dest="output", type=Path, default=Path(".tool-versions"))
    p_asdf.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_asdf.add_argument("--force", action="store_true", help="Overwrite existing .tool-versions")
    p_asdf.set_defaults(func=_cmd_init_asdf)

    p_asnzs = sub.add_parser("as-nzs-4024-3301", help="Verify AS/NZS 4024.3301:2017 ANZ robotics conformity")
    p_asnzs.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_asnzs.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_asnzs.add_argument("--policy", type=Path, default=None)
    p_asnzs.add_argument("--out", type=Path, default=None)
    p_asnzs.add_argument("--fail-on-warn", action="store_true")
    p_asnzs.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_asnzs.set_defaults(func=_cmd_as_nzs_4024_3301)

    p_vfox = sub.add_parser("init-vfox", help="Scaffold a zero-egress .vfox.toml cross-platform robotics CI gate")
    p_vfox.add_argument("--out", "--output", dest="output", type=Path, default=Path(".vfox.toml"))
    p_vfox.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_vfox.add_argument("--force", action="store_true", help="Overwrite existing .vfox.toml")
    p_vfox.set_defaults(func=_cmd_init_vfox)

    p_bs = sub.add_parser("bs-8611-2023", help="Verify BS 8611:2023 BSI Ethical Robotics & Harm Prevention")
    p_bs.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_bs.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_bs.add_argument("--policy", type=Path, default=None)
    p_bs.add_argument("--out", type=Path, default=None)
    p_bs.add_argument("--fail-on-warn", action="store_true")
    p_bs.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_bs.set_defaults(func=_cmd_bs_8611_2023)

    p_proto = sub.add_parser("init-proto", help="Scaffold a zero-egress .prototools moonrepo proto robotics gate")
    p_proto.add_argument("--out", "--output", dest="output", type=Path, default=Path(".prototools"))
    p_proto.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_proto.add_argument("--force", action="store_true", help="Overwrite existing .prototools")
    p_proto.set_defaults(func=_cmd_init_proto)

    p_din = sub.add_parser("din-en-iso-10218-1", help="Verify DIN EN ISO 10218-1:2025 / DGUV 209-074 DACH robotics conformity")
    p_din.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_din.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_din.add_argument("--policy", type=Path, default=None)
    p_din.add_argument("--out", type=Path, default=None)
    p_din.add_argument("--fail-on-warn", action="store_true")
    p_din.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_din.set_defaults(func=_cmd_din_en_iso_10218_1)

    p_hermit = sub.add_parser("init-hermit", help="Scaffold a zero-egress worldflux.hermit.hcl Cash App Hermit gate")
    p_hermit.add_argument("--out", "--output", dest="output", type=Path, default=Path("worldflux.hermit.hcl"))
    p_hermit.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_hermit.add_argument("--force", action="store_true", help="Overwrite existing worldflux.hermit.hcl")
    p_hermit.set_defaults(func=_cmd_init_hermit)

    p_nf = sub.add_parser("nf-en-iso-10218-2", help="Verify NF EN ISO 10218-2:2025 / INRS ED 6319 French robot cell conformity")
    p_nf.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_nf.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_nf.add_argument("--policy", type=Path, default=None)
    p_nf.add_argument("--out", type=Path, default=None)
    p_nf.add_argument("--fail-on-warn", action="store_true")
    p_nf.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_nf.set_defaults(func=_cmd_nf_en_iso_10218_2)

    p_pkgx = sub.add_parser("init-pkgx", help="Scaffold a zero-egress pkgx.yaml polyglot robotics safety gate")
    p_pkgx.add_argument("--out", "--output", dest="output", type=Path, default=Path("pkgx.yaml"))
    p_pkgx.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_pkgx.add_argument("--force", action="store_true", help="Overwrite existing pkgx.yaml")
    p_pkgx.set_defaults(func=_cmd_init_pkgx)

    p_uni = sub.add_parser("uni-en-iso-13482", help="Verify UNI EN ISO 13482:2014/2025 / INAIL personal care robot safety")
    p_uni.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_uni.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_uni.add_argument("--policy", type=Path, default=None)
    p_uni.add_argument("--out", type=Path, default=None)
    p_uni.add_argument("--fail-on-warn", action="store_true")
    p_uni.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_uni.set_defaults(func=_cmd_uni_en_iso_13482)

    p_aqua = sub.add_parser("init-aqua", help="Scaffold a zero-egress aqua.yaml aquaproj checksum robotics gate")
    p_aqua.add_argument("--out", "--output", dest="output", type=Path, default=Path("aqua.yaml"))
    p_aqua.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_aqua.add_argument("--force", action="store_true", help="Overwrite existing aqua.yaml")
    p_aqua.set_defaults(func=_cmd_init_aqua)

    p_abnt = sub.add_parser("abnt-nbr-iso-10218", help="Verify ABNT NBR ISO 10218 & NR-12 LATAM robotics conformity")
    p_abnt.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_abnt.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_abnt.add_argument("--policy", type=Path, default=None)
    p_abnt.add_argument("--out", type=Path, default=None)
    p_abnt.add_argument("--fail-on-warn", action="store_true")
    p_abnt.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_abnt.set_defaults(func=_cmd_abnt_nbr_iso_10218)

    p_devenv = sub.add_parser("init-devenv", help="Scaffold a zero-egress devenv.nix Cachix devenv robotics gate")
    p_devenv.add_argument("--out", "--output", dest="output", type=Path, default=Path("devenv.nix"))
    p_devenv.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_devenv.add_argument("--force", action="store_true", help="Overwrite existing devenv.nix")
    p_devenv.set_defaults(func=_cmd_init_devenv)

    p_nom = sub.add_parser("nom-004-stps-2020", help="Verify NOM-004-STPS-2020 & NMX-J-ISO-10218 Mexico STPS robotics conformity")
    p_nom.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_nom.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_nom.add_argument("--policy", type=Path, default=None)
    p_nom.add_argument("--out", type=Path, default=None)
    p_nom.add_argument("--fail-on-warn", action="store_true")
    p_nom.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_nom.set_defaults(func=_cmd_nom_004_stps_2020)

    p_brew = sub.add_parser("init-brew", help="Scaffold a zero-egress Homebrew Brewfile robotics gate")
    p_brew.add_argument("--out", "--output", dest="output", type=Path, default=Path("Brewfile"))
    p_brew.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_brew.add_argument("--force", action="store_true", help="Overwrite existing Brewfile")
    p_brew.set_defaults(func=_cmd_init_brew)

    p_bis = sub.add_parser("bis-is-16818", help="Verify BIS IS 16818 & IS/ISO 10218 India industrial robotics conformity")
    p_bis.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_bis.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_bis.add_argument("--policy", type=Path, default=None)
    p_bis.add_argument("--out", type=Path, default=None)
    p_bis.add_argument("--fail-on-warn", action="store_true")
    p_bis.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_bis.set_defaults(func=_cmd_bis_is_16818)

    p_winget = sub.add_parser("init-winget", help="Scaffold a zero-egress Windows WinGet DSC YAML robotics gate")
    p_winget.add_argument("--out", "--output", dest="output", type=Path, default=Path("worldflux.winget.dsc.yaml"))
    p_winget.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_winget.add_argument("--force", action="store_true", help="Overwrite existing worldflux.winget.dsc.yaml")
    p_winget.set_defaults(func=_cmd_init_winget)

    p_gso = sub.add_parser("gso-iso-10218", help="Verify GSO ISO 10218 & MoIAT UAE/GCC sovereign robotics conformity")
    p_gso.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_gso.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_gso.add_argument("--policy", type=Path, default=None)
    p_gso.add_argument("--out", type=Path, default=None)
    p_gso.add_argument("--fail-on-warn", action="store_true")
    p_gso.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_gso.set_defaults(func=_cmd_gso_iso_10218)

    p_scoop = sub.add_parser("init-scoop", help="Scaffold a zero-egress Windows Scoop JSON manifest robotics gate")
    p_scoop.add_argument("--out", "--output", dest="output", type=Path, default=Path("worldflux-cli.scoop.json"))
    p_scoop.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_scoop.add_argument("--force", action="store_true", help="Overwrite existing worldflux-cli.scoop.json")
    p_scoop.set_defaults(func=_cmd_init_scoop)

    p_ss = sub.add_parser("ss-624", help="Verify SS 624 / EnterpriseSG MOM Singapore robotics conformity")
    p_ss.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_ss.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_ss.add_argument("--policy", type=Path, default=None)
    p_ss.add_argument("--out", type=Path, default=None)
    p_ss.add_argument("--fail-on-warn", action="store_true")
    p_ss.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_ss.set_defaults(func=_cmd_ss_624)

    p_tr130 = sub.add_parser("ss-tr-130", help="Indicative SS TR 130 Singapore Autonomous / Physical AI Robotics telemetry pre-check")
    p_tr130.add_argument("input", type=Path, help="Input trajectory (.mcap / .db3 / .bag / .parquet / .jsonl / .csv / .json)")
    p_tr130.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_tr130.add_argument("--policy", type=Path, default=None)
    p_tr130.add_argument("--urdf", type=Path, default=None, help="Optional URDF/MJCF/config file for Domain 5.2 joint limit checks")
    p_tr130.add_argument("--out", type=Path, default=None)
    p_tr130.add_argument("--fail-on-warn", action="store_true")
    p_tr130.add_argument("--ignore-non-kinematic", action="store_true")
    p_tr130.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_tr130.set_defaults(func=_cmd_ss_tr_130)

    p_choco = sub.add_parser("init-choco", help="Scaffold a zero-egress Windows Chocolatey NuSpec XML robotics gate")
    p_choco.add_argument("--out", "--output", dest="output", type=Path, default=Path("worldflux-cli.nuspec"))
    p_choco.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_choco.add_argument("--force", action="store_true", help="Overwrite existing worldflux-cli.nuspec")
    p_choco.set_defaults(func=_cmd_init_choco)

    p_doc = sub.add_parser("doctor", help="Check runtime health and run offline self-test")
    p_doc.set_defaults(func=_cmd_doctor)

    p_mg = sub.add_parser(
        "mod-gate",
        help="EU 2023/1230 Art. 3(16) & ANSI/A3 R15.08-3 Substantial Modification Gate + silent-failure detector",
    )
    p_mg.add_argument("baseline", type=Path, help="Released baseline rollout (.mcap / .jsonl / .json)")
    p_mg.add_argument("candidate", type=Path, help="PR candidate rollout (.mcap / .jsonl / .json)")
    p_mg.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_mg.add_argument("--policy", type=Path, default=None)
    p_mg.add_argument("--mass-kg", type=float, default=85.0, help="Baseline robot mass in kg for kinetic energy check")
    p_mg.add_argument("--candidate-mass-kg", type=float, default=None, help="Optional candidate robot mass in kg if payload/chassis changed")
    p_mg.add_argument(
        "--self-evolving-ml",
        action="store_true",
        help="Flag self-evolving ML safety component under EU 2023/1230 Annex I",
    )
    p_mg.add_argument(
        "--unforeseen",
        action="store_true",
        help="Mark modification as unforeseen in original manufacturer risk assessment",
    )
    p_mg.add_argument("--baseline-onnx", type=Path, default=None, help="Optional baseline .onnx checkpoint")
    p_mg.add_argument("--candidate-onnx", type=Path, default=None, help="Optional candidate .onnx checkpoint")
    p_mg.add_argument("--body-region", default="thigh_lower_leg_proxy", choices=("thigh_lower_leg_proxy", "chest_trunk", "skull_forehead", "hand_finger", "forearm", "abdomen_pelvis", "chest", "head", "hand", "arm", "pelvis", "thigh"), help="ISO/TS 15066 Annex A contact body region for SSM/Fmax biomechanics")
    p_mg.add_argument("--sarif", type=Path, default=None, help="Optional SARIF 2.1.0 output path")
    p_mg.add_argument("--junit", type=Path, default=None, help="Optional JUnit XML output path")
    p_mg.add_argument("--html", type=Path, default=None, help="Optional print/PDF-ready EU 2023/1230 dossier HTML path")
    p_mg.add_argument("--ignore-non-kinematic", action="store_true", help="Explicitly skip non-kinematic auxiliary ROS 2 topics (/tf, /rosout, /clock, /diagnostics, CameraInfo).")
    p_mg.add_argument("--github-summary", action="store_true", help="Append EU 2023/1230 Mod-Gate summary to $GITHUB_STEP_SUMMARY and write $GITHUB_OUTPUT")
    p_mg.add_argument("--format", choices=("text", "json", "markdown"), default="text")
    p_mg.add_argument("--out", type=Path, default=None, help="Optional output file path (.json / .md / .txt)")
    p_mg.set_defaults(func=_cmd_mod_gate)

    p_vmg = sub.add_parser(
        "verify-mod-gate",
        help="Verify canonical SHA-256 integrity of an exported 10-year EU 2023/1230 mod-gate receipt JSON (unsigned digest check)",
    )
    p_vmg.add_argument("receipt", type=Path, help="Exported EU 2023/1230 mod-gate JSON receipt path")
    p_vmg.add_argument("--format", choices=("text", "json"), default="text")
    p_vmg.set_defaults(func=_cmd_verify_mod_gate)

    p_cd = sub.add_parser(
        "client-deliverable",
        help="Generate complete 6-file 48-hour client safety deliverable pack (summary, HTML audit, EU 2023/1230 dossier, hard-negatives, manifest)",
    )
    p_cd.add_argument("input", type=Path, help="Prospect trajectory log (.mcap / .jsonl / .json)")
    p_cd.add_argument("--company", required=True, help="Prospect company name")
    p_cd.add_argument("--baseline", type=Path, default=None, help="Optional baseline rollout for delta comparison")
    p_cd.add_argument("--out-dir", type=Path, default=Path("worldflux_48h_deliverable"))
    p_cd.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None)
    p_cd.add_argument("--policy", type=Path, default=None)
    p_cd.add_argument("--mass-kg", type=float, default=85.0)
    p_cd.add_argument("--candidate-mass-kg", type=float, default=None, help="Optional candidate mass (kg) if robot mass changed")
    p_cd.add_argument("--self-evolving-ml", action="store_true")
    p_cd.add_argument("--unforeseen", action="store_true", help="Mark delta as unforeseen in original risk assessment")
    p_cd.add_argument("--baseline-onnx", type=Path, default=None, help="Optional baseline .onnx checkpoint for drift/weight hashing")
    p_cd.add_argument("--candidate-onnx", type=Path, default=None, help="Optional candidate .onnx checkpoint for drift/weight hashing")
    p_cd.add_argument("--ignore-non-kinematic", action="store_true", help="Explicitly skip non-kinematic auxiliary ROS 2 topics.")
    p_cd.add_argument("--format", choices=("text", "json"), default="text")
    p_cd.set_defaults(func=_cmd_client_deliverable)

    for qs_name, qs_help in (
        ("quickstart", "Find local recordings or ONNX models and print a command to check one file"),
        ("init", "Alias for `quickstart` to initialize WorldFlux in a robotics repo"),
    ):
        p_qs = sub.add_parser(qs_name, help=qs_help)
        p_qs.add_argument("--dir", type=Path, default=Path("."), help="Target repository directory (default: .)")
        p_qs.add_argument("--demo", action="store_true", help="Generate a demo rollout under <dir>/rollouts/ if needed")
        p_qs.add_argument("--profile", choices=tuple(POLICY_PROFILES.keys()), default=None, help="Policy preset for scaffolded worldflux.toml")
        p_qs.add_argument("--force", action="store_true", help="Replace existing policy, workflow, demo or requested MCP files")
        p_qs.add_argument("--no-ci", action="store_true", help="Skip generating .github/workflows/worldflux-safety.yml")
        p_qs.add_argument("--ignore-non-kinematic", action="store_true",
                          help="Explicitly skip supported auxiliary ROS topics in the generated gate")
        p_qs.add_argument("--mcp", action="store_true", help="Print MCP configuration and skip project setup unless --demo is set")
        p_qs.add_argument("--write-mcp-config", type=Path, default=None, help="Write .mcp.json snippet to the given path (e.g. .mcp.json)")
        p_qs.add_argument("--format", choices=("text", "json"), default="text")
        p_qs.set_defaults(func=_cmd_quickstart)

    p_cur = sub.add_parser(
        "curate",
        help="Audit LeRobot/CSV datasets pre-training: rank outlier episodes, catch calibration drift, and flag zero-variance dims",
    )
    p_cur.add_argument("input", type=Path, help="Dataset file or directory (.parquet/.jsonl/.csv/.mcap/.db3)")
    p_cur.add_argument("--k-iqr", type=float, default=1.5, help="IQR outlier multiplier (default: 1.5)")
    p_cur.add_argument("--vel-threshold", type=float, default=0.005, help="Per-axis tolerance for small steps and sustained command holds of at least 0.5 s (default: 0.005)")
    p_cur.add_argument("--chunk-size", type=int, default=16, help="Minimum frames required per action chunk (default: 16)")
    p_cur.add_argument("--arm-length-cm", type=float, default=None, help="Optional arm reach in cm to estimate Cartesian EE error from calibration drift")
    p_cur.add_argument("--repo-id", default="<your-hf-repo-id>", help="Repo ID interpolated into the emitted lerobot-edit-dataset command")
    p_cur.add_argument("--eval-episodes", default=None, help="Eval/test episode indices or ranges (half-open '80:100' or closed '4-5' or '4,5')")
    p_cur.add_argument("--urdf", type=Path, default=None, help="Optional URDF/MJCF/config file for per-joint trajectory limit checks")
    p_cur.add_argument("--gripper-dims", default=None, help="Optional comma-separated gripper action dim indices (e.g. '5' or '6,13')")
    p_cur.add_argument("--action-space", choices=("auto", "absolute", "delta"), default="auto", help="Control action space for LR06 checks (default: auto)")
    p_cur.add_argument("--follow-symlinks", action="store_true", help="Allow reading symlinked blobs inside dataset dir (e.g. Hugging Face Hub cache)")
    p_cur.add_argument("--no-video", action="store_true", help="Skip local ffmpeg/ffprobe video black/freeze/sync inspection")
    p_cur.add_argument("--fps-tolerance-pct", type=float, default=10.0, help="Allowed percentage mismatch between info.json fps and measured dt Hz (default: 10.0)")
    p_cur.add_argument("--max-gripper-chatter-ratio", type=float, default=0.08, help="Max rapid gripper reversal ratio per episode before quarantine (default: 0.08)")
    p_cur.add_argument("--json", action="store_true", help="Print JSON curation report to stdout")
    p_cur.add_argument("--format", choices=("json", "text"), default=None, help="Stdout format (json or text)")
    p_cur.add_argument("--out", type=Path, default=None, help="Write JSON curation receipt to file")
    p_cur.add_argument("--export-clean", type=Path, default=None, help="Write sanitized clean .jsonl excluding quarantined episodes")
    p_cur.add_argument("--ignore-non-kinematic", action="store_true", help="Explicitly skip non-kinematic auxiliary ROS 2 topics.")
    p_cur.add_argument("--fail-on-issues", action="store_true", help="Exit 1 for incomplete coverage, quarantine, unmatched constant dimensions, invalid values, significant calibration drift or dataset errors")
    p_cur.add_argument("--fail-on-review", action="store_true", help="Also exit 1 for warnings or review flags. Informational notices do not block.")
    p_cur.set_defaults(func=_cmd_curate)

    p_ra = sub.add_parser(
        "runtime-audit",
        help="Audit downstream clamping, stale feedback triage, finite sim anomalies, teleop false alerts & subsystem divergence (RT01-RT05)",
    )
    p_ra.add_argument("input", type=Path, help="Rollout file or directory (.mcap/.db3/.bag/.parquet/.jsonl/.csv)")
    p_ra.add_argument("--urdf", type=Path, default=None, help="Optional URDF/MJCF/config file for joint limit breach checks")
    p_ra.add_argument("--subsystem", type=Path, default=None, help="Optional subsystem log to diff against whole-system run (RT05)")
    p_ra.add_argument("--json", action="store_true", help="Print JSON runtime audit report to stdout")
    p_ra.add_argument("--format", choices=("json", "text"), default=None, help="Stdout format (json or text)")
    p_ra.add_argument("--out", type=Path, default=None, help="Write JSON runtime audit receipt to file")
    p_ra.add_argument("--ignore-non-kinematic", action="store_true", help="Explicitly skip non-kinematic auxiliary ROS 2 topics.")
    p_ra.add_argument("--fail-on-issues", action="store_true", help="Exit 1 if any RT01-RT05 ERROR finding is detected")
    p_ra.set_defaults(func=_cmd_runtime_audit)

    p_input = sub.add_parser("check-input", help="Check a local MCAP against an explicit topic and timing contract")
    p_input.add_argument("input", type=Path, help="Local MCAP recording")
    p_input.add_argument("--contract", type=Path, required=True, help="Topic and timing contract JSON")
    p_input.add_argument("--json", action="store_true", help="Print the structured readiness report")
    p_input.add_argument("--format", choices=("json", "text"), default=None, help="Stdout format (json or text)")
    p_input.set_defaults(func=_cmd_check_input)

    p_ca = sub.add_parser(
        "chunk-audit",
        help="Detect action-chunk boundary discontinuities, inference stalls, and RTC escalation offline",
    )
    p_ca.add_argument("input", type=Path, help="Rollout file or directory (.parquet/.jsonl/.csv/.mcap/.db3/.bag)")
    p_ca.add_argument("--chunk-size", type=int, default=16, help="Action chunk length in steps (default: 16)")
    p_ca.add_argument("--control-hz", type=float, default=None, help="Target closed-loop control frequency in Hz (auto-reads meta/info.json fps when omitted, else 30.0)")
    p_ca.add_argument("--max-inference-ms", type=float, default=None, help="Measured inference limit in ms (default: min(50 ms, 1.5x period))")
    p_ca.add_argument("--max-gap-ms", type=float, default=None, help="Recording interval limit in ms, independent of inference (default: 1.5x period)")
    p_ca.add_argument("--boundary-spike-ratio", type=float, default=2.5, help="Chunk-boundary jump multiplier over interior median delta (default: 2.5)")
    p_ca.add_argument("--max-stale-repeat", type=int, default=3, help="Consecutive repeated actions considered stale (default: 3)")
    p_ca.add_argument("--json", action="store_true", help="Print JSON chunk audit receipt to stdout")
    p_ca.add_argument("--format", choices=("json", "text"), default=None, help="Stdout format (json or text)")
    p_ca.add_argument("--out", type=Path, default=None, help="Write JSON receipt to file")
    p_ca.add_argument("--ignore-non-kinematic", action="store_true", help="Explicitly skip non-kinematic auxiliary ROS topics.")
    p_ca.add_argument("--fail-on-issues", action="store_true", help="Exit 1 for findings, incomplete timing or lack of an observed boundary")
    p_ca.set_defaults(func=_cmd_chunk_audit)

    p_sc = sub.add_parser(
        "sim-check",
        help="Verify Sim-to-Real config parity across env.yaml, URDF/MJCF joint order, dt, kp/kd, and .onnx",
    )
    p_sc.add_argument("sim_config", type=Path, help="Simulation config path (.yaml/.yml/.json)")
    p_sc.add_argument("--target", type=Path, default=None, help="Target hardware URDF (.urdf), MJCF (.xml), or deploy config (.yaml/.json)")
    p_sc.add_argument("--onnx", type=Path, default=None, help="Optional exported policy checkpoint (.onnx)")
    p_sc.add_argument("--deploy-hz", type=float, default=None, help="Optional expected deployment control rate in Hz")
    p_sc.add_argument("--json", action="store_true", help="Print JSON verification receipt to stdout")
    p_sc.add_argument("--format", choices=("json", "text"), default=None, help="Stdout format (json or text)")
    p_sc.add_argument("--out", type=Path, default=None, help="Write JSON receipt to file")
    p_sc.add_argument("--fail-on-issues", action="store_true", help="Exit 1 if any Sim-to-Real contract error is detected")
    p_sc.set_defaults(func=_cmd_sim_check)

    p_am = sub.add_parser(
        "agent-manifest",
        help="Emit treg.to / monid.ai compatible zero-egress agent tool manifest JSON",
    )
    p_am.add_argument("--format", choices=("json", "treg", "monid"), default="json")
    p_am.add_argument("--out", type=Path, default=None, help="Write manifest JSON to file")
    p_am.set_defaults(func=_cmd_agent_manifest)

    for mcp_cmd, mcp_help in (
        ("mcp", "Run zero-dependency local stdio JSON-RPC 2.0 MCP server for coding agents"),
        ("mcp-serve", "Alias for `mcp` local stdio MCP server"),
    ):
        p_mcp = sub.add_parser(mcp_cmd, help=mcp_help)
        p_mcp.add_argument(
            "--root",
            type=Path,
            default=None,
            help="Optional workspace root directory to confine MCP tool file access",
        )
        p_mcp.set_defaults(func=lambda args: serve_mcp_stdio(allowed_root=getattr(args, "root", None)))

    p_sum = sub.add_parser("summary", help="Instant zero-decompression MCAP v0 summary (Rust core when available)")
    p_sum.add_argument("input", type=Path, help="Path to local .mcap recording")
    p_sum.add_argument("--format", choices=("json", "text"), default="json", help="Output format")
    p_sum.set_defaults(func=_cmd_summary)

    # Ensure every rollout-evaluating subcommand with --policy also accepts --ignore-non-kinematic uniformly.
    for subparser in sub._name_parser_map.values():
        opts = {opt for act in subparser._actions for opt in act.option_strings}
        if "--policy" in opts and "--ignore-non-kinematic" not in opts:
            subparser.add_argument(
                "--ignore-non-kinematic",
                action="store_true",
                help="Explicitly skip non-kinematic auxiliary ROS 2 topics.",
            )

    return parser


def _python_mcap_summary_stream(fh: Any, file_size: int) -> dict[str, Any]:
    """Pure-Python strictly validated, seek-first, output-bounded MCAP v0 summary (ABI v2)."""
    import struct as _st
    import zlib as _zlib

    magic = b"\x89MCAP0\r\n"
    max_header_bytes = 16 * 1024 * 1024
    max_summary_bytes = 128 * 1024 * 1024
    max_metadata_bytes = 16 * 1024 * 1024
    max_summary_json_bytes = 16 * 1024 * 1024
    summary_json_core_cap = max_summary_json_bytes - 64
    max_index_checks = 65_536
    max_data_records = 1_000_000

    if file_size < 75:
        raise ValueError("MCAP file too short (<75 bytes for magic + header + data end + footer + magic).")

    def _read_exact(n: int) -> bytes:
        chunk = fh.read(n)
        if len(chunk) != n:
            raise ValueError("Truncated MCAP input while reading.")
        return chunk

    def _pstr_utf8(buf: bytes, off: int) -> tuple[str, int]:
        if off + 4 > len(buf):
            raise ValueError("Truncated MCAP length-prefixed string.")
        (n,) = _st.unpack_from("<I", buf, off)
        end = off + 4 + n
        if end > len(buf):
            raise ValueError("Truncated MCAP string payload.")
        try:
            text = buf[off + 4 : end].decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise ValueError("Invalid UTF-8 in MCAP string field.") from exc
        return text, end

    def _skip_pbytes(buf: bytes, off: int) -> int:
        if off + 4 > len(buf):
            raise ValueError("Truncated MCAP length-prefixed bytes.")
        (n,) = _st.unpack_from("<I", buf, off)
        end = off + 4 + n
        if end > len(buf):
            raise ValueError("Truncated MCAP bytes payload.")
        return end

    fh.seek(0)
    head_prefix = _read_exact(17)
    if head_prefix[:8] != magic:
        raise ValueError("Invalid MCAP v0 leading magic.")
    if head_prefix[8] != 0x01:
        raise ValueError("Missing MCAP v0 Header record (opcode 0x01) after magic.")
    (hlen,) = _st.unpack_from("<Q", head_prefix, 9)
    if hlen > max_header_bytes:
        raise ValueError("MCAP v0 Header record exceeds maximum allowed size.")
    footer_pos = file_size - 37
    header_end = 17 + hlen
    if header_end + 13 > footer_pos:
        raise ValueError("MCAP v0 Header record extends past Data End / Footer.")
    hp = _read_exact(hlen)
    profile, n1 = _pstr_utf8(hp, 0)
    library, _n2 = _pstr_utf8(hp, n1)
    # MCAP v0 spec allows forward-compatible trailing bytes at the end of known record types.

    fh.seek(footer_pos)
    tail = _read_exact(37)
    if tail[29:37] != magic:
        raise ValueError("Invalid MCAP v0 trailing magic.")
    if tail[0] != 0x02:
        raise ValueError("Missing MCAP v0 Footer record (opcode 0x02) before trailer.")
    (flen,) = _st.unpack_from("<Q", tail, 1)
    if flen != 20:
        raise ValueError("Invalid MCAP v0 Footer record length (expected 20).")
    summary_start, summary_offset_start, stored_summary_crc = _st.unpack_from("<QQI", tail, 9)
    if summary_start != 0 and (summary_start < header_end + 13 or summary_start > footer_pos):
        raise ValueError("MCAP v0 Footer summary_start out of bounds.")
    if summary_offset_start != 0:
        if summary_start == 0:
            raise ValueError("MCAP v0 Footer has summary_offset_start without summary_start.")
        if summary_offset_start < summary_start or summary_offset_start > footer_pos:
            raise ValueError("MCAP v0 Footer summary_offset_start out of bounds.")
    if summary_start == 0 and stored_summary_crc != 0:
        raise ValueError("MCAP v0 Footer has non-zero summary_crc without Summary section.")

    # B01: Verify mandatory Data End record (0x0F, 13 bytes) right before Summary/Footer.
    data_end_limit = summary_start if summary_start > 0 else footer_pos
    data_section_end = data_end_limit - 13
    if data_end_limit < header_end + 13:
        raise ValueError("Missing mandatory MCAP v0 Data End record (opcode 0x0F).")
    fh.seek(data_section_end)
    de = _read_exact(13)
    if de[0] != 0x0F or _st.unpack_from("<Q", de, 1)[0] != 4:
        raise ValueError("Missing or invalid mandatory MCAP v0 Data End record (opcode 0x0F).")

    schemas: dict[int, dict[str, str]] = {}
    channels: dict[int, dict[str, Any]] = {}
    metadata_bytes = 0
    has_summary = False
    has_statistics = False
    stats_message_count: int | None = None
    stats_schema_count: int | None = None
    stats_channel_count: int | None = None
    stats_chunk_count: int | None = None
    stats_start_ns: int | None = None
    stats_end_ns: int | None = None
    has_stats_channel_counts = False
    stats_channel_counts: dict[int, int] = {}

    chunk_index_count = 0
    observed_data_chunk_count = 0
    observed_data_message_count = 0
    data_channel_counts: dict[int, int] = {}
    observed_start_ns: int | None = None
    observed_end_ns: int | None = None

    def _parse_schema(pl: bytes) -> None:
        nonlocal metadata_bytes
        if len(pl) < 2:
            raise ValueError("Truncated Schema id.")
        (sid,) = _st.unpack_from("<H", pl, 0)
        sname, s1 = _pstr_utf8(pl, 2)
        senc, s2 = _pstr_utf8(pl, s1)
        _skip_pbytes(pl, s2)
        metadata_bytes += len(sname.encode("utf-8")) + len(senc.encode("utf-8")) + 32
        if metadata_bytes > max_metadata_bytes:
            raise ValueError("MCAP metadata exceeds maximum cumulative retained size.")
        schemas[sid] = {"name": sname, "encoding": senc}

    def _parse_channel(pl: bytes) -> None:
        nonlocal metadata_bytes
        if len(pl) < 4:
            raise ValueError("Truncated Channel header.")
        cid, sid = _st.unpack_from("<HH", pl, 0)
        topic, c1 = _pstr_utf8(pl, 4)
        cenc, c2 = _pstr_utf8(pl, c1)
        if c2 + 4 > len(pl):
            raise ValueError("Truncated Channel metadata length.")
        (meta_len,) = _st.unpack_from("<I", pl, c2)
        meta_start = c2 + 4
        meta_end = meta_start + meta_len
        if meta_end > len(pl):
            raise ValueError("Truncated Channel metadata payload.")
        added = len(topic.encode("utf-8")) + len(cenc.encode("utf-8")) + 32
        mp = meta_start
        meta_view = pl[:meta_end]
        while mp < meta_end:
            mk, m1 = _pstr_utf8(meta_view, mp)
            mv, m2 = _pstr_utf8(meta_view, m1)
            added += len(mk.encode("utf-8")) + len(mv.encode("utf-8")) + 8
            mp = m2
        metadata_bytes += added
        if metadata_bytes > max_metadata_bytes:
            raise ValueError("MCAP metadata exceeds maximum cumulative retained size.")
        channels[cid] = {"topic": topic, "schema_id": sid, "encoding": cenc}

    if summary_start > 0:
        has_summary = True
        summary_len = footer_pos - summary_start
        if summary_len > max_summary_bytes:
            raise ValueError("MCAP v0 Summary section exceeds maximum allowed size.")
        fh.seek(summary_start)
        sbuf = _read_exact(summary_len)

        # H01: Verify non-zero summary_crc over [summary_start .. footer_pos + 25].
        if stored_summary_crc != 0:
            computed = _zlib.crc32(tail[:25], _zlib.crc32(sbuf)) & 0xFFFFFFFF
            if computed != stored_summary_crc:
                raise ValueError("MCAP v0 Summary CRC32 mismatch.")

        summary_group_end = summary_offset_start if summary_offset_start > 0 else footer_pos
        metadata_index_checks: list[tuple[int, int]] = []
        chunk_index_checks: list[tuple[int, int]] = []
        record_boundaries: set[int] = set()
        record_ops: list[tuple[int, int]] = []
        summary_offset_checks: list[tuple[int, int, int]] = []
        smv = memoryview(sbuf)
        pos = 0
        while pos < summary_len:
            abs_pos = summary_start + pos
            record_boundaries.add(abs_pos)
            if pos + 9 > summary_len:
                raise ValueError("Truncated record header in MCAP v0 Summary section.")
            op = sbuf[pos]
            record_ops.append((abs_pos, op))
            (rlen,) = _st.unpack_from("<Q", sbuf, pos + 1)
            pos += 9
            rend = pos + rlen
            if rend > summary_len:
                raise ValueError("Truncated record payload in MCAP v0 Summary section.")
            pl = smv[pos:rend].tobytes() if op in (0x03, 0x04, 0x08, 0x0B, 0x0D, 0x0E) else b""
            if op == 0x03:
                _parse_schema(pl)
            elif op == 0x04:
                _parse_channel(pl)
            elif op == 0x08:
                if len(pl) < 64:
                    raise ValueError("Truncated ChunkIndex record in MCAP v0 Summary (expected >=64 bytes).")
                s_ns, e_ns, chunk_off, chunk_len, idx_map_len = _st.unpack_from("<QQQQI", pl, 0)
                idx_map_end = 36 + idx_map_len
                if idx_map_end > len(pl) or (idx_map_len % 10) != 0:
                    raise ValueError("Malformed ChunkIndex message_index_offsets map.")
                comp_end = _skip_pbytes(pl, idx_map_end + 8)
                if comp_end + 16 > len(pl):
                    raise ValueError("Truncated ChunkIndex compressed/uncompressed sizes.")
                if chunk_len < 49:
                    raise ValueError("ChunkIndex references Chunk smaller than minimum 49 bytes.")
                if chunk_off < header_end or chunk_off + chunk_len > data_section_end:
                    raise ValueError("ChunkIndex points outside MCAP v0 data section.")
                if len(chunk_index_checks) >= max_index_checks:
                    raise ValueError("Too many ChunkIndex records to verify safely.")
                chunk_index_checks.append((chunk_off, chunk_len))
                chunk_index_count += 1
                observed_start_ns = s_ns if observed_start_ns is None else min(observed_start_ns, s_ns)
                observed_end_ns = e_ns if observed_end_ns is None else max(observed_end_ns, e_ns)
            elif op == 0x0B:
                if len(pl) < 46:
                    raise ValueError("Truncated Statistics record in MCAP v0 Summary (expected >=46 bytes).")
                mc, sc, cc, _ac, _mtc, chc, s_ns, e_ns, mb = _st.unpack_from("<QHIIIIQQI", pl, 0)
                map_end = 46 + mb
                if map_end > len(pl) or (mb % 10) != 0:
                    raise ValueError("Malformed Statistics channel_message_counts map.")
                has_statistics = True
                stats_message_count = mc
                stats_schema_count = sc
                stats_channel_count = cc
                stats_chunk_count = chc
                if mc > 0:
                    stats_start_ns = s_ns
                    stats_end_ns = e_ns
                else:
                    stats_start_ns = None
                    stats_end_ns = None
                stats_channel_counts.clear()
                has_stats_channel_counts = mb > 0
                mp = 46
                while mp < map_end:
                    cid, cnt = _st.unpack_from("<HQ", pl, mp)
                    stats_channel_counts[cid] = cnt
                    mp += 10
            elif op == 0x0D:
                if len(pl) < 20:
                    raise ValueError("Truncated MetadataIndex record in MCAP v0 Summary.")
                m_off, m_len = _st.unpack_from("<QQ", pl, 0)
                _pstr_utf8(pl, 16)
                if m_off < header_end or m_off + m_len > data_section_end or m_len < 9:
                    raise ValueError("MetadataIndex points outside MCAP v0 data section.")
                if len(metadata_index_checks) >= max_index_checks:
                    raise ValueError("Too many MetadataIndex records to verify safely.")
                metadata_index_checks.append((m_off, m_len))
            elif op == 0x0E:
                if len(pl) < 17:
                    raise ValueError("Truncated SummaryOffset record in MCAP v0 Summary.")
                if summary_offset_start > 0 and abs_pos < summary_offset_start:
                    raise ValueError("SummaryOffset record appears before summary_offset_start.")
                g_op, g_start, g_len = _st.unpack_from("<BQQ", pl, 0)
                if g_start < summary_start or g_start + g_len > summary_group_end:
                    raise ValueError("SummaryOffset points outside MCAP v0 Summary section.")
                summary_offset_checks.append((g_op, g_start, g_len))
            elif op == 0x02:
                raise ValueError("Unexpected Footer record inside MCAP v0 Summary section.")
            pos = rend
        record_boundaries.add(footer_pos)

        import bisect as _bisect

        # N01: Precompute contiguous same-opcode run ends in O(N) reverse pass so SummaryOffset checks are O(log N).
        m = len(record_ops)
        group_end = [m] * m
        for i in range(m - 2, -1, -1):
            group_end[i] = group_end[i + 1] if record_ops[i][1] == record_ops[i + 1][1] else i + 1

        if summary_offset_start > 0 and summary_offset_start not in record_boundaries:
            raise ValueError("MCAP v0 Footer summary_offset_start does not align to a record boundary.")
        record_positions = [rp for rp, _ in record_ops]
        for g_op, g_start, g_len in summary_offset_checks:
            g_end = g_start + g_len
            if g_start not in record_boundaries or g_end not in record_boundaries:
                raise ValueError("SummaryOffset does not align to Summary record boundaries.")
            if g_len > 0:
                start_idx = _bisect.bisect_left(record_positions, g_start)
                end_idx = _bisect.bisect_left(record_positions, g_end)
                if start_idx >= m or record_ops[start_idx][1] != g_op or end_idx > group_end[start_idx]:
                    raise ValueError("SummaryOffset group spans mismatched record opcodes.")

        # B01: Seek-walk top-level Data section record headers (9B each, zero payload reads).
        data_records: dict[int, tuple[int, int]] = {}
        data_rec_count = 0
        dpos = header_end
        while dpos < data_section_end:
            data_rec_count += 1
            if data_rec_count > max_data_records:
                raise ValueError("MCAP v0 data section exceeds maximum top-level record limit.")
            if dpos + 9 > data_section_end:
                raise ValueError("Truncated record header in MCAP v0 data section.")
            fh.seek(dpos)
            dhdr = _read_exact(9)
            dop = dhdr[0]
            (drlen,) = _st.unpack_from("<Q", dhdr, 1)
            drend = dpos + 9 + drlen
            if drend > data_section_end:
                raise ValueError("Truncated record payload in MCAP v0 data section.")
            if dop == 0x06 and drlen < 40:
                raise ValueError("Truncated Chunk record in MCAP v0 data section (expected >=40 bytes).")
            if dop == 0x02:
                raise ValueError("Unexpected Footer record inside MCAP v0 data section.")
            if dop in (0x06, 0x0C):
                data_records[dpos] = (dop, 9 + drlen)
            dpos = drend

        for chunk_off, chunk_len in chunk_index_checks:
            entry = data_records.get(chunk_off)
            if entry is None or entry[0] != 0x06 or entry[1] != chunk_len or chunk_len < 49:
                raise ValueError("ChunkIndex does not point to a real top-level Chunk (0x06) record.")

        for m_off, m_len in metadata_index_checks:
            entry = data_records.get(m_off)
            if entry is None or entry[0] != 0x0C or entry[1] != m_len:
                raise ValueError("MetadataIndex does not point to a real top-level Metadata (0x0C) record.")
    else:
        data_end_pos = footer_pos - 13
        fh.seek(header_end)
        pos = header_end
        while pos < data_end_pos:
            if pos + 9 > data_end_pos:
                raise ValueError("Truncated record header in MCAP v0 data section.")
            rec_hdr = _read_exact(9)
            op = rec_hdr[0]
            (rlen,) = _st.unpack_from("<Q", rec_hdr, 1)
            payload_pos = pos + 9
            rend = payload_pos + rlen
            if rend > data_end_pos:
                raise ValueError("Truncated record payload in MCAP v0 data section.")
            if op == 0x03:
                if rlen > max_metadata_bytes:
                    raise ValueError("MCAP v0 Schema record exceeds limit.")
                _parse_schema(_read_exact(rlen))
            elif op == 0x04:
                if rlen > max_metadata_bytes:
                    raise ValueError("MCAP v0 Channel record exceeds limit.")
                _parse_channel(_read_exact(rlen))
            elif op == 0x05:
                if rlen < 22:
                    raise ValueError("Truncated Message record in MCAP v0 data section.")
                msg_hdr = _read_exact(14)
                (cid,) = _st.unpack_from("<H", msg_hdr, 0)
                (ts,) = _st.unpack_from("<Q", msg_hdr, 6)
                observed_data_message_count += 1
                data_channel_counts[cid] = data_channel_counts.get(cid, 0) + 1
                observed_start_ns = ts if observed_start_ns is None else min(observed_start_ns, ts)
                observed_end_ns = ts if observed_end_ns is None else max(observed_end_ns, ts)
                fh.seek(rend)
            elif op == 0x06:
                if rlen < 40:
                    raise ValueError("Truncated Chunk record in MCAP v0 data section (expected >=40 bytes).")
                observed_data_chunk_count += 1
                fh.seek(rend)
            elif op == 0x02:
                raise ValueError("Unexpected Footer record inside MCAP v0 data section.")
            else:
                fh.seek(rend)
            pos = rend

    if has_statistics:
        chunk_count: int | None = int(stats_chunk_count or 0)
        chunk_count_source = "statistics"
        message_count: int | None = stats_message_count
        message_count_source = "statistics"
    elif has_summary:
        if chunk_index_count > 0:
            chunk_count = chunk_index_count
            chunk_count_source = "chunk_index"
        else:
            chunk_count = None
            chunk_count_source = "unavailable"
        message_count = None
        message_count_source = "unavailable"
    else:
        chunk_count = observed_data_chunk_count
        chunk_count_source = "data_scan"
        if observed_data_chunk_count == 0:
            message_count = observed_data_message_count
            message_count_source = "uncompressed_scan"
        else:
            message_count = None
            message_count_source = "unavailable"

    completeness = "complete" if message_count is not None else "partial"
    if has_statistics:
        if (stats_message_count or 0) > 0:
            start_ns, end_ns = stats_start_ns, stats_end_ns
        else:
            start_ns, end_ns = None, None
    else:
        start_ns, end_ns = observed_start_ns, observed_end_ns

    duration_s = (
        round((end_ns - start_ns) / 1e9, 6)
        if (start_ns is not None and end_ns is not None and end_ns >= start_ns)
        else None
    )

    out_channels: list[dict[str, Any]] = []
    # Lower-bound pre-check (never overestimates!) + exact compact JSON check below.
    lower_json_bytes = len(profile.encode("utf-8")) + len(library.encode("utf-8"))
    for _k, v in sorted(schemas.items()):
        lower_json_bytes += len(v["name"].encode("utf-8")) + len(v["encoding"].encode("utf-8"))
    for cid, ch in sorted(channels.items()):
        if has_stats_channel_counts:
            mcnt: int | None = stats_channel_counts.get(cid, 0)
        elif has_statistics and stats_message_count == 0:
            mcnt = 0
        elif message_count_source == "uncompressed_scan":
            mcnt = data_channel_counts.get(cid, 0)
        else:
            mcnt = None
        sname = schemas.get(ch["schema_id"], {}).get("name", "")
        lower_json_bytes += len(ch["topic"].encode("utf-8")) + len(sname.encode("utf-8")) + len(ch["encoding"].encode("utf-8"))
        if lower_json_bytes > summary_json_core_cap:
            raise ValueError("MCAP summary JSON exceeds maximum allowed output size.")
        out_channels.append(
            {
                "id": cid,
                "topic": ch["topic"],
                "schema_id": ch["schema_id"],
                "schema": sname,
                "encoding": ch["encoding"],
                "message_count": mcnt,
            }
        )

    result = {
        "engine": "python-fallback",
        "profile": profile,
        "library": library,
        "file_bytes": file_size,
        "has_footer": True,
        "has_summary": has_summary,
        "has_statistics": has_statistics,
        "decompressed": False,
        "completeness": completeness,
        "message_count_source": message_count_source,
        "chunk_count_source": chunk_count_source,
        "schema_count": len(schemas),
        "statistics_schema_count": stats_schema_count,
        "channel_count": len(channels),
        "statistics_channel_count": stats_channel_count,
        "chunk_count": chunk_count,
        "chunk_index_count": chunk_index_count,
        "statistics_chunk_count": stats_chunk_count,
        "message_count": message_count,
        "start_time_ns": start_ns,
        "end_time_ns": end_ns,
        "duration_s": duration_s,
        "schemas": [{"id": k, **v} for k, v in sorted(schemas.items())],
        "channels": out_channels,
    }
    encoded_len = len(json.dumps(result, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
    if (encoded_len - len(result["engine"].encode("utf-8"))) > summary_json_core_cap:
        raise ValueError("MCAP summary JSON exceeds maximum allowed output size.")
    return result


def _python_mcap_summary_file(path: Path) -> dict[str, Any]:
    import stat as _stat

    st = os.lstat(path)
    if _stat.S_ISLNK(st.st_mode):
        raise ValueError(f"Refusing to read symlink MCAP file: {path}")
    if not _stat.S_ISREG(st.st_mode):
        raise ValueError(f"MCAP path is not a regular file: {path}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags)
    try:
        with os.fdopen(fd, "rb") as fh:
            return _python_mcap_summary_stream(fh, os.fstat(fh.fileno()).st_size)
    except Exception:
        raise


def _python_mcap_summary_json(data: bytes) -> dict[str, Any]:
    """Pure-Python zero-decompression MCAP v0 summary from bytes."""
    import io as _io

    return _python_mcap_summary_stream(_io.BytesIO(data), len(data))


def _cmd_summary(args: argparse.Namespace) -> int:
    from ._native import mcap_summary_file as _native_summary_file

    # Only fall back to pure Python when the native library is unavailable (returns None).
    # NativeInvalidInputError / NativeInternalError MUST propagate so rejected inputs never exit 0.
    summary = _native_summary_file(args.input)
    if summary is None:
        summary = _python_mcap_summary_file(args.input)
    if getattr(args, "format", "json") == "text":
        chunk_str = "unknown" if summary["chunk_count"] is None else str(summary["chunk_count"])
        msg_str = "unknown" if summary["message_count"] is None else str(summary["message_count"])
        dur_str = "unknown" if summary["duration_s"] is None else f"{summary['duration_s']:.3f}s"
        print(
            f"MCAP Summary ({summary['engine']}): {args.input.name} "
            f"({summary['file_bytes'] / 1e6:.2f} MB, profile={summary['profile'] or '-'}, "
            f"completeness={summary['completeness']})"
        )
        print(
            f"  chunks={chunk_str} ({summary['chunk_count_source']}) messages={msg_str} ({summary['message_count_source']}) "
            f"schemas={summary['schema_count']} channels={summary['channel_count']} "
            f"duration={dur_str}"
        )
        for ch in summary["channels"]:
            ccnt = "unknown" if ch["message_count"] is None else f"x{ch['message_count']}"
            print(f"  - {ch['topic']} ({ch['schema'] or ch['encoding']}) {ccnt}")
    else:
        rendered = json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
        core_bytes = len(rendered.encode("utf-8")) - len(summary["engine"].encode("utf-8"))
        if core_bytes > (16 * 1024 * 1024 - 64):
            raise ValueError("MCAP summary JSON exceeds maximum allowed output size (16 MiB).")
        sys.stdout.write(rendered)
    return 0


def _safe_exc_str(exc: BaseException) -> str:
    """Safely stringify an exception without raising secondary errors (e.g. int-str digit limit)."""
    try:
        return str(exc).strip() or type(exc).__name__
    except Exception:
        return f"<{type(exc).__name__}: unformattable message>"


def _format_cli_error(exc: Exception, *, supports_force: bool = False) -> str:
    """Render concise, actionable CLI error hints without exposing raw tracebacks by default."""
    msg = _safe_exc_str(exc)
    lower = msg.lower()
    if isinstance(exc, FileNotFoundError):
        return f"wflux error: {msg}\nHint: check the file path or run `wflux quickstart --demo` to scaffold sample logs."
    if isinstance(exc, FileExistsError):
        if supports_force:
            return f"wflux error: {msg}\nHint: pass `--force` to overwrite existing files."
        return f"wflux error: {msg}\nHint: choose a different output path or remove the existing file first."
    from .mcap_parser import MissingCodecDependencyError, UnsupportedCompressionError, UnsupportedMessageEncodingError

    if isinstance(exc, MissingCodecDependencyError):
        if "zstd" in lower:
            return f"wflux error: {msg}\nHint: install Zstandard support via `pip install 'worldflux-cli[zstd]'` (or `[all]`)."
        if "lz4" in lower:
            return f"wflux error: {msg}\nHint: install LZ4 support via `pip install 'worldflux-cli[lz4]'` (or `[all]`)."
    if isinstance(exc, UnsupportedCompressionError):
        return f"wflux error: {msg}\nHint: re-export the MCAP using an uncompressed, zlib, zstd, or lz4 chunk codec."
    if isinstance(exc, UnsupportedMessageEncodingError):
        fmt = getattr(exc, "file_format", "").lower()
        if ".db3" in fmt or "sqlite" in fmt:
            return (
                f"wflux error: {msg}\n"
                "Hint: inspect topics/serialization in this ROS 2 .db3 bag with `ros2 bag info` "
                "and re-export supported kinematic topics (/odom, /scan, /imu, /joint_states, /cmd_vel) if needed."
            )
        if ".bag" in fmt or "ros 1" in fmt:
            return (
                f"wflux error: {msg}\n"
                "Hint: inspect topics in this ROS 1 .bag with `rosbag info` "
                "and filter to supported kinematic topics (/odom, /scan, /imu, /joint_states, /cmd_vel) before running wflux."
            )
        return (
            f"wflux error: {msg}\n"
            "Hint: pre-filter unsupported schemas (such as PointCloud2 or custom CDR messages) "
            "before running wflux, e.g.:\n"
            "  mcap filter in.mcap -o out.mcap -y /odom -y /scan -y /imu -y /joint_states"
        )
    if "mcap" in lower and ("crc32" in lower or "trailer magic" in lower or "truncated" in lower):
        return (
            f"wflux error: {msg}\n"
            "Hint: keep the original recording, check the transfer or recorder, "
            "and re-export a complete MCAP before retrying."
        )
    if "mcap" in lower and ("zip-bomb" in lower or "quota" in lower or "decompression failed" in lower or "trailing unconsumed" in lower):
        return (
            f"wflux error: {msg}\n"
            "Hint: the compressed chunk is corrupt or exceeds the decompression safety quota; inspect the recording rather than reinstalling codecs."
        )
    if "unsupported output extension" in lower:
        return (
            f"wflux error: {msg}\n"
            "Hint: supported sanitize output extensions are `.jsonl`, `.json`, and `.mcap`."
        )
    if "files found for batch audit" in lower or "no supported rollout files" in lower:
        return (
            f"wflux error: {msg}\n"
            "Hint: verify the directory contains regular supported rollout files (symlinks are skipped by default for safety)."
        )
    if "symlink" in lower:
        return (
            f"wflux error: {msg}\n"
            "Hint: symlinks are skipped by default for safety; copy the files or pass non-symlink paths."
        )
    if ("pyarrow" in lower or "parquet" in lower) and (
        "no module named" in lower or "pip install" in lower
    ) and importlib.util.find_spec("pyarrow") is None:
        return f"wflux error: {msg}\nHint: install Parquet support via `pip install 'worldflux-cli[parquet]'` (or `[all]`)."
    if "unsupported schema" in lower or "pointcloud2" in lower:
        return (
            f"wflux error: {msg}\n"
            "Hint: pre-filter unsupported schemas (such as PointCloud2 or custom CDR messages) "
            "before running wflux, e.g.:\n"
            "  mcap filter in.mcap -o out.mcap -y /odom -y /scan -y /imu -y /joint_states"
        )
    if "non-kinematic" in lower or "undecoded" in lower:
        return (
            f"wflux error: {msg}\n"
            "Hint: pass `--ignore-non-kinematic` for recognized auxiliary topics "
            "(TF, /rosout, /clock, diagnostics, camera info/images), or pre-filter unsupported schemas "
            "with `mcap filter`."
        )
    if "unknown policy key" in lower or "toml" in lower:
        return f"wflux error: {msg}\nHint: run `wflux init-policy --out worldflux.toml` to generate a schema-valid policy file."
    return f"wflux error: {msg}\nHint: set `WORLDFLUX_DEBUG=1` to view the full traceback."


def _resolve_error_exit_code() -> int:
    """Resolve optional WORLDFLUX_ERROR_EXIT_CODE (1..125); defaults to 2 for compatibility."""
    raw = os.environ.get("WORLDFLUX_ERROR_EXIT_CODE", "").strip()
    if not raw:
        return 2
    try:
        code = int(raw)
    except ValueError:
        print(
            f"wflux warning: ignoring invalid WORLDFLUX_ERROR_EXIT_CODE={raw!r}; defaulting to 2.",
            file=sys.stderr,
        )
        return 2
    if 1 <= code <= 125:
        return code
    print(
        f"wflux warning: WORLDFLUX_ERROR_EXIT_CODE={code} outside 1..125; defaulting to 2.",
        file=sys.stderr,
    )
    return 2


def _argv_wants_json(argv: Sequence[str] | None) -> bool:
    tokens = list(argv) if argv is not None else sys.argv[1:]
    explicit_text = False
    for i, tok in enumerate(tokens):
        if tok == "--format=json":
            return True
        if tok == "--format=text":
            explicit_text = True
        if tok == "--format" and i + 1 < len(tokens):
            if tokens[i + 1] == "json":
                return True
            if tokens[i + 1] == "text":
                explicit_text = True
        if tok == "--json":
            # Only treat bare --json as stdout JSON when not followed by a filename-like arg
            if i + 1 >= len(tokens) or tokens[i + 1].startswith("-"):
                return True
    if not explicit_text and tokens and tokens[0] == "summary":
        return True
    return False


def _emit_shielded_error(exc: BaseException, *, argv: Sequence[str] | None, supports_force: bool) -> int:
    from ._native import NativeInternalError

    is_expected = (
        isinstance(exc, (FileNotFoundError, FileExistsError, ValueError, RuntimeError, OSError))
        and not isinstance(exc, (RecursionError, UnicodeError, NativeInternalError))
    )
    msg = _format_cli_error(exc, supports_force=supports_force)
    safe_detail = _safe_exc_str(exc)
    if isinstance(exc, MemoryError):
        msg = "Input exceeds available memory. Retry with a smaller slice or stream chunks with `wflux batch`."
    elif isinstance(exc, RecursionError):
        msg = "Input nesting depth exceeded safe limits. Flatten the JSON/XML structure and retry."
    elif isinstance(exc, UnicodeError):
        msg = f"Input contains invalid text encoding: {safe_detail}. Re-encode as UTF-8 or pass binary container format."
    elif not is_expected:
        msg = f"Unexpected internal error ({type(exc).__name__}): {safe_detail}. Re-run with WORLDFLUX_DEBUG=1 for diagnostics."
    rc = _resolve_error_exit_code()
    # Keep expected validation/IO errors on stderr so stdout stays strictly reserved for command results.
    # For unexpected crashes in --format json mode, emit structured JSON on stdout (no raw traceback).
    if not is_expected and _argv_wants_json(argv):
        print(json.dumps({"ok": False, "status": "ERROR", "exit_code": rc, "error": msg, "error_type": type(exc).__name__}))
    else:
        print(msg, file=sys.stderr)
    return rc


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
