"""Argparse subcommand parser builder extracted from `cli.py`."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any


def _positive_finite(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("expected a positive finite number")
    return number


def build_parser_from_cli(cli_mod: Any) -> argparse.ArgumentParser:
    """Build argument parser for `wflux` / `worldflux` / `worldflux-cli`."""
    parser = argparse.ArgumentParser(
        prog="wflux",
        description="Zero-dependency WF-12 (P01-P12) safety auditor for ROS 2 .mcap, LeRobot .parquet/.jsonl, and .onnx checkpoints.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {cli_mod.__version__}")
    sub = parser.add_subparsers(dest="command", required=True, metavar="<command>")
    _raw_add_parser = sub.add_parser

    def _scoped_add_parser(name: str, **kwargs: Any) -> argparse.ArgumentParser:
        if name not in cli_mod._CORE_VISIBLE_COMMANDS:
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
            help=f"Comma-separated counterfactual hazard(s): {', '.join(cli_mod.PERTURBATIONS)}",
        )
        p_audit.add_argument(
            "--scenarios",
            action="append",
            default=None,
            help="Alias for --perturb",
        )
        p_audit.add_argument(
            "--profile",
            choices=tuple(cli_mod.POLICY_PROFILES.keys()),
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
        p_audit.set_defaults(func=cli_mod._cmd_audit)

    p_onnx = sub.add_parser("inspect-onnx", help="Inspect an .onnx checkpoint zero-upload via pure Python protobuf decoder")
    p_onnx.add_argument("input", type=Path, help="Path to .onnx model file")
    p_onnx.add_argument("--format", choices=("json", "text"), default="json", help="Stdout format (json or text)")
    p_onnx.add_argument("--json", type=Path, default=None, help="Optional JSON receipt output path")
    p_onnx.add_argument("--fail-on", choices=("none", "nan-weights", "any-issue"), default="none", help="Exit 2 for nonfinite values or incomplete tensor inspection. any-issue also blocks verified external data.")
    p_onnx.set_defaults(func=cli_mod._cmd_inspect_onnx)

    p_diff = sub.add_parser("diff", help="Compare Baseline vs Candidate rollouts/MCAPs to catch PR safety regressions")
    p_diff.add_argument("baseline", type=Path, help="Baseline rollout (.mcap/.jsonl/.json)")
    p_diff.add_argument("candidate", type=Path, help="Candidate PR rollout (.mcap/.jsonl/.json)")
    p_diff.add_argument(
        "--input-contract", type=Path, default=None,
        help="Check both MCAPs against the same local contract before accepting a diff (strict by default)",
    )
    p_diff.add_argument("--perturb", action="append", default=None, help=f"Comma-separated counterfactual hazard(s): {', '.join(cli_mod.PERTURBATIONS)}")
    p_diff.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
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
        default=None,
        help="Exit 2 on regression, or 3 on INCOMPARABLE with regression-or-incomparable (default with --input-contract, otherwise none)",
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
    p_diff.set_defaults(func=cli_mod._cmd_diff)

    p_batch = sub.add_parser("batch", help="Audit a fleet directory or multiple .mcap/.jsonl files in one sweep")
    p_batch.add_argument("inputs", nargs="+", type=Path, help="Directories or rollout files (.mcap/.jsonl/.json)")
    p_batch.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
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
    p_batch.set_defaults(func=cli_mod._cmd_batch)

    p_sample = sub.add_parser("sample", help="Write a calibrated .jsonl or binary .mcap rollout for testing")
    p_sample.add_argument("--preset", choices=cli_mod.ALL_PRESET_NAMES, default="sunset-glare")
    p_sample.add_argument("--out", type=Path, default=None, help="Destination file path")
    p_sample.set_defaults(func=cli_mod._cmd_sample)

    p_init = sub.add_parser("init-action", help="Create a pull request workflow comparing two recordings")
    p_init.add_argument("--output", type=Path, default=Path(".github/workflows/worldflux-safety.yml"))
    p_init.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_init.add_argument("--baseline", default="rollouts/main_baseline.mcap", help="Recording on the protected base ref")
    p_init.add_argument("--candidate", default="rollouts/pr_candidate.mcap", help="Recording in the PR checkout")
    p_init.add_argument("--fail-on", choices=("none", "regression", "regression-or-incomparable"),
                        default="regression-or-incomparable", help="Use none for advisory findings only")
    p_init.add_argument("--publish-sarif", action="store_true",
                        help="Allow uploading results to GitHub code scanning on same-repository pull requests")
    p_init.add_argument("--force", action="store_true", help="Replace an existing workflow at --output")
    p_init.add_argument("--ignore-non-kinematic", action="store_true", help="Include ignore-non-kinematic: 'true' for ROS 2 auxiliary topics.")
    p_init.set_defaults(func=cli_mod._cmd_init_action)

    p_gl = sub.add_parser("init-gitlab", help="Create a ready-to-run .gitlab-ci.yml compliance bundle gate")
    p_gl.add_argument("--output", type=Path, default=Path(".gitlab-ci.yml"))
    p_gl.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_gl.add_argument("--ignore-non-kinematic", action="store_true", help="Include --ignore-non-kinematic in the generated compliance-pack command.")
    p_gl.set_defaults(func=cli_mod._cmd_init_gitlab)

    p_exp = sub.add_parser("explain", help="Inspect P01-P12 safety gate thresholds, regulatory standards, and fixes")
    p_exp.add_argument("code", nargs="?", default=None, help="Optional axiom code (e.g. P01..P12); omit to list all 12")
    p_exp.add_argument("--format", choices=("json", "text"), default="json")
    p_exp.set_defaults(func=cli_mod._cmd_explain)

    p_csv = sub.add_parser("export-csv", help="Export fleet P01-P12 audit summary matrix to RFC-4180 CSV")
    p_csv.add_argument("inputs", nargs="+", type=Path, help="Directories or rollout files (.mcap/.jsonl/.json)")
    p_csv.add_argument("--out", type=Path, default=Path("worldflux_fleet_summary.csv"), help="Destination CSV path")
    p_csv.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_csv.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_csv.add_argument("--ignore-non-kinematic", action="store_true", help="Explicitly skip non-kinematic auxiliary ROS 2 topics.")
    p_csv.add_argument("--format", choices=("json", "text"), default="json")
    p_csv.set_defaults(func=cli_mod._cmd_export_csv)

    p_init_pol = sub.add_parser("init-policy", help="Generate a customizable worldflux.toml safety threshold file")
    p_init_pol.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_init_pol.add_argument("--out", type=Path, default=Path("worldflux.toml"))
    p_init_pol.set_defaults(func=cli_mod._cmd_init_policy)

    p_san = sub.add_parser("sanitize", help="Filter recognized sensitive fields in local .mcap/.jsonl/.json exports")
    p_san.add_argument("input", type=Path, help="Source .mcap, .parquet, .jsonl, or .json log")
    p_san.add_argument("--out", type=Path, required=True, help="Clean sanitized destination path (.mcap/.jsonl/.json)")
    p_san.add_argument("--strict-allowlist", action="store_true",
                       help="Keep only known numeric, boolean and vector telemetry paths, excluding text and receipt paths")
    p_san.add_argument("--ignore-non-kinematic", action="store_true",
                       help="Skip recognized auxiliary non-kinematic ROS topics (e.g., /tf, /rosout, /parameter_events)")
    p_san.add_argument("--format", choices=("json", "text"), default="json")
    p_san.set_defaults(func=cli_mod._cmd_sanitize)

    p_watch = sub.add_parser("watch", help="Watch a fleet log spool directory for new/updated .mcap/.parquet/.jsonl rollouts")
    p_watch.add_argument("directory", type=Path, help="Fleet log spool directory to monitor")
    p_watch.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_watch.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_watch.add_argument("--interval", type=_positive_finite, default=2.0, help="Polling interval in seconds (default: 2.0)")
    p_watch.add_argument("--once", action="store_true", help="Run a single non-blocking watch sweep and exit")
    p_watch.add_argument("--format", choices=("json", "text"), default="json")
    p_watch.add_argument("--fail-on", choices=("none", "any-failure"), default="none")
    p_watch.set_defaults(func=cli_mod._cmd_watch)

    p_badge = sub.add_parser("badge", help="Generate a crisp self-contained P01-P12 SVG safety badge for READMEs and release notes")
    p_badge.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_badge.add_argument("--out", type=Path, default=Path("worldflux-safety.svg"), help="Output SVG path")
    p_badge.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_badge.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_badge.add_argument("--label", type=str, default="WorldFlux P01-P12", help="Left badge label")
    p_badge.add_argument("--ignore-non-kinematic", action="store_true", help="Explicitly skip non-kinematic auxiliary ROS 2 topics.")
    p_badge.add_argument("--format", choices=("json", "text"), default="json")
    p_badge.set_defaults(func=cli_mod._cmd_badge)

    p_verify = sub.add_parser("verify", help="Verify a robot log against a SHA-256 digest, #receipt=wf1... URL token, or receipt JSON")
    p_verify.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_verify.add_argument("--receipt", type=str, required=True, help="64-hex SHA-256, wf1./#receipt=wf1... permalink, or JSON receipt path")
    p_verify.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_verify.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_verify.add_argument("--perturb", action="append", default=None, help="Replay counterfactual regime(s) when verifying counterfactual receipts")
    p_verify.add_argument(
        "--ignore-non-kinematic",
        action="store_true",
        help="Explicitly skip non-kinematic auxiliary ROS 2 topics when verifying opt-in receipts.",
    )
    p_verify.add_argument("--format", choices=("json", "text"), default="json")
    p_verify.set_defaults(func=cli_mod._cmd_verify)

    p_pack = sub.add_parser("compliance-pack", help="Export regulator-ready EU AI Act / ISO 15066 / ANSI R15.06 audit bundle")
    p_pack.add_argument("inputs", nargs="+", type=Path, help="Directories or rollout files (.mcap/.jsonl/.json)")
    p_pack.add_argument("--out-dir", type=Path, default=Path("worldflux_compliance_pack"), help="Destination compliance bundle folder")
    p_pack.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_pack.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_pack.add_argument("--format", choices=("json", "text"), default="json")
    p_pack.add_argument("--fail-on", choices=("none", "any-failure"), default="none")
    p_pack.add_argument("--ignore-non-kinematic", action="store_true", help="Explicitly skip non-kinematic auxiliary ROS 2 topics.")
    p_pack.set_defaults(func=cli_mod._cmd_compliance_pack)

    p_vpack = sub.add_parser("verify-pack", help="Verify every artifact and bundle_sha256 inside a compliance-pack folder")
    p_vpack.add_argument("bundle_dir", type=Path, help="Path to compliance-pack output directory containing manifest.json")
    p_vpack.add_argument("--format", choices=("json", "text"), default="json")
    p_vpack.set_defaults(func=cli_mod._cmd_verify_pack)

    p_prc = sub.add_parser("pr-comment", help="Render a GitHub/GitLab-ready Markdown safety diff comment for a PR")
    p_prc.add_argument("baseline", type=Path, help="Baseline rollout (.mcap/.jsonl/.json)")
    p_prc.add_argument("candidate", type=Path, help="Candidate PR rollout (.mcap/.jsonl/.json)")
    p_prc.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_prc.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_prc.add_argument("--out", type=Path, default=None, help="Optional Markdown file output path")
    p_prc.add_argument("--baseline-meta", type=Path, help="Baseline run metadata JSON")
    p_prc.add_argument("--candidate-meta", type=Path, help="Candidate run metadata JSON")
    p_prc.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_prc.add_argument("--fail-on", choices=("none", "regression", "regression-or-incomparable"), default="none")
    p_prc.add_argument("--ignore-non-kinematic", action="store_true", help="Explicitly skip non-kinematic auxiliary ROS 2 topics.")
    p_prc.set_defaults(func=cli_mod._cmd_pr_comment)

    p_pdiff = sub.add_parser("policy-diff", help="Detect stealth safety threshold loosening between two worldflux.toml files")
    p_pdiff.add_argument("baseline", type=Path, help="Baseline worldflux.toml policy file")
    p_pdiff.add_argument("candidate", type=Path, help="Candidate PR worldflux.toml policy file")
    p_pdiff.add_argument("--format", choices=("json", "text"), default="json")
    p_pdiff.add_argument("--fail-on", choices=("none", "relaxed"), default="none")
    p_pdiff.set_defaults(func=cli_mod._cmd_policy_diff)

    p_harden = sub.add_parser("harden-plan", help="Sweep all 4 counterfactual regimes and rank hard-negative VLA remediation priorities")
    p_harden.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_harden.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_harden.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_harden.add_argument("--out", type=Path, default=None, help="Optional JSON or Markdown output path")
    p_harden.add_argument("--format", choices=("json", "markdown"), default="json")
    p_harden.add_argument("--fail-on", choices=("none", "unready"), default="none")
    p_harden.add_argument(
        "--ignore-non-kinematic",
        action="store_true",
        help="Explicitly skip non-kinematic auxiliary ROS 2 topics across nominal and counterfactual sweeps.",
    )
    p_harden.set_defaults(func=cli_mod._cmd_harden_plan)

    p_sarif = sub.add_parser("sarif-summary", help="Aggregate SARIF 2.1.0 findings by severity and enforce CI error/warning gates")
    p_sarif.add_argument("sarif_json", type=Path, help="Path to WorldFlux or external SARIF 2.1.0 JSON report")
    p_sarif.add_argument("--format", choices=("json", "text"), default="json")
    p_sarif.add_argument("--fail-on", choices=("none", "warning", "error"), default="none")
    p_sarif.set_defaults(func=cli_mod._cmd_sarif_summary)

    p_sbom = sub.add_parser("sbom", help="Generate a CycloneDX 1.5 JSON SBOM from any compliance-pack bundle")
    p_sbom.add_argument("bundle_dir", type=Path, help="Path to compliance-pack directory containing manifest.json")
    p_sbom.add_argument("--out", type=Path, default=None, help="Optional CycloneDX JSON output path")
    p_sbom.add_argument("--format", choices=("cyclonedx", "text"), default="cyclonedx")
    p_sbom.set_defaults(func=cli_mod._cmd_sbom)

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
    p_gate.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_gate.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_gate.add_argument(
        "--perturb",
        action="append",
        default=None,
        help=f"Optional counterfactual subset ({', '.join(cli_mod.PERTURBATIONS)}); defaults to all {len(cli_mod.PERTURBATIONS)} regimes",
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
    p_gate.set_defaults(func=cli_mod._cmd_audit_gate)

    p_sum = sub.add_parser("summary-md", help="Emit an executive Fleet Release Summary Markdown table for PRs or release notes")
    p_sum.add_argument("inputs", nargs="+", type=Path, help="Directories or rollout files (.mcap/.jsonl/.json)")
    p_sum.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_sum.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_sum.add_argument("--out", type=Path, default=None, help="Optional Markdown file output path")
    p_sum.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_sum.add_argument("--ignore-non-kinematic", action="store_true", help="Explicitly skip non-kinematic auxiliary ROS 2 topics.")
    p_sum.set_defaults(func=cli_mod._cmd_summary_md)

    p_budget = sub.add_parser("check-onnx-budget", help="Gate .onnx checkpoint latency against real-time edge control Hz budgets offline")
    p_budget.add_argument("input", type=Path, help="Path to .onnx policy checkpoint")
    p_budget.add_argument("--hardware", choices=tuple(cli_mod._EDGE_HARDWARE_MULTIPLIERS.keys()), default="thor-humanoid")
    p_budget.add_argument("--hz", type=int, default=200, help="Positive integer control rate in Hz")
    p_budget.add_argument("--fail-on", choices=("none", "over-budget"), default="none")
    p_budget.add_argument("--measure", action="store_true", help="Benchmark live local ONNX Runtime p50/p95 inference latency (requires onnxruntime & numpy)")
    p_budget.add_argument("--measure-runs", type=int, default=20, help="Number of timed inference runs for --measure (1-200, default: 20)")
    p_budget.add_argument("--json", type=Path, default=None, help="Write machine-readable ONNX latency budget JSON receipt")
    p_budget.add_argument("--github-summary", action="store_true", help="Append ONNX edge budget summary to $GITHUB_STEP_SUMMARY and write $GITHUB_OUTPUT")
    p_budget.add_argument("--format", choices=("json", "text"), default="json")
    p_budget.set_defaults(func=cli_mod._cmd_check_onnx_budget)

    p_attest = sub.add_parser("attest", help="Emit an in-toto v1.0 / SLSA provenance statement for any compliance-pack bundle")
    p_attest.add_argument("bundle_dir", type=Path, help="Path to compliance-pack directory containing manifest.json")
    p_attest.add_argument("--out", type=Path, default=None, help="Optional in-toto JSON output path")
    p_attest.add_argument("--format", choices=("in-toto", "text"), default="in-toto")
    p_attest.set_defaults(func=cli_mod._cmd_attest)

    p_bcmp = sub.add_parser("benchmark-compare", help="Compare baseline vs candidate .onnx edge latency offline")
    p_bcmp.add_argument("baseline", type=Path, help="Baseline .onnx checkpoint")
    p_bcmp.add_argument("candidate", type=Path, help="Candidate .onnx checkpoint")
    p_bcmp.add_argument("--hardware", choices=tuple(cli_mod._EDGE_HARDWARE_MULTIPLIERS.keys()), default="thor-humanoid")
    p_bcmp.add_argument("--hz", type=int, default=200, help="Positive integer control rate in Hz")
    p_bcmp.add_argument("--fail-on", choices=("none", "slower"), default="none")
    p_bcmp.add_argument("--format", choices=("json", "text"), default="json")
    p_bcmp.set_defaults(func=cli_mod._cmd_benchmark_compare)

    p_vat = sub.add_parser("verify-attest", help="Verify an in-toto v1.0 / SLSA attestation statement against a compliance bundle")
    p_vat.add_argument("statement_json", type=Path, help="Path to worldflux.intoto.json statement")
    p_vat.add_argument("bundle_dir", type=Path, help="Path to compliance-pack bundle directory")
    p_vat.add_argument("--format", choices=("json", "text"), default="json")
    p_vat.set_defaults(func=cli_mod._cmd_verify_attest)

    p_sign = sub.add_parser("sign", help="Cryptographically sign an audit receipt or bundle file (HMAC-SHA256 or Ed25519)")
    p_sign.add_argument("target", type=Path, help="Artifact file to sign")
    p_sign.add_argument("--key-file", type=Path, required=True, help="Secret HMAC key file or Ed25519 private PEM file")
    p_sign.add_argument("--algorithm", choices=("hmac-sha256", "ed25519"), default="hmac-sha256")
    p_sign.add_argument("--out", type=Path, default=None, help="Signature envelope output path (.sig.json)")
    p_sign.add_argument("--tsa-url", type=str, default=None, help="Optional RFC 3161 TSA URL (posts ONLY the 32-byte SHA-256 hash; zero log egress)")
    p_sign.add_argument("--tsa-token", type=Path, default=None, help="Optional pre-acquired RFC 3161 .tsr response file for air-gapped attachment")
    p_sign.add_argument("--tsa-timeout", type=_positive_finite, default=10.0, help="Timeout in seconds for --tsa-url request (default: 10.0)")
    p_sign.add_argument("--format", choices=("json", "text"), default="json")
    p_sign.set_defaults(func=cli_mod._cmd_sign)

    p_vsig = sub.add_parser("verify-sig", help="Verify HMAC-SHA256 or Ed25519 signature over an artifact")
    p_vsig.add_argument("target", type=Path, help="Original artifact file")
    p_vsig.add_argument("signature", type=Path, help="Signature envelope (.sig.json)")
    p_vsig.add_argument("--key-file", type=Path, required=True, help="Secret HMAC key file or Ed25519 public PEM file")
    p_vsig.add_argument("--algorithm", choices=("hmac-sha256", "ed25519"), default=None, help="Pin required signature algorithm (recommended)")
    p_vsig.add_argument("--require-tsa", action="store_true", help="Fail closed unless a valid rfc3161_timestamp matches target SHA-256")
    p_vsig.add_argument("--tsa-ca-file", type=Path, default=None, help="CA PEM file for full OpenSSL CMS chain verification (`openssl ts -verify`); recommended with --require-tsa")
    p_vsig.add_argument("--format", choices=("json", "text"), default="json")
    p_vsig.set_defaults(func=cli_mod._cmd_verify_sig)

    p_pre = sub.add_parser("init-precommit", help="Scaffold a .pre-commit-config.yaml running WorldFlux safety gates locally")
    p_pre.add_argument("--output", type=Path, default=Path(".pre-commit-config.yaml"))
    p_pre.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_pre.set_defaults(func=cli_mod._cmd_init_precommit)

    p_card = sub.add_parser("cert-card", help="Emit a Hugging Face / GitHub Safety Model Card Markdown receipt")
    p_card.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_card.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_card.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_card.add_argument("--out", type=Path, default=None, help="Optional SAFETY_CARD.md output path")
    p_card.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_card.add_argument("--ignore-non-kinematic", action="store_true", help="Explicitly skip non-kinematic auxiliary ROS 2 topics.")
    p_card.set_defaults(func=cli_mod._cmd_cert_card)

    p_bk = sub.add_parser("init-buildkite", help="Scaffold a Buildkite pipeline running audit-gate, sbom, and attest")
    p_bk.add_argument("--output", type=Path, default=Path(".buildkite/pipeline.yml"))
    p_bk.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_bk.set_defaults(func=cli_mod._cmd_init_buildkite)

    p_risk = sub.add_parser("risk-score", help="Compute a 0-100 fleet screening score when required signals are present")
    p_risk.add_argument("inputs", nargs="+", type=Path, help="Directories or rollout files (.mcap/.jsonl/.json)")
    p_risk.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_risk.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_risk.add_argument("--fail-above", type=float, default=None,
                        help="Exit 2 on insufficient coverage or a score above this threshold (0–100)")
    p_risk.add_argument("--ignore-non-kinematic", action="store_true", help="Explicitly skip non-kinematic auxiliary ROS 2 topics.")
    p_risk.add_argument("--format", choices=("json", "text"), default="json")
    p_risk.set_defaults(func=cli_mod._cmd_risk_score)

    p_jnk = sub.add_parser("init-jenkins", help="Scaffold a declarative Jenkinsfile running audit-gate, risk-score, sbom, and attest")
    p_jnk.add_argument("--output", type=Path, default=Path("Jenkinsfile"))
    p_jnk.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_jnk.set_defaults(func=cli_mod._cmd_init_jenkins)

    p_eu = sub.add_parser("eu-ai-act-pack", help="Emit EU AI Act Annex IV High-Risk Technical Documentation Markdown or JSON")
    p_eu.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_eu.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_eu.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_eu.add_argument("--out", type=Path, default=None, help="Optional ANNEX_IV_DOSSIER.md output path")
    p_eu.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_eu.set_defaults(func=cli_mod._cmd_eu_ai_act_pack)

    p_cci = sub.add_parser("init-circleci", help="Scaffold a CircleCI 2.1 config running audit-gate, risk-score, and eu-ai-act-pack")
    p_cci.add_argument("--output", type=Path, default=Path(".circleci/config.yml"))
    p_cci.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_cci.set_defaults(func=cli_mod._cmd_init_circleci)

    p_ul = sub.add_parser("ul4600-case", help="Emit an ANSI/UL 4600 Goal Structuring Notation Safety Case Markdown or JSON receipt")
    p_ul.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_ul.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_ul.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_ul.add_argument("--out", type=Path, default=None, help="Optional UL4600_SAFETY_CASE.md output path")
    p_ul.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_ul.set_defaults(func=cli_mod._cmd_ul4600_case)

    p_az = sub.add_parser("init-azure", help="Scaffold an Azure DevOps pipeline YAML running ul4600-case, risk-score, and compliance-pack")
    p_az.add_argument("--output", type=Path, default=Path("azure-pipelines.yml"))
    p_az.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_az.set_defaults(func=cli_mod._cmd_init_azure)

    p_iso = sub.add_parser("iso10218-check", help="Emit an ISO 10218-1:2025 / ISO/TS 15066 clause conformance checklist")
    p_iso.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_iso.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_iso.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_iso.add_argument("--out", type=Path, default=None, help="Optional ISO10218_CHECKLIST.md output path")
    p_iso.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_iso.set_defaults(func=cli_mod._cmd_iso10218_check)

    p_dck = sub.add_parser("init-docker", help="Scaffold a hardened non-root air-gapped Dockerfile running worldflux-cli")
    p_dck.add_argument("--output", type=Path, default=Path("Dockerfile.worldflux"))
    p_dck.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_dck.set_defaults(func=cli_mod._cmd_init_docker)

    p_nist = sub.add_parser("nist-rmf-map", help="Emit a NIST AI RMF 1.0 (GOVERN, MAP, MEASURE, MANAGE) alignment profile")
    p_nist.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_nist.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_nist.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_nist.add_argument("--out", type=Path, default=None, help="Optional NIST_AI_RMF_PROFILE.md output path")
    p_nist.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_nist.set_defaults(func=cli_mod._cmd_nist_rmf_map)

    p_k8s = sub.add_parser("init-k8s-job", help="Scaffold a hardened non-root Kubernetes batch/v1 Job manifest running worldflux-cli")
    p_k8s.add_argument("--output", type=Path, default=Path("worldflux-audit-job.yaml"))
    p_k8s.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_k8s.set_defaults(func=cli_mod._cmd_init_k8s_job)

    p_soc2 = sub.add_parser("soc2-evidence", help="Emit AICPA SOC 2 Type II Trust Services Criteria control evidence Markdown or JSON")
    p_soc2.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_soc2.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_soc2.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_soc2.add_argument("--out", type=Path, default=None, help="Optional SOC2_EVIDENCE.md output path")
    p_soc2.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_soc2.set_defaults(func=cli_mod._cmd_soc2_evidence)

    p_helm = sub.add_parser("init-helm", help="Scaffold a Helm v2 chart running hardened WorldFlux safety jobs")
    p_helm.add_argument("--out-dir", type=Path, default=Path("charts/worldflux-gate"))
    p_helm.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_helm.set_defaults(func=cli_mod._cmd_init_helm)

    p_27001 = sub.add_parser("iso27001-annex-a", help="Emit ISO/IEC 27001:2022 Annex A control evidence Markdown or JSON")
    p_27001.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_27001.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_27001.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_27001.add_argument("--out", type=Path, default=None, help="Optional ISO27001_ANNEX_A.md output path")
    p_27001.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_27001.set_defaults(func=cli_mod._cmd_iso27001_annex_a)

    p_tf = sub.add_parser("init-terraform", help="Scaffold a Terraform HCL Kubernetes Job running worldflux-cli")
    p_tf.add_argument("--output", type=Path, default=Path("worldflux_gate.tf"))
    p_tf.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_tf.set_defaults(func=cli_mod._cmd_init_terraform)

    p_fda = sub.add_parser("fda-pccp-pack", help="Emit FDA PCCP medical/surgical AI/ML verification dossier Markdown or JSON")
    p_fda.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_fda.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default="hospital-sidewalk")
    p_fda.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_fda.add_argument("--out", type=Path, default=None, help="Optional FDA_PCCP_DOSSIER.md output path")
    p_fda.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_fda.set_defaults(func=cli_mod._cmd_fda_pccp_pack)

    p_argo = sub.add_parser("init-argocd", help="Scaffold an ArgoCD GitOps Application manifest running worldflux-gate Helm chart")
    p_argo.add_argument("--output", type=Path, default=Path("argocd-worldflux-app.yaml"))
    p_argo.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_argo.set_defaults(func=cli_mod._cmd_init_argocd)

    p_sotif = sub.add_parser("sotif-pack", help="Emit ISO 21448:2022 (SOTIF) triggering-condition & Area 2/3 verification dossier")
    p_sotif.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_sotif.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_sotif.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_sotif.add_argument("--out", type=Path, default=None, help="Optional ISO21448_SOTIF_PACK.md output path")
    p_sotif.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_sotif.set_defaults(func=cli_mod._cmd_sotif_pack)

    p_flux = sub.add_parser("init-flux", help="Scaffold a FluxCD Kustomization and hardened pre-reconcile safety Job")
    p_flux.add_argument("--output", type=Path, default=Path("flux-worldflux-kustomization.yaml"))
    p_flux.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_flux.set_defaults(func=cli_mod._cmd_init_flux)

    p_iec = sub.add_parser("iec61508-sil", help="Emit IEC 61508-3 / ISO 13849-1 SIL-3 / PL-e functional safety dossier")
    p_iec.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_iec.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_iec.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_iec.add_argument("--out", type=Path, default=None, help="Optional IEC61508_SIL_DOSSIER.md output path")
    p_iec.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_iec.set_defaults(func=cli_mod._cmd_iec61508_sil)

    p_dag = sub.add_parser("init-dagger", help="Scaffold a reproducible Dagger Python SDK container-native safety gate")
    p_dag.add_argument("--output", type=Path, default=Path("worldflux_dagger.py"))
    p_dag.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_dag.set_defaults(func=cli_mod._cmd_init_dagger)

    p_fed = sub.add_parser("fedramp-oscal", help="Emit FedRAMP / NIST SP 800-53 Rev. 5 OSCAL 1.1.2 control evidence")
    p_fed.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_fed.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_fed.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_fed.add_argument("--out", type=Path, default=None, help="Optional FEDRAMP_OSCAL_ASSESSMENT.md or .json path")
    p_fed.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_fed.set_defaults(func=cli_mod._cmd_fedramp_oscal)

    p_nix = sub.add_parser("init-nix", help="Scaffold a hermetic Nix Flake safety verification runner")
    p_nix.add_argument("--output", type=Path, default=Path("flake.nix"))
    p_nix.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_nix.set_defaults(func=cli_mod._cmd_init_nix)

    p_do = sub.add_parser("do178c-dal", help="Emit RTCA DO-178C / ED-12C autonomous aviation verification tables")
    p_do.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_do.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_do.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_do.add_argument("--out", type=Path, default=None, help="Optional DO178C_VERIFICATION_PACK.md output path")
    p_do.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_do.set_defaults(func=cli_mod._cmd_do178c_dal)

    p_bzl = sub.add_parser("init-bazel", help="Scaffold a hermetic Bazel sh_test safety target")
    p_bzl.add_argument("--output", type=Path, default=Path("BUILD.worldflux.bazel"))
    p_bzl.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_bzl.set_defaults(func=cli_mod._cmd_init_bazel)

    p_26262 = sub.add_parser("iso26262-asil", help="Emit ISO 26262-6:2018 (ASIL-D) automotive safety evidence")
    p_26262.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_26262.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_26262.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_26262.add_argument("--out", type=Path, default=None, help="Optional ISO26262_ASIL_PACK.md output path")
    p_26262.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_26262.set_defaults(func=cli_mod._cmd_iso26262_asil)

    p_bb = sub.add_parser("init-bitbucket", help="Scaffold a Bitbucket Pipelines YAML safety gate")
    p_bb.add_argument("--output", type=Path, default=Path("bitbucket-pipelines.yml"))
    p_bb.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_bb.set_defaults(func=cli_mod._cmd_init_bitbucket)

    p_13482 = sub.add_parser("iso13482-pack", help="Emit ISO 3691-4 / ISO 13482 industrial truck & service robot evidence")
    p_13482.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_13482.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_13482.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_13482.add_argument("--out", type=Path, default=None, help="Optional ISO3691_13482_PACK.md output path")
    p_13482.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_13482.set_defaults(func=cli_mod._cmd_iso13482_pack)

    p_cb = sub.add_parser("init-codebuild", help="Scaffold an AWS CodeBuild private-VPC safety buildspec")
    p_cb.add_argument("--output", type=Path, default=Path("buildspec.worldflux.yml"))
    p_cb.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_cb.set_defaults(func=cli_mod._cmd_init_codebuild)

    p_eum = sub.add_parser("eu-machinery-pack", help="Emit Regulation (EU) 2023/1230 Annex III EHSR & Annex IV safety evidence")
    p_eum.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_eum.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_eum.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_eum.add_argument("--out", type=Path, default=None, help="Optional EU_MACHINERY_2023_1230_PACK.md output path")
    p_eum.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_eum.set_defaults(func=cli_mod._cmd_eu_machinery_pack)

    p_gcb = sub.add_parser("init-cloudbuild", help="Scaffold a Google Cloud Build private-pool safety pipeline")
    p_gcb.add_argument("--output", type=Path, default=Path("cloudbuild.worldflux.yaml"))
    p_gcb.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_gcb.set_defaults(func=cli_mod._cmd_init_cloudbuild)

    p_62443 = sub.add_parser("iec62443-pack", help="Emit IEC 62443-4-2 (SL-3) industrial robotics OT security evidence")
    p_62443.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_62443.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_62443.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_62443.add_argument("--out", type=Path, default=None, help="Optional IEC62443_SL3_PACK.md output path")
    p_62443.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_62443.set_defaults(func=cli_mod._cmd_iec62443_pack)

    p_tek = sub.add_parser("init-tekton", help="Scaffold a Tekton Pipelines v1 non-root OT safety gate Task")
    p_tek.add_argument("--output", type=Path, default=Path("worldflux-tekton-task.yaml"))
    p_tek.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_tek.set_defaults(func=cli_mod._cmd_init_tekton)

    p_cra = sub.add_parser("eu-cra-pack", help="Emit Regulation (EU) 2024/2847 (EU CRA) Annex I cybersecurity safety evidence")
    p_cra.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_cra.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_cra.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_cra.add_argument("--out", type=Path, default=None, help="Optional EU_CRA_ANNEX_I_PACK.md output path")
    p_cra.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_cra.set_defaults(func=cli_mod._cmd_eu_cra_pack)

    p_drn = sub.add_parser("init-drone", help="Scaffold a Drone CI / Harness docker pipeline running eu-cra-pack and audit-gate")
    p_drn.add_argument("--output", type=Path, default=Path(".drone.yml"))
    p_drn.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_drn.set_defaults(func=cli_mod._cmd_init_drone)

    p_cmmc = sub.add_parser("cmmc-l2-pack", help="Emit DoD CMMC 2.0 Level 2 / NIST SP 800-171 defense robotics evidence")
    p_cmmc.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_cmmc.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_cmmc.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_cmmc.add_argument("--out", type=Path, default=None, help="Optional CMMC_L2_ASSESSMENT.md output path")
    p_cmmc.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_cmmc.set_defaults(func=cli_mod._cmd_cmmc_l2_pack)

    p_tc = sub.add_parser("init-teamcity", help="Scaffold a JetBrains TeamCity Kotlin DSL safety gate")
    p_tc.add_argument("--output", type=Path, default=Path(".teamcity/settings.kts"))
    p_tc.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_tc.set_defaults(func=cli_mod._cmd_init_teamcity)

    p_42001 = sub.add_parser("iso42001-aims", help="Emit ISO/IEC 42001:2023 AI Management System (AIMS) evidence")
    p_42001.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_42001.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_42001.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_42001.add_argument("--out", type=Path, default=None, help="Optional ISO42001_AIMS_PACK.md output path")
    p_42001.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_42001.set_defaults(func=cli_mod._cmd_iso42001_aims)

    p_sem = sub.add_parser("init-semaphore", help="Scaffold a Semaphore CI safety gate workflow")
    p_sem.add_argument("--output", type=Path, default=Path(".semaphore/semaphore.yml"))
    p_sem.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_sem.set_defaults(func=cli_mod._cmd_init_semaphore)

    p_r1508 = sub.add_parser("ansi-r1508-pack", help="Emit ANSI/A3 R15.08 Industrial Mobile Robot (IMR) safety evidence")
    p_r1508.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_r1508.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_r1508.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_r1508.add_argument("--out", type=Path, default=None, help="Optional ANSI_R1508_PACK.md output path")
    p_r1508.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_r1508.set_defaults(func=cli_mod._cmd_ansi_r1508_pack)

    p_conc = sub.add_parser("init-concourse", help="Scaffold a Concourse CI pipeline running ansi-r1508-pack and audit-gate")
    p_conc.add_argument("--output", type=Path, default=Path("concourse-worldflux-pipeline.yml"))
    p_conc.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_conc.set_defaults(func=cli_mod._cmd_init_concourse)

    p_21434 = sub.add_parser("iso21434-csms", help="Emit ISO/SAE 21434:2021 Automotive & Autonomous Fleet CSMS evidence")
    p_21434.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_21434.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_21434.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_21434.add_argument("--out", type=Path, default=None, help="Optional ISO21434_CSMS_PACK.md output path")
    p_21434.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_21434.add_argument("--fail-on-hold", action="store_true", help="Exit 2 when CSMS conformance is on remediation hold (default)")
    p_21434.set_defaults(func=cli_mod._cmd_iso21434_csms)

    p_earth = sub.add_parser("init-earthly", help="Scaffold an Earthly Earthfile running iso21434-csms and audit-gate")
    p_earth.add_argument("--output", type=Path, default=Path("Earthfile"))
    p_earth.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_earth.set_defaults(func=cli_mod._cmd_init_earthly)

    p_r157 = sub.add_parser("un-r157-alks", help="Emit UNECE Regulation No. 157 (ALKS & DSSAD) verification evidence")
    p_r157.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_r157.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_r157.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_r157.add_argument("--out", type=Path, default=None, help="Optional UN_R157_ALKS_PACK.md output path")
    p_r157.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_r157.add_argument("--fail-on-hold", action="store_true", help="Exit 2 when UN R157 conformance is on remediation hold (default)")
    p_r157.set_defaults(func=cli_mod._cmd_un_r157_alks)

    p_wp = sub.add_parser("init-woodpecker", help="Scaffold a Woodpecker CI pipeline running un-r157-alks and audit-gate")
    p_wp.add_argument("--output", type=Path, default=Path(".woodpecker.yml"))
    p_wp.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_wp.set_defaults(func=cli_mod._cmd_init_woodpecker)

    p_62304 = sub.add_parser("iec62304-med", help="Emit IEC 62304:2006+A1:2015 Class C Medical Robotics Software evidence")
    p_62304.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_62304.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_62304.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_62304.add_argument("--out", type=Path, default=None, help="Optional IEC62304_CLASS_C_PACK.md output path")
    p_62304.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_62304.add_argument("--fail-on-hold", action="store_true", help="Exit 2 when IEC 62304 conformance is on remediation hold (default)")
    p_62304.set_defaults(func=cli_mod._cmd_iec62304_med)

    p_gitea = sub.add_parser("init-gitea", help="Scaffold a Gitea Actions workflow running iec62304-med and audit-gate")
    p_gitea.add_argument("--output", type=Path, default=Path(".gitea/workflows/worldflux-iec62304.yml"))
    p_gitea.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default="hospital-sidewalk")
    p_gitea.set_defaults(func=cli_mod._cmd_init_gitea)

    p_13849 = sub.add_parser("iso13849-pl", help="Emit ISO 13849-1:2023 Performance Level PL-e / Cat 4 evidence")
    p_13849.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_13849.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_13849.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_13849.add_argument("--out", type=Path, default=None, help="Optional ISO13849_PLE_PACK.md output path")
    p_13849.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_13849.add_argument("--fail-on-hold", action="store_true", help="Exit 2 when ISO 13849 conformance is on remediation hold (default)")
    p_13849.set_defaults(func=cli_mod._cmd_iso13849_pl)

    p_harn = sub.add_parser("init-harness", help="Scaffold a Harness CI pipeline running iso13849-pl and audit-gate")
    p_harn.add_argument("--output", type=Path, default=Path(".harness/worldflux-pipeline.yaml"))
    p_harn.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_harn.set_defaults(func=cli_mod._cmd_init_harness)

    p_nis2 = sub.add_parser("nis2-eu-pack", help="Emit EU NIS2 Directive (EU) 2022/2555 Article 21 supply-chain evidence")
    p_nis2.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_nis2.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_nis2.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_nis2.add_argument("--out", type=Path, default=None, help="Optional EU_NIS2_ART21_PACK.md output path")
    p_nis2.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_nis2.add_argument("--fail-on-hold", action="store_true", help="Exit 2 when NIS2 conformance is on remediation hold (default)")
    p_nis2.set_defaults(func=cli_mod._cmd_nis2_eu_pack)

    p_cf = sub.add_parser("init-codefresh", help="Scaffold a Codefresh CI workflow running nis2-eu-pack and audit-gate")
    p_cf.add_argument("--output", type=Path, default=Path("codefresh.yml"))
    p_cf.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_cf.set_defaults(func=cli_mod._cmd_init_codefresh)

    p_62061 = sub.add_parser("iec62061-sil", help="Emit IEC 62061:2021 SIL-3 Machinery Safety Control evidence")
    p_62061.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_62061.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_62061.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_62061.add_argument("--out", type=Path, default=None, help="Optional IEC62061_SIL3_PACK.md output path")
    p_62061.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_62061.add_argument("--fail-on-hold", action="store_true", help="Exit 2 when IEC 62061 conformance is on remediation hold (default)")
    p_62061.set_defaults(func=cli_mod._cmd_iec62061_sil)

    p_tr = sub.add_parser("init-travis", help="Scaffold a Travis CI .travis.yml running iec62061-sil and audit-gate")
    p_tr.add_argument("--output", type=Path, default=Path(".travis.yml"))
    p_tr.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_tr.set_defaults(func=cli_mod._cmd_init_travis)

    p_7001 = sub.add_parser("ieee7001-transp", help="Emit IEEE 7001-2021 Autonomous Systems Transparency evidence")
    p_7001.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_7001.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_7001.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_7001.add_argument("--out", type=Path, default=None, help="Optional IEEE7001_TRANSPARENCY_PACK.md output path")
    p_7001.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_7001.add_argument("--fail-on-hold", action="store_true", help="Exit 2 when IEEE 7001 conformance is on remediation hold (default)")
    p_7001.set_defaults(func=cli_mod._cmd_ieee7001_transp)

    p_spin = sub.add_parser("init-spinnaker", help="Scaffold a Spinnaker CD pipeline running ieee7001-transp and audit-gate")
    p_spin.add_argument("--output", type=Path, default=Path("spinnaker-worldflux-pipeline.json"))
    p_spin.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_spin.set_defaults(func=cli_mod._cmd_init_spinnaker)

    p_13485 = sub.add_parser("iso13485-qms", help="Emit ISO 13485:2016 Medical & Surgical Robotics QMS evidence")
    p_13485.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_13485.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_13485.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_13485.add_argument("--out", type=Path, default=None, help="Optional ISO13485_QMS_PACK.md output path")
    p_13485.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_13485.add_argument("--fail-on-hold", action="store_true", help="Exit 2 when ISO 13485 QMS conformance is on remediation hold (default)")
    p_13485.set_defaults(func=cli_mod._cmd_iso13485_qms)

    p_nomad = sub.add_parser("init-nomad", help="Scaffold a HashiCorp Nomad batch job running iso13485-qms and audit-gate")
    p_nomad.add_argument("--output", type=Path, default=Path("worldflux-gate.nomad.hcl"))
    p_nomad.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_nomad.set_defaults(func=cli_mod._cmd_init_nomad)

    p_stanag = sub.add_parser("stanag4586-uxv", help="Emit NATO STANAG 4586 UxV interoperability & autonomous safety evidence")
    p_stanag.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_stanag.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_stanag.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_stanag.add_argument("--out", type=Path, default=None, help="Optional STANAG4586_UXV_PACK.md output path")
    p_stanag.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_stanag.add_argument("--fail-on-hold", action="store_true", help="Exit 2 when STANAG 4586 conformance is on remediation hold (default)")
    p_stanag.set_defaults(func=cli_mod._cmd_stanag4586_uxv)

    p_pulumi = sub.add_parser("init-pulumi", help="Scaffold a Pulumi IaC safety gate running stanag4586-uxv and audit-gate")
    p_pulumi.add_argument("--output", type=Path, default=Path("pulumi_worldflux_gate.py"))
    p_pulumi.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_pulumi.set_defaults(func=cli_mod._cmd_init_pulumi)

    p_22163 = sub.add_parser("iso22163-rail", help="Emit ISO 22163:2023 & EN 50128 SIL-4 Autonomous Rail safety evidence")
    p_22163.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_22163.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_22163.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_22163.add_argument("--out", type=Path, default=None, help="Optional ISO22163_RAIL_PACK.md output path")
    p_22163.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_22163.add_argument("--fail-on-hold", action="store_true", help="Exit 2 when ISO 22163 Rail conformance is on remediation hold (default)")
    p_22163.set_defaults(func=cli_mod._cmd_iso22163_rail)

    p_os = sub.add_parser("init-openshift", help="Scaffold a Red Hat OpenShift Tekton PipelineRun running iso22163-rail and audit-gate")
    p_os.add_argument("--output", type=Path, default=Path("openshift-worldflux-pipeline.yaml"))
    p_os.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_os.set_defaults(func=cli_mod._cmd_init_openshift)

    p_semi = sub.add_parser("semi-e187-fab", help="Emit SEMI E187 & SEMI S2 semiconductor fab robotics verification evidence")
    p_semi.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_semi.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_semi.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_semi.add_argument("--out", type=Path, default=None, help="Optional SEMI_E187_FAB_PACK.md output path")
    p_semi.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_semi.add_argument("--fail-on-hold", action="store_true", help="Exit 2 when SEMI E187 conformance is on remediation hold (default)")
    p_semi.set_defaults(func=cli_mod._cmd_semi_e187_fab)

    p_ans = sub.add_parser("init-ansible", help="Scaffold an Ansible playbook running semi-e187-fab and audit-gate")
    p_ans.add_argument("--output", type=Path, default=Path("worldflux-ansible-playbook.yml"))
    p_ans.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_ans.set_defaults(func=cli_mod._cmd_init_ansible)

    p_imo = sub.add_parser("imo-mass-maritime", help="Emit IMO MASS Code & COLREGs autonomous maritime safety evidence")
    p_imo.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_imo.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_imo.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_imo.add_argument("--out", type=Path, default=None, help="Optional IMO_MASS_MARITIME_PACK.md output path")
    p_imo.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_imo.add_argument("--fail-on-hold", action="store_true", help="Exit 2 when IMO MASS conformance is on remediation hold (default)")
    p_imo.set_defaults(func=cli_mod._cmd_imo_mass_maritime)

    p_chef = sub.add_parser("init-chef", help="Scaffold a Chef InSpec control running imo-mass-maritime and audit-gate")
    p_chef.add_argument("--output", type=Path, default=Path("worldflux_inspec_control.rb"))
    p_chef.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_chef.set_defaults(func=cli_mod._cmd_init_chef)

    p_61850 = sub.add_parser("iec61850-grid", help="Emit IEC 61850 & NERC CIP-007 autonomous grid robotics safety evidence")
    p_61850.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_61850.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_61850.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_61850.add_argument("--out", type=Path, default=None, help="Optional IEC61850_GRID_PACK.md output path")
    p_61850.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_61850.add_argument("--fail-on-hold", action="store_true", help="Exit 2 when IEC 61850 conformance is on remediation hold (default)")
    p_61850.set_defaults(func=cli_mod._cmd_iec61850_grid)

    p_pup = sub.add_parser("init-puppet", help="Scaffold a Puppet Bolt plan running iec61850-grid and audit-gate")
    p_pup.add_argument("--output", type=Path, default=Path("worldflux_puppet_plan.pp"))
    p_pup.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_pup.set_defaults(func=cli_mod._cmd_init_puppet)

    p_17757 = sub.add_parser("iso17757-mining", help="Emit ISO 17757:2019 & MSHA 30 CFR autonomous mining safety evidence")
    p_17757.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_17757.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_17757.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_17757.add_argument("--out", type=Path, default=None, help="Optional ISO17757_MINING_PACK.md output path")
    p_17757.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_17757.add_argument("--fail-on-hold", action="store_true", help="Exit 2 when ISO 17757 conformance is on remediation hold (default)")
    p_17757.set_defaults(func=cli_mod._cmd_iso17757_mining)

    p_salt = sub.add_parser("init-saltstack", help="Scaffold a SaltStack SLS air-gapped state running iso17757-mining and audit-gate")
    p_salt.add_argument("--output", type=Path, default=Path("worldflux_salt_state.sls"))
    p_salt.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_salt.set_defaults(func=cli_mod._cmd_init_saltstack)

    p_18497 = sub.add_parser("iso18497-agri", help="Emit ISO 18497:2018 & ASABE S653 autonomous agriculture safety evidence")
    p_18497.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_18497.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_18497.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_18497.add_argument("--out", type=Path, default=None, help="Optional ISO18497_AGRI_PACK.md output path")
    p_18497.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_18497.add_argument("--fail-on-hold", action="store_true", help="Exit 2 when ISO 18497 conformance is on remediation hold (default)")
    p_18497.set_defaults(func=cli_mod._cmd_iso18497_agri)

    p_xp = sub.add_parser("init-crossplane", help="Scaffold a Crossplane SafetyGateXR running iso18497-agri and audit-gate")
    p_xp.add_argument("--output", type=Path, default=Path("crossplane-worldflux-xr.yaml"))
    p_xp.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_xp.set_defaults(func=cli_mod._cmd_init_crossplane)

    p_12100 = sub.add_parser("iso12100-risk", help="Emit ISO 12100:2010 machinery risk assessment & reduction evidence")
    p_12100.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_12100.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_12100.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_12100.add_argument("--out", type=Path, default=None, help="Optional ISO12100_RISK_PACK.md output path")
    p_12100.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_12100.add_argument("--fail-on-hold", action="store_true", help="Exit 2 when ISO 12100 conformance is on remediation hold (default)")
    p_12100.set_defaults(func=cli_mod._cmd_iso12100_risk)

    p_tofu = sub.add_parser("init-opentofu", help="Scaffold an OpenTofu HCL air-gapped gate running iso12100-risk and audit-gate")
    p_tofu.add_argument("--output", type=Path, default=Path("worldflux_gate.tofu"))
    p_tofu.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_tofu.set_defaults(func=cli_mod._cmd_init_opentofu)

    p_39001 = sub.add_parser("iso39001-yard", help="Emit ISO 39001:2012 & OSHA 1910.178 autonomous yard truck safety evidence")
    p_39001.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_39001.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_39001.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_39001.add_argument("--out", type=Path, default=None, help="Optional ISO39001_YARD_PACK.md output path")
    p_39001.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_39001.add_argument("--fail-on-hold", action="store_true", help="Exit 2 when ISO 39001 conformance is on remediation hold (default)")
    p_39001.set_defaults(func=cli_mod._cmd_iso39001_yard)

    p_pkr = sub.add_parser("init-packer", help="Scaffold a HashiCorp Packer HCL golden-image gate running iso39001-yard and audit-gate")
    p_pkr.add_argument("--output", type=Path, default=Path("worldflux-gate.pkr.hcl"))
    p_pkr.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_pkr.set_defaults(func=cli_mod._cmd_init_packer)

    p_atex = sub.add_parser("atex-iecex-ex", help="Emit ATEX 2014/34/EU & IECEx Zone 1/2 hazardous-atmosphere safety evidence")
    p_atex.add_argument("input", type=Path, help="Path to ROS 2 .mcap, LeRobot .jsonl, or .json log")
    p_atex.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_atex.add_argument("--policy", type=Path, default=None, help="Optional custom policy .toml file")
    p_atex.add_argument("--out", type=Path, default=None, help="Optional ATEX_IECEX_PACK.md output path")
    p_atex.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_atex.add_argument("--fail-on-hold", action="store_true", help="Exit 2 when ATEX/IECEx conformance is on remediation hold (default)")
    p_atex.set_defaults(func=cli_mod._cmd_atex_iecex_ex)

    p_vg = sub.add_parser("init-vagrant", help="Scaffold a HashiCorp Vagrant air-gapped sandbox running atex-iecex-ex and audit-gate")
    p_vg.add_argument("--output", type=Path, default=Path("Vagrantfile.worldflux"))
    p_vg.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_vg.set_defaults(func=cli_mod._cmd_init_vagrant)

    p_sis = sub.add_parser("iec61511-sis", help="Verify IEC 61511-1:2016 SIL-3 and NRC 10 CFR 50 App B process/nuclear SIS compliance")
    p_sis.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_sis.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_sis.add_argument("--policy", type=Path, default=None)
    p_sis.add_argument("--out", type=Path, default=None)
    p_sis.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_sis.set_defaults(func=cli_mod._cmd_iec61511_sis)

    p_cue = sub.add_parser("init-cuelang", help="Scaffold a CUE Lang policy-as-code module running iec61511-sis and audit-gate")
    p_cue.add_argument("--output", type=Path, default=Path("worldflux_gate.cue"))
    p_cue.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_cue.set_defaults(func=cli_mod._cmd_init_cuelang)

    p_reach = sub.add_parser("iso13855-reach", help="Verify ISO 13855:2024 and ANSI/RIA R15.06 safeguard positioning & separation distance")
    p_reach.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_reach.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_reach.add_argument("--policy", type=Path, default=None)
    p_reach.add_argument("--out", type=Path, default=None)
    p_reach.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_reach.set_defaults(func=cli_mod._cmd_iso13855_reach)

    p_opa = sub.add_parser("init-opa", help="Scaffold an Open Policy Agent Rego v1 policy enforcing iso13855-reach and audit-gate")
    p_opa.add_argument("--output", type=Path, default=Path("worldflux_gate.rego"))
    p_opa.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_opa.set_defaults(func=cli_mod._cmd_init_opa)

    p_cfr = sub.add_parser("fda-21cfr11-gamp5", help="Verify FDA 21 CFR Part 11 and ISPE GAMP 5 2nd Ed. biopharma robotics compliance")
    p_cfr.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_cfr.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_cfr.add_argument("--policy", type=Path, default=None)
    p_cfr.add_argument("--out", type=Path, default=None)
    p_cfr.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_cfr.set_defaults(func=cli_mod._cmd_fda_21cfr11_gamp5)

    p_kyv = sub.add_parser("init-kyverno", help="Scaffold a Kyverno ClusterPolicy enforcing fda-21cfr11-gamp5 and audit-gate")
    p_kyv.add_argument("--output", type=Path, default=Path("kyverno-worldflux-policy.yaml"))
    p_kyv.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_kyv.set_defaults(func=cli_mod._cmd_init_kyverno)

    p_espe = sub.add_parser("iec61496-espe", help="Verify IEC 61496-1/-2/-3 safety LiDAR/AOPD and EN ISO 13850 E-Stop compliance")
    p_espe.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_espe.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_espe.add_argument("--policy", type=Path, default=None)
    p_espe.add_argument("--out", type=Path, default=None)
    p_espe.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_espe.set_defaults(func=cli_mod._cmd_iec61496_espe)

    p_b2 = sub.add_parser("init-buck2", help="Scaffold a Meta Buck2 Starlark genrule running iec61496-espe and audit-gate")
    p_b2.add_argument("--output", type=Path, default=Path("BUCK.worldflux"))
    p_b2.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_b2.set_defaults(func=cli_mod._cmd_init_buck2)

    p_pr = sub.add_parser("iec62046-presence", help="Verify IEC/TS 62046:2018 presence-sensing and ISO 13857:2019 reach safety distances")
    p_pr.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_pr.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_pr.add_argument("--policy", type=Path, default=None)
    p_pr.add_argument("--out", type=Path, default=None)
    p_pr.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_pr.set_defaults(func=cli_mod._cmd_iec62046_presence)

    p_jf = sub.add_parser("init-justfile", help="Scaffold a justfile.worldflux runner executing iec62046-presence and audit-gate")
    p_jf.add_argument("--output", type=Path, default=Path("justfile.worldflux"))
    p_jf.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_jf.set_defaults(func=cli_mod._cmd_init_justfile)

    p_c2 = sub.add_parser("iso10218-2-cell", help="Verify ISO 10218-2:2025 robot system integration & collaborative workspace compliance")
    p_c2.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_c2.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_c2.add_argument("--policy", type=Path, default=None)
    p_c2.add_argument("--out", type=Path, default=None)
    p_c2.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_c2.set_defaults(func=cli_mod._cmd_iso10218_2_cell)

    p_sk = sub.add_parser("init-skaffold", help="Scaffold a Google Skaffold Kubernetes verify gate running iso10218-2-cell and audit-gate")
    p_sk.add_argument("--output", type=Path, default=Path("skaffold.worldflux.yaml"))
    p_sk.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_sk.set_defaults(func=cli_mod._cmd_init_skaffold)

    p_ul31 = sub.add_parser("ul3100-amr", help="Verify ANSI/UL 3100 & IEEE 1872.2 automated mobile platform / AMR safety compliance")
    p_ul31.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_ul31.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_ul31.add_argument("--policy", type=Path, default=None)
    p_ul31.add_argument("--out", type=Path, default=None)
    p_ul31.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_ul31.set_defaults(func=cli_mod._cmd_ul3100_amr)

    p_tl = sub.add_parser("init-tilt", help="Scaffold a Tiltfile.worldflux resource running ul3100-amr and audit-gate")
    p_tl.add_argument("--output", type=Path, default=Path("Tiltfile.worldflux"))
    p_tl.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_tl.set_defaults(func=cli_mod._cmd_init_tilt)

    p_ls = sub.add_parser("iso22737-lsad", help="Verify ISO 22737:2021 low-speed automated driving & SAE J3016 L4 shuttle safety")
    p_ls.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_ls.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_ls.add_argument("--policy", type=Path, default=None)
    p_ls.add_argument("--out", type=Path, default=None)
    p_ls.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_ls.set_defaults(func=cli_mod._cmd_iso22737_lsad)

    p_tf = sub.add_parser("init-taskfile", help="Scaffold a Taskfile.worldflux.yml runner executing iso22737-lsad and audit-gate")
    p_tf.add_argument("--output", type=Path, default=Path("Taskfile.worldflux.yml"))
    p_tf.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_tf.set_defaults(func=cli_mod._cmd_init_taskfile)

    p_es = sub.add_parser("en-iso-13850-estop", help="Verify EN ISO 13850:2015 emergency stop (Cat 0/Cat 1) and ISO 13851 safe-state")
    p_es.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_es.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_es.add_argument("--policy", type=Path, default=None)
    p_es.add_argument("--out", type=Path, default=None)
    p_es.add_argument("--fail-on-warn", action="store_true")
    p_es.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_es.set_defaults(func=cli_mod._cmd_en_iso_13850_estop)

    p_mk = sub.add_parser("init-makefile", help="Scaffold a Makefile.worldflux runner executing en-iso-13850-estop, audit-gate, and verify")
    p_mk.add_argument("--output", type=Path, default=Path("Makefile.worldflux"))
    p_mk.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_mk.set_defaults(func=cli_mod._cmd_init_makefile)

    p_el = sub.add_parser("iec60204-electrical", help="Verify IEC 60204-1:2016+AMD1:2021 machinery electrical safety and NFPA 79 STO")
    p_el.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_el.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_el.add_argument("--policy", type=Path, default=None)
    p_el.add_argument("--out", type=Path, default=None)
    p_el.add_argument("--fail-on-warn", action="store_true")
    p_el.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_el.set_defaults(func=cli_mod._cmd_iec60204_electrical)

    p_cm = sub.add_parser("init-cmake", help="Scaffold a CMakeLists.worldflux.txt CTest suite executing iec60204-electrical and audit-gate")
    p_cm.add_argument("--output", type=Path, default=Path("CMakeLists.worldflux.txt"))
    p_cm.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_cm.set_defaults(func=cli_mod._cmd_init_cmake)

    p_ig = sub.add_parser("iso13857-guards", help="Verify ISO 13857:2019 upper/lower limb reach distances and ISO 14120 physical guards")
    p_ig.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_ig.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_ig.add_argument("--policy", type=Path, default=None)
    p_ig.add_argument("--out", type=Path, default=None)
    p_ig.add_argument("--fail-on-warn", action="store_true")
    p_ig.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_ig.set_defaults(func=cli_mod._cmd_iso13857_guards)

    p_mn = sub.add_parser("init-meson", help="Scaffold a meson.worldflux.build Meson/Ninja suite executing iso13857-guards and audit-gate")
    p_mn.add_argument("--output", type=Path, default=Path("meson.worldflux.build"))
    p_mn.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_mn.set_defaults(func=cli_mod._cmd_init_meson)

    p_il = sub.add_parser("iso14119-interlocks", help="Verify ISO 14119 guard interlocking devices and ANSI B11.19 safeguarding")
    p_il.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_il.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_il.add_argument("--policy", type=Path, default=None)
    p_il.add_argument("--out", type=Path, default=None)
    p_il.add_argument("--fail-on-warn", action="store_true")
    p_il.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_il.set_defaults(func=cli_mod._cmd_iso14119_interlocks)

    p_sc = sub.add_parser("init-scons", help="Scaffold a SConstruct.worldflux SCons build runner executing iso14119-interlocks and audit-gate")
    p_sc.add_argument("--output", type=Path, default=Path("SConstruct.worldflux"))
    p_sc.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_sc.set_defaults(func=cli_mod._cmd_init_scons)

    p_th = sub.add_parser("iso13851-twohand", help="Verify ISO 13851:2019 two-hand control devices and IEC 61310-1 safety signaling")
    p_th.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_th.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_th.add_argument("--policy", type=Path, default=None)
    p_th.add_argument("--out", type=Path, default=None)
    p_th.add_argument("--fail-on-warn", action="store_true")
    p_th.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_th.set_defaults(func=cli_mod._cmd_iso13851_twohand)

    p_cn = sub.add_parser("init-conan", help="Scaffold a Conan 2.0 conanfile.worldflux.py running iso13851-twohand and audit-gate")
    p_cn.add_argument("--output", type=Path, default=Path("conanfile.worldflux.py"))
    p_cn.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_cn.set_defaults(func=cli_mod._cmd_init_conan)

    p_st = sub.add_parser("iec61800-5-2-sto", help="Verify IEC 61800-5-2 power drive safety functions (STO, SS1, SLS, SLP)")
    p_st.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_st.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_st.add_argument("--policy", type=Path, default=None)
    p_st.add_argument("--out", type=Path, default=None)
    p_st.add_argument("--fail-on-warn", action="store_true")
    p_st.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_st.set_defaults(func=cli_mod._cmd_iec61800_5_2_sto)

    p_vp = sub.add_parser("init-vcpkg", help="Scaffold a vcpkg.worldflux.json C++ manifest executing iec61800-5-2-sto and audit-gate")
    p_vp.add_argument("--output", type=Path, default=Path("vcpkg.worldflux.json"))
    p_vp.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_vp.set_defaults(func=cli_mod._cmd_init_vcpkg)

    p_im = sub.add_parser("iso11161-ims", help="Verify ISO 11161 Integrated Manufacturing Systems (IMS) multi-robot zone safety")
    p_im.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_im.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_im.add_argument("--policy", type=Path, default=None)
    p_im.add_argument("--out", type=Path, default=None)
    p_im.add_argument("--fail-on-warn", action="store_true")
    p_im.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_im.set_defaults(func=cli_mod._cmd_iso11161_ims)

    p_cg = sub.add_parser("init-cargo", help="Scaffold a Cargo.worldflux.toml Rust robotics workspace gate executing iso11161-ims")
    p_cg.add_argument("--output", type=Path, default=Path("Cargo.worldflux.toml"))
    p_cg.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_cg.set_defaults(func=cli_mod._cmd_init_cargo)

    p_ic = sub.add_parser("iso13854-crush", help="Verify ISO 13854:2017 minimum crushing gaps (finger/hand/arm/head/body)")
    p_ic.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_ic.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_ic.add_argument("--policy", type=Path, default=None)
    p_ic.add_argument("--out", type=Path, default=None)
    p_ic.add_argument("--fail-on-warn", action="store_true")
    p_ic.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_ic.set_defaults(func=cli_mod._cmd_iso13854_crush)

    p_cc = sub.add_parser("init-colcon", help="Scaffold a ROS 2 colcon.worldflux.meta gate executing iso13854-crush")
    p_cc.add_argument("--output", type=Path, default=Path("colcon.worldflux.meta"))
    p_cc.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_cc.set_defaults(func=cli_mod._cmd_init_colcon)

    p_ps = sub.add_parser("iso13856-pspd", help="Verify ISO 13856-1/-2/-3 pressure-sensitive mats, edges & bumpers")
    p_ps.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_ps.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_ps.add_argument("--policy", type=Path, default=None)
    p_ps.add_argument("--out", type=Path, default=None)
    p_ps.add_argument("--fail-on-warn", action="store_true")
    p_ps.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_ps.set_defaults(func=cli_mod._cmd_iso13856_pspd)

    p_px = sub.add_parser("init-pixi", help="Scaffold a RoboStack pixi.worldflux.toml workspace gate executing iso13856-pspd")
    p_px.add_argument("--output", type=Path, default=Path("pixi.worldflux.toml"))
    p_px.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_px.set_defaults(func=cli_mod._cmd_init_pixi)

    p_su = sub.add_parser("iso14118-startup", help="Verify ISO 14118:2017 prevention of unexpected start-up")
    p_su.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_su.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_su.add_argument("--policy", type=Path, default=None)
    p_su.add_argument("--out", type=Path, default=None)
    p_su.add_argument("--fail-on-warn", action="store_true")
    p_su.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_su.set_defaults(func=cli_mod._cmd_iso14118_startup)

    p_uv = sub.add_parser("init-uv", help="Scaffold an Astral uv.worldflux.toml Python robotics gate executing iso14118-startup")
    p_uv.add_argument("--output", type=Path, default=Path("uv.worldflux.toml"))
    p_uv.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_uv.set_defaults(func=cli_mod._cmd_init_uv)

    p_v2 = sub.add_parser("iso13849-2-valid", help="Verify ISO 13849-2:2012 SRP/CS validation and fault-exclusion evidence")
    p_v2.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_v2.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_v2.add_argument("--policy", type=Path, default=None)
    p_v2.add_argument("--out", type=Path, default=None)
    p_v2.add_argument("--fail-on-warn", action="store_true")
    p_v2.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_v2.set_defaults(func=cli_mod._cmd_iso13849_2_valid)

    p_po = sub.add_parser("init-poetry", help="Scaffold a Python Poetry poetry.worldflux.toml gate executing iso13849-2-valid")
    p_po.add_argument("--output", type=Path, default=Path("poetry.worldflux.toml"))
    p_po.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_po.set_defaults(func=cli_mod._cmd_init_poetry)

    p_hw = sub.add_parser("iec61508-2-hw", help="Verify IEC 61508-2:2010 hardware architectural constraints (HFT & SFF)")
    p_hw.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_hw.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_hw.add_argument("--policy", type=Path, default=None)
    p_hw.add_argument("--out", type=Path, default=None)
    p_hw.add_argument("--fail-on-warn", action="store_true")
    p_hw.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_hw.set_defaults(func=cli_mod._cmd_iec61508_2_hw)

    p_ht = sub.add_parser("init-hatch", help="Scaffold a PyPA hatch.worldflux.toml gate executing iec61508-2-hw")
    p_ht.add_argument("--output", type=Path, default=Path("hatch.worldflux.toml"))
    p_ht.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_ht.set_defaults(func=cli_mod._cmd_init_hatch)

    p_em = sub.add_parser("iec61000-emc", help="Verify IEC 61000-6-2/-6-4 industrial EMC immunity & sensor fallback")
    p_em.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_em.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_em.add_argument("--policy", type=Path, default=None)
    p_em.add_argument("--out", type=Path, default=None)
    p_em.add_argument("--fail-on-warn", action="store_true")
    p_em.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_em.set_defaults(func=cli_mod._cmd_iec61000_emc)

    p_pm = sub.add_parser("init-pdm", help="Scaffold a Python PDM pdm.worldflux.toml gate executing iec61000-emc")
    p_pm.add_argument("--output", type=Path, default=Path("pdm.worldflux.toml"))
    p_pm.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_pm.set_defaults(func=cli_mod._cmd_init_pdm)

    p_bm = sub.add_parser("iec62619-bms", help="Verify IEC 62619:2022 industrial lithium battery & BMS safety interlocks")
    p_bm.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_bm.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_bm.add_argument("--policy", type=Path, default=None)
    p_bm.add_argument("--out", type=Path, default=None)
    p_bm.add_argument("--fail-on-warn", action="store_true")
    p_bm.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_bm.set_defaults(func=cli_mod._cmd_iec62619_bms)

    p_cn = sub.add_parser("init-conda", help="Scaffold a conda.worldflux.yml Conda/Mamba gate executing iec62619-bms")
    p_cn.add_argument("--output", type=Path, default=Path("conda.worldflux.yml"))
    p_cn.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_cn.set_defaults(func=cli_mod._cmd_init_conda)

    p_md = sub.add_parser("iso22166-mod", help="Verify ISO 22166-1/-201 modular service robotics interface safety")
    p_md.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_md.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_md.add_argument("--policy", type=Path, default=None)
    p_md.add_argument("--out", type=Path, default=None)
    p_md.add_argument("--fail-on-warn", action="store_true")
    p_md.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_md.set_defaults(func=cli_mod._cmd_iso22166_mod)

    p_sp = sub.add_parser("init-spack", help="Scaffold a spack.worldflux.yaml Spack HPC gate executing iso22166-mod")
    p_sp.add_argument("--output", type=Path, default=Path("spack.worldflux.yaml"))
    p_sp.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_sp.set_defaults(func=cli_mod._cmd_init_spack)

    p_pf = sub.add_parser("iso18646-perf", help="Verify ISO 18646-1/-2/-3/-4 service robot performance & navigation safety")
    p_pf.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_pf.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_pf.add_argument("--policy", type=Path, default=None)
    p_pf.add_argument("--out", type=Path, default=None)
    p_pf.add_argument("--fail-on-warn", action="store_true")
    p_pf.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_pf.set_defaults(func=cli_mod._cmd_iso18646_perf)

    p_eb = sub.add_parser("init-easybuild", help=f"Scaffold a worldflux-{cli_mod.__version__}.eb EasyBuild HPC gate executing iso18646-perf")
    p_eb.add_argument("--output", type=Path, default=Path(f"worldflux-{cli_mod.__version__}.eb"))
    p_eb.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_eb.set_defaults(func=cli_mod._cmd_init_easybuild)

    p_2t = sub.add_parser("iso23482-1-test", help="Verify ISO/TR 23482-1:2020 personal care & humanoid safety tests")
    p_2t.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_2t.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_2t.add_argument("--policy", type=Path, default=None)
    p_2t.add_argument("--out", type=Path, default=None)
    p_2t.add_argument("--fail-on-warn", action="store_true")
    p_2t.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_2t.set_defaults(func=cli_mod._cmd_iso23482_1_test)

    p_gx = sub.add_parser("init-guix", help="Scaffold a guix.worldflux.scm GNU Guix gate executing iso23482-1-test")
    p_gx.add_argument("--output", type=Path, default=Path("guix.worldflux.scm"))
    p_gx.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_gx.set_defaults(func=cli_mod._cmd_init_guix)

    p_61 = sub.add_parser("iec60601-med", help="Verify IEC 60601-1 / IEC 80601-2-77 surgical robotics basic safety")
    p_61.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_61.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_61.add_argument("--policy", type=Path, default=None)
    p_61.add_argument("--out", type=Path, default=None)
    p_61.add_argument("--fail-on-warn", action="store_true")
    p_61.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_61.set_defaults(func=cli_mod._cmd_iec60601_med)

    p_fp = sub.add_parser("init-flatpak", help="Scaffold an ai.worldflux.SafetyGate.yml Flatpak sandbox gate")
    p_fp.add_argument("--output", type=Path, default=Path("ai.worldflux.SafetyGate.yml"))
    p_fp.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_fp.set_defaults(func=cli_mod._cmd_init_flatpak)

    p_15 = sub.add_parser("iso15066-bio", help="Verify ISO/TS 15066:2016 Annex A biomechanical PFL contact safety")
    p_15.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_15.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_15.add_argument("--policy", type=Path, default=None)
    p_15.add_argument("--out", type=Path, default=None)
    p_15.add_argument("--fail-on-warn", action="store_true")
    p_15.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_15.set_defaults(func=cli_mod._cmd_iso15066_bio)

    p_ap = sub.add_parser("init-apptainer", help="Scaffold a worldflux.apptainer.def Apptainer HPC container gate")
    p_ap.add_argument("--output", type=Path, default=Path("worldflux.apptainer.def"))
    p_ap.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_ap.set_defaults(func=cli_mod._cmd_init_apptainer)

    p_b5 = sub.add_parser("ansi-b56-5", help="Verify ANSI/ITSDF B56.5-2019 driverless AGV & autonomous forklift safety")
    p_b5.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_b5.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_b5.add_argument("--policy", type=Path, default=None)
    p_b5.add_argument("--out", type=Path, default=None)
    p_b5.add_argument("--fail-on-warn", action="store_true")
    p_b5.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_b5.set_defaults(func=cli_mod._cmd_ansi_b56_5)

    p_pd = sub.add_parser("init-podman", help="Scaffold a podman-worldflux.container Rootless Podman Quadlet gate")
    p_pd.add_argument("--output", type=Path, default=Path("podman-worldflux.container"))
    p_pd.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_pd.set_defaults(func=cli_mod._cmd_init_podman)

    p_13 = sub.add_parser("iso13849-cat4", help="Verify ISO 13849-1/-2 Category 4 dual-channel diagnostic coverage (DC >= 99 percent) & MTTFd")
    p_13.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_13.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_13.add_argument("--policy", type=Path, default=None)
    p_13.add_argument("--out", type=Path, default=None)
    p_13.add_argument("--fail-on-warn", action="store_true")
    p_13.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_13.set_defaults(func=cli_mod._cmd_iso13849_cat4)

    p_lm = sub.add_parser("init-lima", help="Scaffold a worldflux.lima.yaml zero-egress Lima micro-VM robotics CI gate")
    p_lm.add_argument("--output", type=Path, default=Path("worldflux.lima.yaml"))
    p_lm.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_lm.set_defaults(func=cli_mod._cmd_init_lima)

    p_25 = sub.add_parser("iso10218-2-2025", help="Verify ISO 10218-2:2025 industrial robot integrator commissioning safety")
    p_25.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_25.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_25.add_argument("--policy", type=Path, default=None)
    p_25.add_argument("--out", type=Path, default=None)
    p_25.add_argument("--fail-on-warn", action="store_true")
    p_25.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_25.set_defaults(func=cli_mod._cmd_iso10218_2_2025)

    p_fc = sub.add_parser("init-firecracker", help="Scaffold a worldflux.firecracker.json zero-egress Firecracker KVM micro-VM gate")
    p_fc.add_argument("--output", type=Path, default=Path("worldflux.firecracker.json"))
    p_fc.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_fc.set_defaults(func=cli_mod._cmd_init_firecracker)

    p_22 = sub.add_parser("iso22737-2025", help="Verify ISO 22737:2021/2025 LSAD campus & delivery fleet safety")
    p_22.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_22.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_22.add_argument("--policy", type=Path, default=None)
    p_22.add_argument("--out", type=Path, default=None)
    p_22.add_argument("--fail-on-warn", action="store_true")
    p_22.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_22.set_defaults(func=cli_mod._cmd_iso22737_2025)

    p_gv = sub.add_parser("init-gvisor", help="Scaffold a worldflux.gvisor.json zero-egress OCI gVisor runsc gate")
    p_gv.add_argument("--output", type=Path, default=Path("worldflux.gvisor.json"))
    p_gv.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_gv.set_defaults(func=cli_mod._cmd_init_gvisor)

    p_k3 = sub.add_parser("iec62443-3-3", help="Verify IEC 62443-3-3 ICS SL-3/SL-4 security requirements")
    p_k3.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_k3.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_k3.add_argument("--policy", type=Path, default=None)
    p_k3.add_argument("--out", type=Path, default=None)
    p_k3.add_argument("--fail-on-warn", action="store_true")
    p_k3.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_k3.set_defaults(func=cli_mod._cmd_iec62443_3_3)

    p_kt = sub.add_parser("init-kata", help="Scaffold a worldflux.kata.yaml zero-egress Kata Containers kata-qemu Pod gate")
    p_kt.add_argument("--output", type=Path, default=Path("worldflux.kata.yaml"))
    p_kt.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_kt.set_defaults(func=cli_mod._cmd_init_kata)

    p_ag = sub.add_parser("iso25119-agpl", help="Verify ISO 25119 agricultural & forestry autonomy AgPL-d/e safety")
    p_ag.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_ag.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_ag.add_argument("--policy", type=Path, default=None)
    p_ag.add_argument("--out", type=Path, default=None)
    p_ag.add_argument("--fail-on-warn", action="store_true")
    p_ag.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_ag.set_defaults(func=cli_mod._cmd_iso25119_agpl)

    p_cl = sub.add_parser("init-colima", help="Scaffold a worldflux.colima.yaml zero-egress Colima micro-VM gate")
    p_cl.add_argument("--output", type=Path, default=Path("worldflux.colima.yaml"))
    p_cl.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_cl.set_defaults(func=cli_mod._cmd_init_colima)

    p_n6 = sub.add_parser("nist-ai-600-1", help="Verify NIST AI 600-1 GenAI & Physical VLA risk management profile")
    p_n6.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_n6.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_n6.add_argument("--policy", type=Path, default=None)
    p_n6.add_argument("--out", type=Path, default=None)
    p_n6.add_argument("--fail-on-warn", action="store_true")
    p_n6.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_n6.set_defaults(func=cli_mod._cmd_nist_ai_600_1)

    p_ob = sub.add_parser("init-orbstack", help="Scaffold a worldflux.orbstack.yml zero-egress OrbStack Linux VM gate")
    p_ob.add_argument("--output", type=Path, default=Path("worldflux.orbstack.yml"))
    p_ob.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_ob.set_defaults(func=cli_mod._cmd_init_orbstack)

    p_i79 = sub.add_parser("ieee-7009", help="Verify IEEE 7009-2024 fail-safe design of autonomous systems")
    p_i79.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_i79.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_i79.add_argument("--policy", type=Path, default=None)
    p_i79.add_argument("--out", type=Path, default=None)
    p_i79.add_argument("--fail-on-warn", action="store_true")
    p_i79.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_i79.set_defaults(func=cli_mod._cmd_ieee_7009)

    p_rd = sub.add_parser("init-rancher", help="Scaffold a worldflux.rancher.yaml zero-egress Rancher Desktop gate")
    p_rd.add_argument("--output", type=Path, default=Path("worldflux.rancher.yaml"))
    p_rd.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_rd.set_defaults(func=cli_mod._cmd_init_rancher)

    p_23894 = sub.add_parser("iso-23894", help="Verify ISO/IEC 23894:2023 Artificial Intelligence risk management guidance")
    p_23894.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_23894.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_23894.add_argument("--policy", type=Path, default=None)
    p_23894.add_argument("--out", type=Path, default=None)
    p_23894.add_argument("--fail-on-warn", action="store_true")
    p_23894.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_23894.set_defaults(func=cli_mod._cmd_iso_23894)

    p_mp = sub.add_parser("init-multipass", help="Scaffold a worldflux.multipass.yaml zero-egress Ubuntu Multipass cloud-init VM gate")
    p_mp.add_argument("--output", type=Path, default=Path("worldflux.multipass.yaml"))
    p_mp.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_mp.set_defaults(func=cli_mod._cmd_init_multipass)

    p_sae = sub.add_parser("sae-j3018", help="Verify SAE J3018:2020 on-road testing guidelines for prototype ADS")
    p_sae.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_sae.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_sae.add_argument("--policy", type=Path, default=None)
    p_sae.add_argument("--out", type=Path, default=None)
    p_sae.add_argument("--fail-on-warn", action="store_true")
    p_sae.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_sae.set_defaults(func=cli_mod._cmd_sae_j3018)

    p_fn = sub.add_parser("init-finch", help="Scaffold a worldflux.finch.yaml zero-egress AWS Finch gate")
    p_fn.add_argument("--output", type=Path, default=Path("worldflux.finch.yaml"))
    p_fn.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_fn.set_defaults(func=cli_mod._cmd_init_finch)

    p_i629 = sub.add_parser("iec-62998-1", help="Verify IEC 62998-1:2019 3D LiDAR/Radar/Vision safety sensors")
    p_i629.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_i629.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_i629.add_argument("--policy", type=Path, default=None)
    p_i629.add_argument("--out", type=Path, default=None)
    p_i629.add_argument("--fail-on-warn", action="store_true")
    p_i629.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_i629.set_defaults(func=cli_mod._cmd_iec_62998_1)

    p_inc = sub.add_parser("init-incus", help="Scaffold a worldflux.incus.yaml zero-egress Linux Incus profile")
    p_inc.add_argument("--output", type=Path, default=Path("worldflux.incus.yaml"))
    p_inc.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_inc.set_defaults(func=cli_mod._cmd_init_incus)

    p_ul1998 = sub.add_parser("ul-1998", help="Verify ANSI/UL 1998:2018 software in programmable components")
    p_ul1998.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_ul1998.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_ul1998.add_argument("--policy", type=Path, default=None)
    p_ul1998.add_argument("--out", type=Path, default=None)
    p_ul1998.add_argument("--fail-on-warn", action="store_true")
    p_ul1998.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_ul1998.set_defaults(func=cli_mod._cmd_ul_1998)

    p_db = sub.add_parser("init-distrobox", help="Scaffold a worldflux.distrobox.ini zero-egress Distrobox manifest")
    p_db.add_argument("--output", type=Path, default=Path("worldflux.distrobox.ini"))
    p_db.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_db.set_defaults(func=cli_mod._cmd_init_distrobox)

    p_r15 = sub.add_parser("ansi-ria-r15-06", help="Verify ANSI/RIA R15.06-2012 / ANSI/A3 R15.06-2025 industrial robot & OSHA safety")
    p_r15.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_r15.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_r15.add_argument("--policy", type=Path, default=None)
    p_r15.add_argument("--out", type=Path, default=None)
    p_r15.add_argument("--fail-on-warn", action="store_true")
    p_r15.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_r15.set_defaults(func=cli_mod._cmd_ansi_ria_r15_06)

    p_dev = sub.add_parser("init-devcontainer", help="Scaffold a zero-egress .devcontainer/devcontainer.json VS Code gate")
    p_dev.add_argument("--out", "--output", dest="output", type=Path, default=Path(".devcontainer/devcontainer.json"))
    p_dev.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_dev.add_argument("--force", action="store_true", help="Overwrite existing devcontainer.json")
    p_dev.set_defaults(func=cli_mod._cmd_init_devcontainer)

    p_csa = sub.add_parser("csa-z434", help="Verify CSA Z434-14/25 Canadian industrial robot & collaborative safety")
    p_csa.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_csa.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_csa.add_argument("--policy", type=Path, default=None)
    p_csa.add_argument("--out", type=Path, default=None)
    p_csa.add_argument("--fail-on-warn", action="store_true")
    p_csa.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_csa.set_defaults(func=cli_mod._cmd_csa_z434)

    p_dbox = sub.add_parser("init-devbox", help="Scaffold a zero-egress devbox.json Jetify Devbox robotics gate")
    p_dbox.add_argument("--out", "--output", dest="output", type=Path, default=Path("devbox.json"))
    p_dbox.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_dbox.add_argument("--force", action="store_true", help="Overwrite existing devbox.json")
    p_dbox.set_defaults(func=cli_mod._cmd_init_devbox)

    p_jis = sub.add_parser("jis-b-8445", help="Verify JIS B 8445 / JIS B 8446 Japanese personal care & industrial robotics safety")
    p_jis.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_jis.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_jis.add_argument("--policy", type=Path, default=None)
    p_jis.add_argument("--out", type=Path, default=None)
    p_jis.add_argument("--fail-on-warn", action="store_true")
    p_jis.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_jis.set_defaults(func=cli_mod._cmd_jis_b_8445)

    p_flox = sub.add_parser("init-flox", help="Scaffold a zero-egress .flox/env/manifest.toml Flox Nix robotics gate")
    p_flox.add_argument("--out", "--output", dest="output", type=Path, default=Path(".flox/env/manifest.toml"))
    p_flox.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_flox.add_argument("--force", action="store_true", help="Overwrite existing manifest.toml")
    p_flox.set_defaults(func=cli_mod._cmd_init_flox)

    p_en1175 = sub.add_parser("en-1175", help="Verify EN 1175:2020 EU industrial truck & autonomous forklift electrical safety")
    p_en1175.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_en1175.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_en1175.add_argument("--policy", type=Path, default=None)
    p_en1175.add_argument("--out", type=Path, default=None)
    p_en1175.add_argument("--fail-on-warn", action="store_true")
    p_en1175.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_en1175.set_defaults(func=cli_mod._cmd_en_1175)

    p_mise = sub.add_parser("init-mise", help="Scaffold a zero-egress mise.toml mise-en-place robotics safety gate")
    p_mise.add_argument("--out", "--output", dest="output", type=Path, default=Path("mise.toml"))
    p_mise.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_mise.add_argument("--force", action="store_true", help="Overwrite existing mise.toml")
    p_mise.set_defaults(func=cli_mod._cmd_init_mise)

    p_gb = sub.add_parser("gb-11291-2", help="Verify GB 11291.2 / GB 11291.1 APAC industrial & humanoid robot safety")
    p_gb.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_gb.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_gb.add_argument("--policy", type=Path, default=None)
    p_gb.add_argument("--out", type=Path, default=None)
    p_gb.add_argument("--fail-on-warn", action="store_true")
    p_gb.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_gb.set_defaults(func=cli_mod._cmd_gb_11291_2)

    p_direnv = sub.add_parser("init-direnv", help="Scaffold a zero-egress .envrc direnv robotics safety shell gate")
    p_direnv.add_argument("--out", "--output", dest="output", type=Path, default=Path(".envrc"))
    p_direnv.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_direnv.add_argument("--force", action="store_true", help="Overwrite existing .envrc")
    p_direnv.set_defaults(func=cli_mod._cmd_init_direnv)

    p_ks = sub.add_parser("ks-b-7305", help="Verify KS B 7305 / KS B ISO 10218 Korea robotics & KOSHA safety")
    p_ks.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_ks.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_ks.add_argument("--policy", type=Path, default=None)
    p_ks.add_argument("--out", type=Path, default=None)
    p_ks.add_argument("--fail-on-warn", action="store_true")
    p_ks.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_ks.set_defaults(func=cli_mod._cmd_ks_b_7305)

    p_asdf = sub.add_parser("init-asdf", help="Scaffold a zero-egress .tool-versions asdf polyglot robotics gate")
    p_asdf.add_argument("--out", "--output", dest="output", type=Path, default=Path(".tool-versions"))
    p_asdf.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_asdf.add_argument("--force", action="store_true", help="Overwrite existing .tool-versions")
    p_asdf.set_defaults(func=cli_mod._cmd_init_asdf)

    p_asnzs = sub.add_parser("as-nzs-4024-3301", help="Verify AS/NZS 4024.3301:2017 ANZ robotics conformity")
    p_asnzs.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_asnzs.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_asnzs.add_argument("--policy", type=Path, default=None)
    p_asnzs.add_argument("--out", type=Path, default=None)
    p_asnzs.add_argument("--fail-on-warn", action="store_true")
    p_asnzs.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_asnzs.set_defaults(func=cli_mod._cmd_as_nzs_4024_3301)

    p_vfox = sub.add_parser("init-vfox", help="Scaffold a zero-egress .vfox.toml cross-platform robotics CI gate")
    p_vfox.add_argument("--out", "--output", dest="output", type=Path, default=Path(".vfox.toml"))
    p_vfox.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_vfox.add_argument("--force", action="store_true", help="Overwrite existing .vfox.toml")
    p_vfox.set_defaults(func=cli_mod._cmd_init_vfox)

    p_bs = sub.add_parser("bs-8611-2023", help="Verify BS 8611:2023 BSI Ethical Robotics & Harm Prevention")
    p_bs.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_bs.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_bs.add_argument("--policy", type=Path, default=None)
    p_bs.add_argument("--out", type=Path, default=None)
    p_bs.add_argument("--fail-on-warn", action="store_true")
    p_bs.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_bs.set_defaults(func=cli_mod._cmd_bs_8611_2023)

    p_proto = sub.add_parser("init-proto", help="Scaffold a zero-egress .prototools moonrepo proto robotics gate")
    p_proto.add_argument("--out", "--output", dest="output", type=Path, default=Path(".prototools"))
    p_proto.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_proto.add_argument("--force", action="store_true", help="Overwrite existing .prototools")
    p_proto.set_defaults(func=cli_mod._cmd_init_proto)

    p_din = sub.add_parser("din-en-iso-10218-1", help="Verify DIN EN ISO 10218-1:2025 / DGUV 209-074 DACH robotics conformity")
    p_din.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_din.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_din.add_argument("--policy", type=Path, default=None)
    p_din.add_argument("--out", type=Path, default=None)
    p_din.add_argument("--fail-on-warn", action="store_true")
    p_din.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_din.set_defaults(func=cli_mod._cmd_din_en_iso_10218_1)

    p_hermit = sub.add_parser("init-hermit", help="Scaffold a zero-egress worldflux.hermit.hcl Cash App Hermit gate")
    p_hermit.add_argument("--out", "--output", dest="output", type=Path, default=Path("worldflux.hermit.hcl"))
    p_hermit.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_hermit.add_argument("--force", action="store_true", help="Overwrite existing worldflux.hermit.hcl")
    p_hermit.set_defaults(func=cli_mod._cmd_init_hermit)

    p_nf = sub.add_parser("nf-en-iso-10218-2", help="Verify NF EN ISO 10218-2:2025 / INRS ED 6319 French robot cell conformity")
    p_nf.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_nf.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_nf.add_argument("--policy", type=Path, default=None)
    p_nf.add_argument("--out", type=Path, default=None)
    p_nf.add_argument("--fail-on-warn", action="store_true")
    p_nf.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_nf.set_defaults(func=cli_mod._cmd_nf_en_iso_10218_2)

    p_pkgx = sub.add_parser("init-pkgx", help="Scaffold a zero-egress pkgx.yaml polyglot robotics safety gate")
    p_pkgx.add_argument("--out", "--output", dest="output", type=Path, default=Path("pkgx.yaml"))
    p_pkgx.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_pkgx.add_argument("--force", action="store_true", help="Overwrite existing pkgx.yaml")
    p_pkgx.set_defaults(func=cli_mod._cmd_init_pkgx)

    p_uni = sub.add_parser("uni-en-iso-13482", help="Verify UNI EN ISO 13482:2014/2025 / INAIL personal care robot safety")
    p_uni.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_uni.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_uni.add_argument("--policy", type=Path, default=None)
    p_uni.add_argument("--out", type=Path, default=None)
    p_uni.add_argument("--fail-on-warn", action="store_true")
    p_uni.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_uni.set_defaults(func=cli_mod._cmd_uni_en_iso_13482)

    p_aqua = sub.add_parser("init-aqua", help="Scaffold a zero-egress aqua.yaml aquaproj checksum robotics gate")
    p_aqua.add_argument("--out", "--output", dest="output", type=Path, default=Path("aqua.yaml"))
    p_aqua.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_aqua.add_argument("--force", action="store_true", help="Overwrite existing aqua.yaml")
    p_aqua.set_defaults(func=cli_mod._cmd_init_aqua)

    p_abnt = sub.add_parser("abnt-nbr-iso-10218", help="Verify ABNT NBR ISO 10218 & NR-12 LATAM robotics conformity")
    p_abnt.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_abnt.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_abnt.add_argument("--policy", type=Path, default=None)
    p_abnt.add_argument("--out", type=Path, default=None)
    p_abnt.add_argument("--fail-on-warn", action="store_true")
    p_abnt.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_abnt.set_defaults(func=cli_mod._cmd_abnt_nbr_iso_10218)

    p_devenv = sub.add_parser("init-devenv", help="Scaffold a zero-egress devenv.nix Cachix devenv robotics gate")
    p_devenv.add_argument("--out", "--output", dest="output", type=Path, default=Path("devenv.nix"))
    p_devenv.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_devenv.add_argument("--force", action="store_true", help="Overwrite existing devenv.nix")
    p_devenv.set_defaults(func=cli_mod._cmd_init_devenv)

    p_nom = sub.add_parser("nom-004-stps-2020", help="Verify NOM-004-STPS-2020 & NMX-J-ISO-10218 Mexico STPS robotics conformity")
    p_nom.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_nom.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_nom.add_argument("--policy", type=Path, default=None)
    p_nom.add_argument("--out", type=Path, default=None)
    p_nom.add_argument("--fail-on-warn", action="store_true")
    p_nom.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_nom.set_defaults(func=cli_mod._cmd_nom_004_stps_2020)

    p_brew = sub.add_parser("init-brew", help="Scaffold a zero-egress Homebrew Brewfile robotics gate")
    p_brew.add_argument("--out", "--output", dest="output", type=Path, default=Path("Brewfile"))
    p_brew.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_brew.add_argument("--force", action="store_true", help="Overwrite existing Brewfile")
    p_brew.set_defaults(func=cli_mod._cmd_init_brew)

    p_bis = sub.add_parser("bis-is-16818", help="Verify BIS IS 16818 & IS/ISO 10218 India industrial robotics conformity")
    p_bis.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_bis.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_bis.add_argument("--policy", type=Path, default=None)
    p_bis.add_argument("--out", type=Path, default=None)
    p_bis.add_argument("--fail-on-warn", action="store_true")
    p_bis.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_bis.set_defaults(func=cli_mod._cmd_bis_is_16818)

    p_winget = sub.add_parser("init-winget", help="Scaffold a zero-egress Windows WinGet DSC YAML robotics gate")
    p_winget.add_argument("--out", "--output", dest="output", type=Path, default=Path("worldflux.winget.dsc.yaml"))
    p_winget.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_winget.add_argument("--force", action="store_true", help="Overwrite existing worldflux.winget.dsc.yaml")
    p_winget.set_defaults(func=cli_mod._cmd_init_winget)

    p_gso = sub.add_parser("gso-iso-10218", help="Verify GSO ISO 10218 & MoIAT UAE/GCC sovereign robotics conformity")
    p_gso.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_gso.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_gso.add_argument("--policy", type=Path, default=None)
    p_gso.add_argument("--out", type=Path, default=None)
    p_gso.add_argument("--fail-on-warn", action="store_true")
    p_gso.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_gso.set_defaults(func=cli_mod._cmd_gso_iso_10218)

    p_scoop = sub.add_parser("init-scoop", help="Scaffold a zero-egress Windows Scoop JSON manifest robotics gate")
    p_scoop.add_argument("--out", "--output", dest="output", type=Path, default=Path("worldflux-cli.scoop.json"))
    p_scoop.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_scoop.add_argument("--force", action="store_true", help="Overwrite existing worldflux-cli.scoop.json")
    p_scoop.set_defaults(func=cli_mod._cmd_init_scoop)

    p_ss = sub.add_parser("ss-624", help="Verify SS 624 / EnterpriseSG MOM Singapore robotics conformity")
    p_ss.add_argument("input", type=Path, help="Input trajectory (.mcap / .json)")
    p_ss.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_ss.add_argument("--policy", type=Path, default=None)
    p_ss.add_argument("--out", type=Path, default=None)
    p_ss.add_argument("--fail-on-warn", action="store_true")
    p_ss.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_ss.set_defaults(func=cli_mod._cmd_ss_624)

    p_tr130 = sub.add_parser("ss-tr-130", help="Indicative SS TR 130 Singapore Autonomous / Physical AI Robotics telemetry pre-check")
    p_tr130.add_argument("input", type=Path, help="Input trajectory (.mcap / .db3 / .bag / .parquet / .jsonl / .csv / .json)")
    p_tr130.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_tr130.add_argument("--policy", type=Path, default=None)
    p_tr130.add_argument("--urdf", type=Path, default=None, help="Optional URDF/MJCF/config file for Domain 5.2 joint limit checks")
    p_tr130.add_argument("--out", type=Path, default=None)
    p_tr130.add_argument("--fail-on-warn", action="store_true")
    p_tr130.add_argument("--ignore-non-kinematic", action="store_true")
    p_tr130.add_argument("--format", choices=("text", "json", "markdown"), default="json")
    p_tr130.set_defaults(func=cli_mod._cmd_ss_tr_130)

    p_choco = sub.add_parser("init-choco", help="Scaffold a zero-egress Windows Chocolatey NuSpec XML robotics gate")
    p_choco.add_argument("--out", "--output", dest="output", type=Path, default=Path("worldflux-cli.nuspec"))
    p_choco.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_choco.add_argument("--force", action="store_true", help="Overwrite existing worldflux-cli.nuspec")
    p_choco.set_defaults(func=cli_mod._cmd_init_choco)

    p_doc = sub.add_parser("doctor", help="Check runtime health and run offline self-test")
    p_doc.set_defaults(func=cli_mod._cmd_doctor)

    p_mg = sub.add_parser(
        "mod-gate",
        help="EU 2023/1230 Art. 3(16) & ANSI/A3 R15.08-3 Substantial Modification Gate + silent-failure detector",
    )
    p_mg.add_argument("baseline", type=Path, help="Released baseline rollout (.mcap / .jsonl / .json)")
    p_mg.add_argument("candidate", type=Path, help="PR candidate rollout (.mcap / .jsonl / .json)")
    p_mg.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_mg.add_argument("--policy", type=Path, default=None)
    p_mg.add_argument("--mass-kg", type=_positive_finite, default=85.0, help="Baseline robot mass in kg for kinetic energy check")
    p_mg.add_argument("--candidate-mass-kg", type=_positive_finite, default=None, help="Optional candidate robot mass in kg if payload/chassis changed")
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
    p_mg.set_defaults(func=cli_mod._cmd_mod_gate)

    p_vmg = sub.add_parser(
        "verify-mod-gate",
        help="Verify canonical SHA-256 integrity of an exported 10-year EU 2023/1230 mod-gate receipt JSON (unsigned digest check)",
    )
    p_vmg.add_argument("receipt", type=Path, help="Exported EU 2023/1230 mod-gate JSON receipt path")
    p_vmg.add_argument("--format", choices=("text", "json"), default="text")
    p_vmg.set_defaults(func=cli_mod._cmd_verify_mod_gate)

    p_cd = sub.add_parser(
        "client-deliverable",
        help="Generate complete 6-file 48-hour client safety deliverable pack (summary, HTML audit, EU 2023/1230 dossier, hard-negatives, manifest)",
    )
    p_cd.add_argument("input", type=Path, help="Prospect trajectory log (.mcap / .jsonl / .json)")
    p_cd.add_argument("--company", required=True, help="Prospect company name")
    p_cd.add_argument("--baseline", type=Path, default=None, help="Optional baseline rollout for delta comparison")
    p_cd.add_argument("--out-dir", type=Path, default=Path("worldflux_48h_deliverable"))
    p_cd.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None)
    p_cd.add_argument("--policy", type=Path, default=None)
    p_cd.add_argument("--mass-kg", type=_positive_finite, default=85.0)
    p_cd.add_argument("--candidate-mass-kg", type=_positive_finite, default=None, help="Optional candidate mass (kg) if robot mass changed")
    p_cd.add_argument("--self-evolving-ml", action="store_true")
    p_cd.add_argument("--unforeseen", action="store_true", help="Mark delta as unforeseen in original risk assessment")
    p_cd.add_argument("--baseline-onnx", type=Path, default=None, help="Optional baseline .onnx checkpoint for drift/weight hashing")
    p_cd.add_argument("--candidate-onnx", type=Path, default=None, help="Optional candidate .onnx checkpoint for drift/weight hashing")
    p_cd.add_argument("--ignore-non-kinematic", action="store_true", help="Explicitly skip non-kinematic auxiliary ROS 2 topics.")
    p_cd.add_argument("--format", choices=("text", "json"), default="text")
    p_cd.set_defaults(func=cli_mod._cmd_client_deliverable)

    for qs_name, qs_help in (
        ("quickstart", "Find local recordings or ONNX models and print a command to check one file"),
        ("init", "Alias for `quickstart` to initialize WorldFlux in a robotics repo"),
    ):
        p_qs = sub.add_parser(qs_name, help=qs_help)
        p_qs.add_argument("--dir", type=Path, default=Path("."), help="Target repository directory (default: .)")
        p_qs.add_argument("--demo", action="store_true", help="Generate a demo rollout under <dir>/rollouts/ if needed")
        p_qs.add_argument("--profile", choices=tuple(cli_mod.POLICY_PROFILES.keys()), default=None, help="Policy preset for scaffolded worldflux.toml")
        p_qs.add_argument("--force", action="store_true", help="Replace existing policy, workflow, demo or requested MCP files")
        p_qs.add_argument("--no-ci", action="store_true", help="Skip generating .github/workflows/worldflux-safety.yml")
        p_qs.add_argument("--ignore-non-kinematic", action="store_true",
                          help="Explicitly skip supported auxiliary ROS topics in the generated gate")
        p_qs.add_argument("--mcp", action="store_true", help="Print MCP configuration and skip project setup unless --demo is set")
        p_qs.add_argument("--write-mcp-config", type=Path, default=None, help="Write .mcp.json snippet to the given path (e.g. .mcp.json)")
        p_qs.add_argument("--format", choices=("text", "json"), default="text")
        p_qs.set_defaults(func=cli_mod._cmd_quickstart)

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
    p_cur.set_defaults(func=cli_mod._cmd_curate)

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
    p_ra.set_defaults(func=cli_mod._cmd_runtime_audit)

    lineage = sub.add_parser("lineage", help="Link delivery and conversion receipts to current files")
    lineage.add_argument("target", type=Path, help="Current file or dataset directory")
    lineage.add_argument("--evidence", type=Path, required=True, help="Directory of numbered JSON receipts")
    lineage.add_argument("--source", type=Path, help="Also verify original conversion input")
    mode = lineage.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record", action="store_true", help="Create a candidate pin for independent review")
    mode.add_argument("--expect", help="Require a trusted lineage SHA-256")
    lineage.add_argument("--json", type=Path, help="Write a deterministic lineage receipt")
    lineage.add_argument("--report", type=Path, help="Write an offline HTML history")
    lineage.add_argument("--format", choices=("text","json","summary"), default="text")
    lineage.add_argument("--github-summary", action="store_true", help="Append aggregate-only verification results")
    lineage.set_defaults(func=cli_mod._cmd_lineage)

    conversion = sub.add_parser("verify-conversion", help="Verify identity-preserving trajectory conversions")
    conversion.add_argument("source", type=Path, help="Original numeric file/directory or mapped JointState MCAP")
    conversion.add_argument("target", type=Path, help="Converted JSONL/Parquet file or directory")
    conversion.add_argument("--contract", required=True, type=Path, help="Reviewed wf-conversion-v1 JSON")
    conversion.add_argument("--acceptance", type=Path, help="Optional target ACCEPT receipt for this delivery")
    conversion.add_argument("--report", type=Path, help="Write an offline HTML report")
    conversion.add_argument("--json", type=Path, help="Write deterministic JSON evidence")
    conversion.add_argument("--format", choices=("text", "json", "summary"), default="text")
    conversion.add_argument("--github-summary", action="store_true", help="Append aggregate-only CI results")
    conversion.set_defaults(func=cli_mod._cmd_verify_conversion)

    manifest = sub.add_parser("delivery-manifest", help="Inventory a local delivery before transfer")
    manifest.add_argument("input", type=Path, help="Staged delivery directory")
    manifest.add_argument("--delivery-id", required=True, help="Opaque lot ID agreed with the receiver")
    manifest.add_argument("--out", required=True, type=Path, help="Manifest JSON outside the delivery")
    manifest.set_defaults(func=cli_mod._cmd_delivery)

    accept = sub.add_parser("accept", help="Inspect a delivered dataset against buyer requirements")
    accept.add_argument("input", type=Path, help="Staged delivery directory")
    accept.add_argument("--manifest", required=True, type=Path, help="Supplier inventory JSON")
    accept.add_argument("--requirements", required=True, type=Path, help="Buyer's reviewed requirements JSON")
    accept.add_argument("--previous", type=Path, help="Earlier receipt for the same delivery and requirements")
    accept.add_argument("--report", type=Path, help="Write offline HTML outside the delivery")
    accept.add_argument("--json", type=Path, help="Write a machine-readable acceptance receipt")
    accept.add_argument("--format", choices=("text","json","summary"), default="text")
    accept.add_argument("--github-summary", action="store_true", help="Write aggregate-only CI summary")
    accept.set_defaults(func=cli_mod._cmd_delivery)

    p_input = sub.add_parser("check-input", help="Check a local MCAP against an explicit topic and timing contract")
    p_input.add_argument("input", type=Path, help="Local MCAP recording")
    p_input.add_argument("--contract", type=Path, required=True, help="Topic and timing contract JSON")
    p_input.add_argument("--json", action="store_true", help="Print the structured readiness report")
    p_input.add_argument("--format", choices=("json", "text"), default=None, help="Stdout format (json or text)")
    p_input.set_defaults(func=cli_mod._cmd_check_input)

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
    p_ca.set_defaults(func=cli_mod._cmd_chunk_audit)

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
    p_sc.set_defaults(func=cli_mod._cmd_sim_check)

    p_am = sub.add_parser(
        "agent-manifest",
        help="Emit treg.to / monid.ai compatible zero-egress agent tool manifest JSON",
    )
    p_am.add_argument("--format", choices=("json", "treg", "monid"), default="json")
    p_am.add_argument("--out", type=Path, default=None, help="Write manifest JSON to file")
    p_am.set_defaults(func=cli_mod._cmd_agent_manifest)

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
        p_mcp.set_defaults(func=lambda args: cli_mod.serve_mcp_stdio(allowed_root=getattr(args, "root", None)))

    p_sum = sub.add_parser("summary", help="Instant zero-decompression MCAP v0 summary (Rust core when available)")
    p_sum.add_argument("input", type=Path, help="Path to local .mcap recording")
    p_sum.add_argument("--format", choices=("json", "text"), default="json", help="Output format")
    p_sum.set_defaults(func=cli_mod._cmd_summary)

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


