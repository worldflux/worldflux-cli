"""Zero-dependency stdio JSON-RPC 2.0 MCP server for offline physical AI verification."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import contextlib
from functools import lru_cache
import io
import json
import math
from pathlib import Path
import sys
from threading import Event, Lock
from typing import Any, BinaryIO, Callable, Sequence

from . import POLICY_PROFILES, __version__

MODERN_PROTOCOL_VERSION = "2026-07-28"
LEGACY_PROTOCOL_VERSIONS: tuple[str, ...] = (
    "2025-11-25",
    "2025-06-18",
    "2025-03-26",
    "2024-11-05",
)
SUPPORTED_PROTOCOL_VERSIONS = (MODERN_PROTOCOL_VERSION, *LEGACY_PROTOCOL_VERSIONS)
DEFAULT_PROTOCOL_VERSION = "2025-06-18"
_VERSION_KEY = "io.modelcontextprotocol/protocolVersion"
_CAPABILITIES_KEY = "io.modelcontextprotocol/clientCapabilities"
_SERVER_INFO_KEY = "io.modelcontextprotocol/serverInfo"
_SERVER_INFO = {"name": "worldflux-cli-mcp", "version": __version__}
_INSTRUCTIONS = (
    "Inspect local files with WorldFlux. A completed tool call can report failed checks. "
    "Inspect the verdict and coverage before using its results. No telemetry is uploaded."
)

_TOOLS: tuple[dict[str, Any], ...] = (
    {
        "name": "worldflux_audit",
        "description": (
            "Audit a local ROS 2 .mcap/.db3, ROS 1 .bag, LeRobot .parquet/.jsonl, .csv, or .onnx "
            "file against WF-12 (P01-P12) safety rules with zero network egress."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Local path to log or .onnx file"},
                "profile": {"type": "string", "enum": sorted(POLICY_PROFILES.keys())},
                "policy": {"type": "string", "description": "Optional path to custom worldflux.toml"},
                "perturb": {"type": "string", "description": "Optional comma-separated hazards (e.g. blind-corner,wet-floor)"},
                "ignore_non_kinematic": {"type": "boolean", "default": False},
            },
            "required": ["path"],
        },
    },
    {
        "name": "worldflux_diff",
        "description": "Compare a baseline vs candidate rollout offline to detect WF-12 safety regressions.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "baseline_path": {"type": "string", "description": "Baseline rollout path"},
                "candidate_path": {"type": "string", "description": "Candidate PR rollout path"},
                "profile": {"type": "string", "enum": sorted(POLICY_PROFILES.keys())},
                "policy": {"type": "string", "description": "Optional path to custom worldflux.toml"},
                "ignore_non_kinematic": {"type": "boolean", "default": False},
            },
            "required": ["baseline_path", "candidate_path"],
        },
    },
    {
        "name": "worldflux_curate",
        "description": (
            "Rank episodes, flag zero-variance/IQR outliers, and detect calibration drift in "
            "LeRobot or ROS 2 datasets before training or evaluation."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Dataset file or directory path"},
                "k_iqr": {"type": "number", "minimum": 0, "default": 1.5},
                "chunk_size": {"type": "integer", "minimum": 1, "default": 16},
                "urdf_path": {"type": "string", "description": "Optional URDF/MJCF/config path for per-joint limit checks"},
                "eval_episodes": {"type": "string", "description": "Optional eval/test episode spec (e.g. '80:100' or '4,5')"},
                "check_video": {"type": "boolean", "default": True},
                "ignore_non_kinematic": {"type": "boolean", "default": False},
                "full_details": {
                    "type": "boolean",
                    "default": False,
                    "description": "Return the complete per-episode curation report instead of a compact summary.",
                },
            },
            "required": ["path"],
        },
    },
    {
        "name": "worldflux_chunk_audit",
        "description": (
            "Detect VLA action-chunk boundary discontinuities, inference stalls, and stale repeats offline."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Rollout file or directory path"},
                "chunk_size": {"type": "integer", "minimum": 1, "default": 16},
                "control_hz": {
                    "type": "number",
                    "exclusiveMinimum": 0,
                    "description": "Target recording/control frequency in Hz (auto-reads meta/info.json fps when omitted, else 30.0).",
                },
                "max_inference_ms": {"type": "number", "exclusiveMinimum": 0},
                "max_gap_ms": {"type": "number", "exclusiveMinimum": 0},
                "boundary_spike_ratio": {"type": "number", "exclusiveMinimum": 0},
                "max_stale_repeat": {"type": "integer", "minimum": 1},
                "ignore_non_kinematic": {"type": "boolean", "default": False},
            },
            "required": ["path"],
        },
    },
    {
        "name": "worldflux_sim_check",
        "description": (
            "Verify Sim-to-Real config parity across env.yaml, URDF/MJCF joint order, dt/Hz, and ONNX."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "sim_config_path": {"type": "string", "description": "Simulation config path (.yaml/.yml/.json)"},
                "target_path": {"type": "string", "description": "Optional target URDF/MJCF/deploy config path"},
                "onnx_path": {"type": "string", "description": "Optional exported .onnx checkpoint path"},
                "deploy_hz": {"type": "number", "exclusiveMinimum": 0, "description": "Optional deployment control rate in Hz"},
            },
            "required": ["sim_config_path"],
        },
    },
    {
        "name": "worldflux_runtime_audit",
        "description": (
            "Audit downstream FW clamping, stale-feedback triage, finite physics anomalies, "
            "teleop false alerts, and subsystem divergence (RT01-RT05) offline."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Rollout file or directory path"},
                "urdf_path": {"type": "string", "description": "Optional URDF/MJCF/config path for joint limit checks"},
                "subsystem_path": {"type": "string", "description": "Optional subsystem log path for RT05 diff"},
                "ignore_non_kinematic": {"type": "boolean", "default": False},
            },
            "required": ["path"],
        },
    },
    {
        "name": "worldflux_inspect_onnx",
        "description": "Inspect a local .onnx checkpoint via pure-Python protobuf parser without loading PyTorch.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "model_path": {"type": "string", "description": "Path to .onnx model checkpoint"},
            },
            "required": ["model_path"],
        },
    },
    {
        "name": "worldflux_mod_gate",
        "description": "Evaluate EU Machinery Regulation 2023/1230 Art. 3(16) substantial modification gates offline.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "baseline_path": {"type": "string", "description": "Baseline rollout path"},
                "candidate_path": {"type": "string", "description": "Candidate rollout path"},
                "mass_kg": {"type": "number", "exclusiveMinimum": 0, "default": 85.0},
                "body_region": {"type": "string", "default": "thigh_lower_leg_proxy"},
                "ignore_non_kinematic": {"type": "boolean", "default": False},
            },
            "required": ["baseline_path", "candidate_path"],
        },
    },
    {
        "name": "worldflux_explain",
        "description": "Explain WF-12 safety gate thresholds, regulatory standards, and remediations (P01..P12).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "rule_id": {"type": "string", "description": "Optional rule code (e.g. P01..P12); omit for all rules"},
            },
        },
    },
    {
        "name": "worldflux_doctor",
        "description": "Run local WorldFlux parser health checks, codec availability, and deterministic smoke self-test.",
        "inputSchema": {
            "type": "object",
            "properties": {},
        },
    },
)

MCP_TOOLS = tuple(
    {
        **tool,
        "inputSchema": {
            **tool["inputSchema"],
            "additionalProperties": False,
            "properties": {
                key: {**spec, "pattern": r"\S"} if spec["type"] == "string" else spec
                for key, spec in tool["inputSchema"]["properties"].items()
            },
        },
        "annotations": {"readOnlyHint": True, "openWorldHint": False},
    }
    for tool in _TOOLS
)
_TOOL_SCHEMAS = {tool["name"]: tool["inputSchema"] for tool in MCP_TOOLS}

MCP_RESOURCES: tuple[dict[str, str], ...] = (
    {
        "uri": "worldflux://agent-manifest",
        "name": "WorldFlux Local CLI & MCP Capability Manifest",
        "mimeType": "application/json",
    },
    {
        "uri": "worldflux://rules/wf-12",
        "name": "WorldFlux WF-12 (P01-P12) Thresholds & Standards",
        "mimeType": "application/json",
    },
)


def _compact_curation_report(report: dict[str, Any], *, max_items: int = 10) -> dict[str, Any]:
    """Return a token-bounded MCP summary aligned to curate_frames schema, keeping receipts and errors."""
    episodes = report.get("episodes") if isinstance(report.get("episodes"), list) else []
    q_idx = report.get("quarantine_episode_indices") if isinstance(report.get("quarantine_episode_indices"), list) else []
    r_idx = report.get("review_episode_indices") if isinstance(report.get("review_episode_indices"), list) else []
    s_idx = report.get("short_episode_indices") if isinstance(report.get("short_episode_indices"), list) else []
    k_idx = report.get("keep_episode_indices") if isinstance(report.get("keep_episode_indices"), list) else []

    def _trim_list(val: Any, limit: int = 16) -> Any:
        if isinstance(val, list) and len(val) > limit:
            return {"count": len(val), "sample": val[:limit], "omitted": len(val) - limit}
        return val

    def _compact_ep(item: Any) -> Any:
        if not isinstance(item, dict):
            return item
        keep = (
            "episode_index", "frame_count", "p95_jerk", "motionless_frac",
            "action_hold_fraction", "review_reasons", "reasons", "flags", "tier", "status",
        )
        out = {k: item[k] for k in keep if k in item}
        if isinstance(out.get("review_reasons"), list):
            out["review_reasons"] = _trim_list(out["review_reasons"], 5)
        if isinstance(out.get("action"), dict):
            out["action"] = {ak: out["action"][ak] for ak in ("p95_jerk", "max_delta", "hold_fraction") if ak in out["action"]}
        return out

    summary: dict[str, Any] = {}
    for k in (
        "present", "file_name", "input_raw_sha256", "episode_count", "total_frames",
        "nan_inf_count", "curation_sha256", "curation_sha256_scope", "overall_status",
        "clean_export_blocked", "verdict",
    ):
        if k in report:
            summary[k] = report[k]
    if isinstance(report.get("verdict_reasons"), list):
        summary["verdict_reasons"] = _trim_list(report["verdict_reasons"], 12)
    if isinstance(report.get("findings"), list):
        f_list = report["findings"]
        err_first = sorted(
            (x for x in f_list if isinstance(x, dict)),
            key=lambda x: 0 if str(x.get("severity", "")).upper() == "ERROR" else 1,
        )
        summary["findings"] = _trim_list(err_first, 12)
    if "coverage" in report and isinstance(report["coverage"], dict):
        cov = report["coverage"]
        summary["coverage"] = {
            k: cov[k]
            for k in (
                "status", "total_rows", "loaded_rows", "rows_without_action",
                "reasons", "last_episode_may_be_partial", "file_count",
            )
            if k in cov
        }
    for key in (
        "zero_variance_action_dims", "zero_variance_state_dims",
        "matched_constant_dims", "saturated_action_dims", "discrete_gripper_dims",
        "invalid_samples",
    ):
        if key in report:
            summary[key] = _trim_list(report[key], 16)
    summary["quarantine_count"] = len(q_idx)
    summary["quarantine_episode_indices"] = _trim_list(q_idx, 20)
    summary["review_count"] = len(r_idx)
    summary["review_episode_indices"] = _trim_list(r_idx, 20)
    summary["short_episode_count"] = len(s_idx)
    summary["keep_count"] = len(k_idx)
    if isinstance(report.get("calibration_drift"), dict):
        cd = dict(report["calibration_drift"])
        if isinstance(cd.get("joints"), list) and len(cd["joints"]) > 5:
            drift_rank = {"significant_offset": 0, "mild_offset": 1, "ok": 2}
            ordered_joints = sorted(
                cd["joints"],
                key=lambda j: (
                    drift_rank.get(str(j.get("verdict", "")).lower(), 3) if isinstance(j, dict) else 4,
                    -abs(float(j.get("mean_offset", 0.0) or 0.0)) if isinstance(j, dict) else 0.0,
                    int(j.get("joint_index", 0) or 0) if isinstance(j, dict) else 0,
                ),
            )
            cd["joint_count"] = len(ordered_joints)
            cd["top_joints"] = ordered_joints[:5]
            cd["omitted_joints"] = len(ordered_joints) - 5
            del cd["joints"]
        summary["calibration_drift"] = cd
    if isinstance(report.get("dataset_checks"), dict):
        dc = report["dataset_checks"]
        compact_dc: dict[str, Any] = {}
        for sk in (
            "verdict", "status", "error_count", "warn_count", "video_check_status",
            "declared_fps", "measured_hz", "checks_sha256",
        ):
            if sk in dc:
                compact_dc[sk] = dc[sk]
        if isinstance(dc.get("findings"), list):
            # Prioritize ERROR > WARN > INFO so late ERROR findings are never truncated (M7).
            sev_rank = {"ERROR": 0, "FAIL": 0, "WARN": 1, "WARNING": 1, "INFO": 2}
            ordered = sorted(
                dc["findings"],
                key=lambda f: sev_rank.get(str(f.get("severity", "")).upper(), 3) if isinstance(f, dict) else 4,
            )
            compact_dc["finding_count"] = len(ordered)
            compact_dc["top_findings"] = [
                {
                    **{fk: (str(f[fk])[:160] if isinstance(f[fk], str) else f[fk]) for fk in ("code", "severity", "title", "detail") if fk in f},
                    **({"subtype": f["metrics"]["subtype"]} if isinstance(f.get("metrics"), dict) and "subtype" in f["metrics"] else {}),
                }
                if isinstance(f, dict) else f
                for f in ordered[:max_items]
            ]
        summary["dataset_checks"] = compact_dc
    # Precompute union OUTSIDE loop (O(N), not O(N^2)) (M8).
    q_set = set(q_idx)
    r_set = set(r_idx)
    flagged_set = q_set | r_set
    flagged = [e for e in episodes if isinstance(e, dict) and e.get("episode_index") in flagged_set]
    pool = flagged if flagged else [e for e in episodes if isinstance(e, dict)]
    ranked = sorted(
        pool,
        key=lambda e: (
            0 if e.get("episode_index") in q_set else 1,
            -len(e.get("review_reasons", e.get("reasons", [])) or []),
            int(e.get("episode_index", 0) or 0),
        ),
    )
    top_eps = [_compact_ep(x) for x in ranked[:max_items]]
    if top_eps:
        summary["top_episodes"] = top_eps
    summary["details_omitted"] = True
    summary["omitted_episode_count"] = max(0, len(episodes) - len(top_eps))
    summary["hint"] = "Pass full_details=true to retrieve the complete per-episode curation report."
    # Hard 8192-char guard: progressively trim variable lists down to 0 so response NEVER exceeds budget (M8).
    def _size() -> int:
        return len(json.dumps(summary, indent=2))

    if _size() > 8192 and "top_episodes" in summary:
        while summary["top_episodes"] and _size() > 8192:
            summary["top_episodes"].pop()
            summary["omitted_episode_count"] = max(0, len(episodes) - len(summary["top_episodes"]))
        if not summary["top_episodes"]:
            del summary["top_episodes"]
            summary["omitted_episode_count"] = len(episodes)
    if _size() > 8192 and isinstance(summary.get("dataset_checks"), dict):
        dc_top = summary["dataset_checks"].get("top_findings")
        if isinstance(dc_top, list):
            while dc_top and _size() > 8192:
                dc_top.pop()
    if _size() > 8192 and isinstance(summary.get("calibration_drift"), dict):
        top_j = summary["calibration_drift"].get("top_joints")
        if isinstance(top_j, list):
            while len(top_j) > 1 and _size() > 8192:
                top_j.pop()
                summary["calibration_drift"]["omitted_joints"] = max(
                    0, int(summary["calibration_drift"].get("joint_count", len(top_j))) - len(top_j)
                )
    if _size() > 8192:
        for list_key in (
            "quarantine_episode_indices",
            "review_episode_indices",
            "invalid_samples",
            "zero_variance_action_dims",
            "zero_variance_state_dims",
            "matched_constant_dims",
            "saturated_action_dims",
            "discrete_gripper_dims",
        ):
            val = summary.get(list_key)
            if isinstance(val, dict) and isinstance(val.get("sample"), list):
                while val["sample"] and _size() > 8192:
                    val["sample"].pop()
                    val["omitted"] = max(0, int(val.get("count", 0)) - len(val["sample"]))
            elif isinstance(val, list) and val:
                orig_len = len(val)
                trimmed = list(val)
                while trimmed and _size() > 8192:
                    trimmed.pop()
                    summary[list_key] = {"count": orig_len, "sample": trimmed, "omitted": orig_len - len(trimmed)}
    if _size() > 8192 and isinstance(summary.get("hint"), str):
        summary["hint"] = "Pass full_details=true."
    # Final hard <= 8192-char enforcement (R3-NEW-9): cap oversized coverage.reasons, long strings, and optional keys.
    if _size() > 8192 and isinstance(summary.get("coverage"), dict):
        cov_r = summary["coverage"].get("reasons")
        if isinstance(cov_r, list):
            summary["coverage"]["reasons"] = [str(r)[:120] for r in cov_r[:10]]
            if len(cov_r) > 10 and _size() <= 8192:
                pass
            while summary["coverage"]["reasons"] and _size() > 8192:
                summary["coverage"]["reasons"].pop()
    if _size() > 8192:
        def _clamp_strings(obj: Any, max_len: int) -> None:
            if isinstance(obj, dict):
                for k, v in list(obj.items()):
                    if k in ("curation_sha256", "input_raw_sha256", "checks_sha256"):
                        continue
                    if isinstance(v, str) and len(v) > max_len:
                        obj[k] = v[:max_len]
                    else:
                        _clamp_strings(v, max_len)
            elif isinstance(obj, list):
                for i, v in enumerate(obj):
                    if isinstance(v, str) and len(v) > max_len:
                        obj[i] = v[:max_len]
                    else:
                        _clamp_strings(v, max_len)
        _clamp_strings(summary, 120)
    if _size() > 8192:
        for opt_key in (
            "calibration_drift",
            "dataset_checks",
            "invalid_samples",
            "zero_variance_action_dims",
            "zero_variance_state_dims",
            "matched_constant_dims",
            "saturated_action_dims",
            "discrete_gripper_dims",
            "quarantine_episode_indices",
            "review_episode_indices",
            "top_episodes",
            "file_name",
            "hint",
        ):
            if _size() <= 8192:
                break
            summary.pop(opt_key, None)
    if _size() > 8192 and isinstance(summary.get("verdict_reasons"), (list, dict)):
        raw_vr = summary["verdict_reasons"]
        vr_cnt = int(raw_vr.get("count", 0)) if isinstance(raw_vr, dict) else len(raw_vr)
        summary["verdict_reasons"] = {"count": vr_cnt, "sample": [], "omitted": vr_cnt}
    if _size() > 8192 and isinstance(summary.get("findings"), (list, dict)):
        raw_f = summary["findings"]
        f_items = raw_f.get("sample", []) if isinstance(raw_f, dict) else raw_f
        f_cnt = int(raw_f.get("count", len(f_items))) if isinstance(raw_f, dict) else len(f_items)
        top_min = [
            {"code": str(x.get("code", "")), "severity": str(x.get("severity", ""))}
            for x in f_items[:1]
            if isinstance(x, dict)
        ]
        summary["findings"] = {"count": f_cnt, "sample": top_min, "omitted": max(0, f_cnt - len(top_min))}
    if _size() > 8192 and isinstance(summary.get("coverage"), dict):
        summary["coverage"] = {"status": summary["coverage"].get("status", "unknown")}
    return summary


def build_mcp_config_snippet(command: str = "uvx", args: Sequence[str] | None = None) -> dict[str, Any]:
    """Return a copy-pasteable .mcp.json snippet for Claude Code, Cursor, Codex, and Antigravity."""
    resolved_args = list(args) if args is not None else ["--from", "worldflux-cli", "wflux", "mcp", "--root", "."]
    return {
        "mcpServers": {
            "worldflux": {
                "command": command,
                "args": resolved_args,
            }
        }
    }


def _resolve_existing_path(
    raw: Any,
    label: str,
    *,
    allow_dir: bool = True,
    allowed_root: Path | None = None,
) -> Path:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"Missing required path argument `{label}`.")
    if raw.strip().startswith(("//", "\\\\")) or "://" in raw:
        raise ValueError(f"Use a local filesystem path for `{label}`.")
    candidate = Path(raw.strip()).expanduser().resolve()
    if allowed_root is not None:
        root_resolved = allowed_root.expanduser().resolve()
        try:
            candidate.relative_to(root_resolved)
        except ValueError as exc:
            raise PermissionError(
                f"Path `{label}` resolves outside allowed --root directory ({root_resolved})."
            ) from exc
    if not candidate.exists():
        raise FileNotFoundError(f"{label} not found: {candidate}")
    if not allow_dir and candidate.is_dir():
        raise ValueError(f"{label} must be a file, got directory: {candidate}")
    if not candidate.is_file() and not (allow_dir and candidate.is_dir()):
        raise ValueError(f"{label} must be a regular file or supported directory.")
    return candidate


def _validate_arguments(name: str, arguments: dict[str, Any]) -> None:
    """Enforce the primitive JSON Schema fields used by our ten local tools."""
    schema = _TOOL_SCHEMAS[name]
    properties = schema["properties"]
    for key in schema.get("required", ()):
        if key not in arguments:
            raise ValueError(f"Missing required argument `{key}`.")
    for key, value in arguments.items():
        if key not in properties:
            raise ValueError(f"Unknown argument `{key}` for {name}. See tools/list for supported fields.")
        spec = properties[key]
        kind = spec["type"]
        if kind == "string":
            valid = isinstance(value, str) and bool(value.strip())
        elif kind == "boolean":
            valid = isinstance(value, bool)
        elif kind == "integer":
            valid = type(value) is int
        elif kind == "number":
            valid = type(value) in (int, float) and math.isfinite(value)
        else:
            raise ValueError(f"Unsupported schema type for `{key}`.")
        if not valid:
            raise ValueError(f"Invalid `{key}`. Expected JSON type {kind}.")
        if "enum" in spec and value not in spec["enum"]:
            raise ValueError(f"Invalid `{key}`. Choose from {', '.join(spec['enum'])}.")
        if "minimum" in spec and value < spec["minimum"]:
            raise ValueError(f"`{key}` must be at least {spec['minimum']}.")
        if "exclusiveMinimum" in spec and value <= spec["exclusiveMinimum"]:
            raise ValueError(f"`{key}` must be greater than {spec['exclusiveMinimum']}.")


@lru_cache(maxsize=1)
def _cli_parser() -> Any:
    from .cli import build_parser

    return build_parser()


def _invoke_cli(argv: list[str], *, allowed_root: Path | None = None) -> tuple[int, str, str]:
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    rc = 0
    try:
        with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
            args = _cli_parser().parse_args(argv)
            args._mcp_read_only = True
            args._allowed_root = allowed_root
            rc = int(args.func(args))
    except SystemExit as exc:
        code = exc.code
        rc = code if isinstance(code, int) else 2
    return rc, out_buf.getvalue().strip(), err_buf.getvalue().strip()


def _execute_tool(
    name: str,
    arguments: dict[str, Any],
    *,
    allowed_root: Path | None = None,
) -> tuple[dict[str, Any] | str, bool]:
    def resolve(raw: Any, label: str, *, allow_dir: bool = True) -> Path:
        return _resolve_existing_path(raw, label, allow_dir=allow_dir, allowed_root=allowed_root)

    if name == "worldflux_doctor":
        rc, out, err = _invoke_cli(["doctor"])
    elif name == "worldflux_explain":
        argv = ["explain"]
        rule_id = arguments.get("rule_id")
        if isinstance(rule_id, str) and rule_id.strip():
            if rule_id.strip().upper() not in {f"P{i:02}" for i in range(1, 13)}:
                raise ValueError("Expected a rule_id from P01 to P12.")
            argv.append(rule_id.strip())
        argv.extend(["--format", "json"])
        rc, out, err = _invoke_cli(argv, allowed_root=allowed_root)
    elif name == "worldflux_audit":
        target = resolve(arguments.get("path"), "path")
        argv = ["audit", str(target), "--format", "json"]
        profile = arguments.get("profile")
        if isinstance(profile, str) and profile.strip():
            argv.extend(["--profile", profile.strip()])
        policy = arguments.get("policy")
        if isinstance(policy, str) and policy.strip():
            argv.extend(["--policy", str(resolve(policy, "policy", allow_dir=False))])
        perturb = arguments.get("perturb")
        if isinstance(perturb, str) and perturb.strip():
            argv.extend(["--perturb", perturb.strip()])
        if arguments.get("ignore_non_kinematic"):
            argv.append("--ignore-non-kinematic")
        rc, out, err = _invoke_cli(argv, allowed_root=allowed_root)
    elif name == "worldflux_diff":
        base = resolve(arguments.get("baseline_path"), "baseline_path")
        cand = resolve(arguments.get("candidate_path"), "candidate_path")
        argv = ["diff", str(base), str(cand), "--format", "json"]
        profile = arguments.get("profile")
        if isinstance(profile, str) and profile.strip():
            argv.extend(["--profile", profile.strip()])
        policy = arguments.get("policy")
        if isinstance(policy, str) and policy.strip():
            argv.extend(["--policy", str(resolve(policy, "policy", allow_dir=False))])
        if arguments.get("ignore_non_kinematic"):
            argv.append("--ignore-non-kinematic")
        rc, out, err = _invoke_cli(argv, allowed_root=allowed_root)
    elif name == "worldflux_curate":
        target = resolve(arguments.get("path"), "path")
        argv = ["curate", str(target), "--json"]
        if "k_iqr" in arguments:
            argv.extend(["--k-iqr", str(arguments["k_iqr"])])
        if "chunk_size" in arguments:
            argv.extend(["--chunk-size", str(arguments["chunk_size"])])
        urdf_path = arguments.get("urdf_path")
        if isinstance(urdf_path, str) and urdf_path.strip():
            argv.extend(["--urdf", str(resolve(urdf_path, "urdf_path", allow_dir=False))])
        eval_eps = arguments.get("eval_episodes")
        if isinstance(eval_eps, str) and eval_eps.strip():
            argv.append(f"--eval-episodes={eval_eps.strip()}")
        if arguments.get("check_video") is False:
            argv.append("--no-video")
        if arguments.get("ignore_non_kinematic"):
            argv.append("--ignore-non-kinematic")
        rc, out, err = _invoke_cli(argv, allowed_root=allowed_root)
    elif name == "worldflux_runtime_audit":
        target = resolve(arguments.get("path"), "path")
        argv = ["runtime-audit", str(target), "--json"]
        urdf_path = arguments.get("urdf_path")
        if isinstance(urdf_path, str) and urdf_path.strip():
            argv.extend(["--urdf", str(resolve(urdf_path, "urdf_path", allow_dir=False))])
        sub_path = arguments.get("subsystem_path")
        if isinstance(sub_path, str) and sub_path.strip():
            argv.extend(["--subsystem", str(resolve(sub_path, "subsystem_path"))])
        if arguments.get("ignore_non_kinematic"):
            argv.append("--ignore-non-kinematic")
        rc, out, err = _invoke_cli(argv, allowed_root=allowed_root)
    elif name == "worldflux_chunk_audit":
        target = resolve(arguments.get("path"), "path")
        argv = ["chunk-audit", str(target), "--json"]
        for key in ("chunk_size", "control_hz", "max_inference_ms", "max_gap_ms", "boundary_spike_ratio", "max_stale_repeat"):
            if key in arguments:
                argv.extend(["--" + key.replace("_", "-"), str(arguments[key])])
        if arguments.get("ignore_non_kinematic"):
            argv.append("--ignore-non-kinematic")
        rc, out, err = _invoke_cli(argv, allowed_root=allowed_root)
    elif name == "worldflux_sim_check":
        sim_cfg = resolve(arguments.get("sim_config_path"), "sim_config_path", allow_dir=False)
        argv = ["sim-check", str(sim_cfg), "--json"]
        target_path = arguments.get("target_path")
        if isinstance(target_path, str) and target_path.strip():
            argv.extend(["--target", str(resolve(target_path, "target_path", allow_dir=False))])
        onnx_path = arguments.get("onnx_path")
        if isinstance(onnx_path, str) and onnx_path.strip():
            argv.extend(["--onnx", str(resolve(onnx_path, "onnx_path", allow_dir=False))])
        if arguments.get("deploy_hz") is not None:
            argv.extend(["--deploy-hz", str(float(arguments["deploy_hz"]))])
        rc, out, err = _invoke_cli(argv, allowed_root=allowed_root)
    elif name == "worldflux_inspect_onnx":
        model = resolve(arguments.get("model_path"), "model_path", allow_dir=False)
        rc, out, err = _invoke_cli(
            ["inspect-onnx", str(model), "--format", "json"], allowed_root=allowed_root
        )
    elif name == "worldflux_mod_gate":
        base = resolve(arguments.get("baseline_path"), "baseline_path")
        cand = resolve(arguments.get("candidate_path"), "candidate_path")
        argv = ["mod-gate", str(base), str(cand), "--format", "json"]
        if arguments.get("mass_kg") is not None:
            argv.extend(["--mass-kg", str(float(arguments["mass_kg"]))])
        body_region = arguments.get("body_region")
        if isinstance(body_region, str) and body_region.strip():
            argv.extend(["--body-region", body_region.strip()])
        if arguments.get("ignore_non_kinematic"):
            argv.append("--ignore-non-kinematic")
        rc, out, err = _invoke_cli(argv, allowed_root=allowed_root)
    else:
        raise ValueError(f"Unknown MCP tool: {name}")

    if out:
        try:
            parsed = json.loads(out)
            if isinstance(parsed, dict):
                is_err = (rc != 0) and ("error" in parsed)
                if name == "worldflux_curate" and not is_err and not arguments.get("full_details", False):
                    parsed = _compact_curation_report(parsed)
                return parsed, is_err
        except json.JSONDecodeError:
            pass
    if rc == 0 and out:
        return out, False
    return err or out or f"Command exited with status {rc}", True


def _jsonrpc_error(msg_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": code, "message": message}}


def _valid_request_id(value: Any) -> bool:
    return type(value) in (str, int)


def handle_mcp_message(
    message: Any,
    *,
    tool_executor: Callable[
        [str, dict[str, Any]], tuple[dict[str, Any] | str, bool]
    ] = _execute_tool,
    allowed_root: Path | None = None,
) -> dict[str, Any] | None:
    """Handle legacy initialization or modern per-request protocol metadata."""
    if allowed_root is not None and tool_executor is _execute_tool:
        def _scoped_executor(
            name: str, arguments: dict[str, Any]
        ) -> tuple[dict[str, Any] | str, bool]:
            return _execute_tool(name, arguments, allowed_root=allowed_root)

        tool_executor = _scoped_executor
    if not isinstance(message, dict):
        return _jsonrpc_error(None, -32600, "Invalid JSON-RPC 2.0 request")
    msg_id = message.get("id")
    if "id" in message and not _valid_request_id(msg_id):
        return _jsonrpc_error(None, -32600, "Request ID must be a string or integer")
    method = message.get("method")
    if message.get("jsonrpc") != "2.0" or not isinstance(method, str) or not method:
        return _jsonrpc_error(msg_id, -32600, "Invalid JSON-RPC 2.0 request")
    if "id" not in message:
        return None
    params = message.get("params", {})
    if not isinstance(params, dict) or not isinstance(params.get("_meta", {}), dict):
        return _jsonrpc_error(msg_id, -32602, "Expected object parameters and metadata")

    meta = params.get("_meta", {})
    modern = method == "server/discover" or _VERSION_KEY in meta or _CAPABILITIES_KEY in meta
    if modern:
        requested = meta.get(_VERSION_KEY)
        if not isinstance(requested, str):
            return _jsonrpc_error(msg_id, -32602, "Missing or invalid protocolVersion metadata")
        if requested != MODERN_PROTOCOL_VERSION:
            error = _jsonrpc_error(msg_id, -32022, "Unsupported protocol version")
            error["error"]["data"] = {
                "supported": list(SUPPORTED_PROTOCOL_VERSIONS),
                "requested": requested,
            }
            return error
        if not isinstance(meta.get(_CAPABILITIES_KEY), dict):
            return _jsonrpc_error(msg_id, -32602, "Missing or invalid clientCapabilities metadata")

    def success(**result: Any) -> dict[str, Any]:
        if modern:
            result["resultType"] = "complete"
            result["_meta"] = {_SERVER_INFO_KEY: dict(_SERVER_INFO)}
            if method in {
                "server/discover",
                "tools/list",
                "resources/list",
                "resources/templates/list",
                "resources/read",
            }:
                result.update(cacheScope="private", ttlMs=0)
        return {"jsonrpc": "2.0", "id": msg_id, "result": result}

    if method == "server/discover":
        return success(
            supportedVersions=list(SUPPORTED_PROTOCOL_VERSIONS),
            capabilities={"tools": {}, "resources": {}},
            instructions=_INSTRUCTIONS,
        )

    if method == "initialize" and not modern:
        version = params.get("protocolVersion")
        return success(
            protocolVersion=version
            if version in LEGACY_PROTOCOL_VERSIONS
            else DEFAULT_PROTOCOL_VERSION,
            capabilities={
                "tools": {"listChanged": False},
                "resources": {"subscribe": False, "listChanged": False},
            },
            serverInfo=dict(_SERVER_INFO),
            instructions=_INSTRUCTIONS,
        )

    if method == "ping" and not modern:
        return success()
    if method == "tools/list":
        return success(tools=list(MCP_TOOLS))

    if method == "tools/call":
        name = params.get("name")
        arguments = params.get("arguments", {})
        if not isinstance(name, str) or name not in _TOOL_SCHEMAS:
            return _jsonrpc_error(msg_id, -32602, "Unknown or missing tool name. See tools/list.")
        if not isinstance(arguments, dict):
            return _jsonrpc_error(msg_id, -32602, "Tool arguments must be an object")
        try:
            _validate_arguments(name, arguments)
            payload, is_error = tool_executor(name, arguments)
            text = (
                json.dumps(payload, indent=2, allow_nan=False)
                if isinstance(payload, dict)
                else payload
            )
            if len(text.encode("utf-8")) > _MAX_TOOL_TEXT_SIZE:
                raise ValueError(
                    "Report exceeds the MCP output limit. Run wflux locally to save the full report."
                )
            output = {"structuredContent": payload} if isinstance(payload, dict) else {}
            return success(content=[{"type": "text", "text": text}], isError=is_error, **output)
        except Exception as exc:
            detail = f"WorldFlux MCP error ({name}): {exc}"
            if len(detail.encode("utf-8", errors="replace")) > _MAX_TOOL_TEXT_SIZE:
                detail = "MCP output limit"
            return success(content=[{"type": "text", "text": detail}], isError=True)

    if method == "resources/list":
        return success(resources=list(MCP_RESOURCES))
    if method == "resources/templates/list":
        return success(resourceTemplates=[])
    if method == "resources/read":
        uri = params.get("uri")
        if uri == "worldflux://agent-manifest":
            argv = ["agent-manifest", "--format", "json"]
        elif uri == "worldflux://rules/wf-12":
            argv = ["explain", "--format", "json"]
        else:
            return _jsonrpc_error(msg_id, -32602, "Unknown resource. See resources/list.")
        code, text, _ = _invoke_cli(argv)
        if code:
            return _jsonrpc_error(msg_id, -32603, "Could not read local resource")
        return success(contents=[{"uri": uri, "mimeType": "application/json", "text": text}])

    return _jsonrpc_error(msg_id, -32601, f"Method not found: {method}")


_MAX_MCP_FRAME_BYTES = 16 * 1024 * 1024
_MAX_TOOL_TEXT_SIZE = 4 * 1024 * 1024
_MAX_MCP_HEADER_BYTES = 8192
_CONTENT_LENGTH = b"content-length:"
_MAX_PENDING_CALLS = 8
_MAX_LEGACY_BATCH = 32


def _read_next_stdio_frame(stream: BinaryIO) -> tuple[bytes, bool] | None:
    """Return a bounded payload, or an empty payload on a framing error."""
    while True:
        line = stream.readline(_MAX_MCP_FRAME_BYTES + 2)
        if not line:
            return None
        line_size = len(line)
        terminator = 2 if line.endswith(b"\r\n") else int(line.endswith(b"\n"))
        if line_size - terminator > _MAX_MCP_FRAME_BYTES:
            if line.lstrip()[:len(_CONTENT_LENGTH)].lower() == _CONTENT_LENGTH:
                return b"", True
            # Drain just this line. Never interpret its tail as a second request.
            while line and not line.endswith(b"\n"):
                line = stream.readline(64 * 1024)
            return b"", False
        line = line.strip()
        if not line:
            continue
        if line[:len(_CONTENT_LENGTH)].lower() != _CONTENT_LENGTH:
            return line, False

        # Legacy Content-Length transport. Resynchronization is ambiguous after
        # a bad length, so report it once and close instead of executing the body.
        raw_len = line.split(b":", 1)[1].strip()
        if not raw_len.isdigit() or len(raw_len) > 10:
            return b"", True
        length = int(raw_len)
        if length < 1 or length > _MAX_MCP_FRAME_BYTES:
            return b"", True
        remaining = _MAX_MCP_HEADER_BYTES - line_size
        while remaining > 0:
            header = stream.readline(remaining + 1)
            if not header or len(header) > remaining:
                return b"", True
            if header in (b"\r\n", b"\n"):
                body = stream.read(length)
                return (body if len(body) == length else b""), True
            if header.partition(b":")[0].strip().lower() == b"content-length":
                return b"", True
            remaining -= len(header)
        return b"", True


def _write_stdio_frame(stream: BinaryIO, payload: Any, *, use_cl: bool) -> None:
    encoded = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if use_cl:
        stream.write(f"Content-Length: {len(encoded)}\r\n\r\n".encode("ascii"))
    stream.write(encoded if use_cl else encoded + b"\n")
    stream.flush()


def _unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON object member")
    return obj


def _invalid_number(token: str) -> None:
    raise ValueError(f"Invalid JSON number: {token}")


def serve_mcp_stdio(
    in_stream: BinaryIO | io.BytesIO | None = None,
    out_stream: BinaryIO | io.BytesIO | None = None,
    *,
    tool_executor: Callable[
        [str, dict[str, Any]], tuple[dict[str, Any] | str, bool]
    ] = _execute_tool,
    allowed_root: Path | None = None,
) -> int:
    """Serve requests until EOF. Serialize CLI work, keeping control messages responsive."""
    if allowed_root is None:
        sys.stderr.write(
            "wflux mcp warning: --root not set; pass --root DIR to confine file access.\n"
        )
    if allowed_root is not None and tool_executor is _execute_tool:
        def _scoped_executor(
            name: str, arguments: dict[str, Any]
        ) -> tuple[dict[str, Any] | str, bool]:
            return _execute_tool(name, arguments, allowed_root=allowed_root)

        tool_executor = _scoped_executor
    reader = in_stream if in_stream is not None else sys.stdin.buffer
    writer = out_stream if out_stream is not None else sys.stdout.buffer
    lock = Lock()
    pending: dict[int | str, Event] = {}
    pending_bytes = 0

    def send(payload: Any, use_cl: bool) -> None:
        with lock:
            _write_stdio_frame(writer, payload, use_cl=use_cl)

    def process(request: Any) -> dict[str, Any] | None:
        return handle_mcp_message(request, tool_executor=tool_executor)

    def run(request: dict[str, Any], use_cl: bool, size: int, cancelled: Event) -> None:
        nonlocal pending_bytes
        msg_id = request["id"]
        try:
            result = None if cancelled.is_set() else process(request)
        except Exception:
            result = _jsonrpc_error(msg_id, -32603, "Local request failed")
        with lock:
            del pending[msg_id]
            pending_bytes -= size
            if not cancelled.is_set() and result is not None:
                _write_stdio_frame(writer, result, use_cl=use_cl)

    # The CLI captures stdout and stderr, so its calls cannot overlap. One
    # worker also limits peak memory for simultaneous large recording requests.
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="wflux-mcp") as worker:
        while True:
            frame = _read_next_stdio_frame(reader)
            if frame is None:
                break
            raw, use_cl = frame
            if not raw:
                error = "Invalid or oversized Content-Length" if use_cl else "Oversized JSON line"
                send(_jsonrpc_error(None, -32600, error), use_cl)
                if use_cl:
                    break
                continue
            try:
                parsed = json.loads(
                    raw.decode("utf-8"),
                    object_pairs_hook=_unique_fields,
                    parse_constant=_invalid_number,
                )
            except (ValueError, RecursionError):
                send(_jsonrpc_error(None, -32700, "Parse error"), use_cl)
                continue

            if isinstance(parsed, list):
                # Preserve old JSON-RPC batches, with one serialized call at a time.
                if not parsed or len(parsed) > _MAX_LEGACY_BATCH:
                    send(_jsonrpc_error(None, -32600, "Invalid or oversized batch"), use_cl)
                    continue
                replies = [reply for reply in worker.map(process, parsed) if reply is not None]
                if replies:
                    send(replies, use_cl)
                continue

            if isinstance(parsed, dict) and parsed.get("jsonrpc") == "2.0":
                method = parsed.get("method")
                params = parsed.get("params")
                if method == "notifications/cancelled" and "id" not in parsed:
                    target = params.get("requestId") if isinstance(params, dict) else None
                    with lock:
                        if _valid_request_id(target) and target in pending:
                            # Skip queued calls and suppress results of calls already
                            # running. A synchronous decoder may still run to completion.
                            pending[target].set()
                    continue
                msg_id = parsed.get("id")
                if _valid_request_id(msg_id):
                    with lock:
                        if msg_id in pending:
                            error = _jsonrpc_error(msg_id, -32600, "Duplicate in-flight request ID")
                        elif method in ("tools/call", "resources/read"):
                            if (
                                len(pending) >= _MAX_PENDING_CALLS
                                or pending_bytes + len(raw) > _MAX_MCP_FRAME_BYTES
                            ):
                                error = _jsonrpc_error(
                                    msg_id, -32603, "Local tool queue full. Retry later."
                                )
                            else:
                                pending[msg_id] = cancelled = Event()
                                pending_bytes += len(raw)
                                worker.submit(run, parsed, use_cl, len(raw), cancelled)
                                continue
                        else:
                            error = None
                    if error is not None:
                        send(error, use_cl)
                        continue
            reply = process(parsed)
            if reply is not None:
                send(reply, use_cl)
    return 0
