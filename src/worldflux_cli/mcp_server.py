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
                "control_hz": {"type": "number", "exclusiveMinimum": 0, "default": 30.0},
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


def _invoke_cli(argv: list[str]) -> tuple[int, str, str]:
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    rc = 0
    try:
        with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
            args = _cli_parser().parse_args(argv)
            args._mcp_read_only = True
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
        rc, out, err = _invoke_cli(argv)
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
        rc, out, err = _invoke_cli(argv)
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
        rc, out, err = _invoke_cli(argv)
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
        rc, out, err = _invoke_cli(argv)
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
        rc, out, err = _invoke_cli(argv)
    elif name == "worldflux_chunk_audit":
        target = resolve(arguments.get("path"), "path")
        argv = ["chunk-audit", str(target), "--json"]
        for key in ("chunk_size", "control_hz", "max_inference_ms", "max_gap_ms", "boundary_spike_ratio", "max_stale_repeat"):
            if key in arguments:
                argv.extend(["--" + key.replace("_", "-"), str(arguments[key])])
        if arguments.get("ignore_non_kinematic"):
            argv.append("--ignore-non-kinematic")
        rc, out, err = _invoke_cli(argv)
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
        rc, out, err = _invoke_cli(argv)
    elif name == "worldflux_inspect_onnx":
        model = resolve(arguments.get("model_path"), "model_path", allow_dir=False)
        rc, out, err = _invoke_cli(["inspect-onnx", str(model), "--format", "json"])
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
        rc, out, err = _invoke_cli(argv)
    else:
        raise ValueError(f"Unknown MCP tool: {name}")

    if out:
        try:
            parsed = json.loads(out)
            if isinstance(parsed, dict):
                is_err = (rc != 0) and ("error" in parsed)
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
            if len(text) > _MAX_TOOL_TEXT_SIZE:
                raise ValueError(
                    "Report exceeds the MCP output limit. Run wflux locally to save the full report."
                )
            output = {"structuredContent": payload} if isinstance(payload, dict) else {}
            return success(content=[{"type": "text", "text": text}], isError=is_error, **output)
        except Exception as exc:
            detail = f"WorldFlux MCP error ({name}): {exc}"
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
_MAX_PENDING_CALLS = 8
_MAX_LEGACY_BATCH = 32


def _read_next_stdio_frame(stream: BinaryIO) -> tuple[bytes, bool] | None:
    """Return a bounded payload, or an empty payload on a framing error."""
    while True:
        line = stream.readline(_MAX_MCP_FRAME_BYTES + 2)
        if not line:
            return None
        if len(line.rstrip(b"\r\n")) > _MAX_MCP_FRAME_BYTES:
            # Drain just this line. Never interpret its tail as a second request.
            while line and not line.endswith(b"\n"):
                line = stream.readline(64 * 1024)
            return b"", False
        line = line.strip()
        if not line:
            continue
        if not line.lower().startswith(b"content-length:"):
            return line, False

        # Legacy Content-Length transport. Resynchronization is ambiguous after
        # a bad length, so report it once and close instead of executing the body.
        raw_len = line.split(b":", 1)[1].strip()
        if not raw_len.isdigit() or len(raw_len) > 10:
            return b"", True
        length = int(raw_len)
        if length < 1 or length > _MAX_MCP_FRAME_BYTES:
            return b"", True
        remaining = _MAX_MCP_HEADER_BYTES - len(line)
        while remaining > 0:
            header = stream.readline(remaining + 1)
            if not header or len(header) > remaining:
                return b"", True
            if header in (b"\r\n", b"\n"):
                body = stream.read(length)
                return (body if len(body) == length else b""), True
            if header.strip().lower().startswith(b"content-length:"):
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
