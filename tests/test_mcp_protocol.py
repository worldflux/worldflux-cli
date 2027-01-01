"""Legacy and modern MCP transport interoperability without a server dependency."""

import io
import json
from pathlib import Path
from threading import Event

import pytest

from worldflux_cli import audit_file
from worldflux_cli import mcp_server as mcp
from worldflux_cli.samples import build_warehouse_mcap_bytes

VERSION = "io.modelcontextprotocol/protocolVersion"
CAPABILITIES = "io.modelcontextprotocol/clientCapabilities"
SERVER = "io.modelcontextprotocol/serverInfo"


def request(method, request_id=1, **params):
    return {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}


def modern(method, **params):
    meta = {VERSION: "2026-07-28", CAPABILITIES: {}}
    return request(method, "req-1", _meta=meta, **params)


def tool(name, arguments, request_id=1):
    return request("tools/call", request_id, name=name, arguments=arguments)


def line(payload):
    return json.dumps(payload).encode() + b"\n"


def test_discovery_and_inline_metadata_work_without_handshake():
    for call in [
        modern("server/discover"),
        modern("tools/list"),
        modern("resources/list"),
        modern("resources/templates/list"),
        modern("resources/read", uri="worldflux://rules/wf-12"),
    ]:
        reply = mcp.handle_mcp_message(call)
        assert reply["id"] == "req-1"
        result = reply["result"]
        assert result["resultType"] == "complete"
        assert result["_meta"][SERVER] == {"name": "worldflux-cli-mcp", "version": mcp.__version__}
        assert result["cacheScope"] == "private" and result["ttlMs"] == 0

    discovery = mcp.handle_mcp_message(modern("server/discover"))["result"]
    assert discovery["supportedVersions"] == list(mcp.SUPPORTED_PROTOCOL_VERSIONS)
    assert {"tools", "resources"} <= discovery["capabilities"].keys()
    for version in mcp.LEGACY_PROTOCOL_VERSIONS:
        response = mcp.handle_mcp_message(request("initialize", protocolVersion=version))
        assert response["result"]["protocolVersion"] == version
        assert "resultType" not in response["result"]
    inline = mcp.handle_mcp_message(
        modern("tools/call", name="worldflux_explain", arguments={"rule_id": "P03"})
    )["result"]
    assert "ttlMs" not in inline and "cacheScope" not in inline
    assert inline["structuredContent"]["gates"][0]["code"] == "P03"


def test_per_request_versions_and_capabilities_do_not_leak_between_clients():
    unsupported = request("server/discover", 0, _meta={VERSION: "future", CAPABILITIES: {}})
    response = mcp.handle_mcp_message(unsupported)
    assert response["id"] == 0
    assert response["error"]["code"] == -32022
    assert response["error"]["data"] == {
        "requested": "future",
        "supported": list(mcp.SUPPORTED_PROTOCOL_VERSIONS),
    }
    for meta in (
        {},
        {VERSION: "2026-07-28"},
        {VERSION: "2026-07-28", CAPABILITIES: []},
        {CAPABILITIES: {}},
    ):
        assert (
            mcp.handle_mcp_message(request("server/discover", _meta=meta))["error"]["code"]
            == -32602
        )
    assert "result" in mcp.handle_mcp_message(modern("tools/list"))
    assert "resultType" not in mcp.handle_mcp_message(request("tools/list"))["result"]
    assert mcp.handle_mcp_message(modern("ping"))["error"]["code"] == -32601
    assert mcp.handle_mcp_message(request("ping"))["result"] == {}


@pytest.mark.parametrize("bad_id", [True, False, None, [], {}, 1.5])
def test_invalid_ids_are_never_treated_as_notifications_or_reflected(bad_id):
    reply = mcp.handle_mcp_message(request("ping", bad_id))
    assert reply["error"]["code"] == -32600 and reply["id"] is None


def test_protocol_errors_keep_ids_and_notifications_are_silent():
    for request_obj, code in [
        ({"jsonrpc": "2.0", "id": "xyz", "method": "tools/list", "params": []}, -32602),
        (request("unknown", "xyz"), -32601),
        (request("tools/call", "xyz", name="missing"), -32602),
        (tool("worldflux_doctor", [], "xyz"), -32602),
        (tool("worldflux_doctor", None, "xyz"), -32602),
    ]:
        reply = mcp.handle_mcp_message(request_obj)
        assert reply["id"] == "xyz" and reply["error"]["code"] == code
    for method in ("notifications/initialized", "notifications/cancelled", "tools/call", "unknown"):
        assert mcp.handle_mcp_message({"jsonrpc": "2.0", "method": method}) is None


@pytest.mark.parametrize(
    "name,args,field",
    [
        ("audit", {}, "path"),
        ("audit", {"path": "x", "profile": "unknown"}, "profile"),
        ("audit", {"path": "x", "ignore_non_kinemetic": True}, "ignore_non_kinemetic"),
        ("audit", {"path": "x", "ignore_non_kinematic": "false"}, "ignore_non_kinematic"),
        (
            "diff",
            {"baseline_path": "a", "candidate_path": "b", "ignore_non_kinematic": 1},
            "ignore_non_kinematic",
        ),
        ("curate", {"path": "x", "check_video": None}, "check_video"),
        ("curate", {"path": "x", "k_iqr": -1}, "k_iqr"),
        ("curate", {"path": "x", "k_iqr": float("nan")}, "k_iqr"),
        ("chunk_audit", {"path": "x", "chunk_size": True}, "chunk_size"),
        ("chunk_audit", {"path": "x", "chunk_size": 1.7}, "chunk_size"),
        ("chunk_audit", {"path": "x", "control_hz": 0}, "control_hz"),
        ("chunk_audit", {"path": "x", "max_inference_ms": float("inf")}, "max_inference_ms"),
        ("runtime_audit", {"path": "x", "ignore_non_kinematic": False, "unknown": 1}, "unknown"),
        ("inspect_onnx", {"model_path": "   "}, "model_path"),
        ("sim_check", {"sim_config_path": "x", "deploy_hz": "30"}, "deploy_hz"),
        ("mod_gate", {"baseline_path": "a", "candidate_path": "b", "mass_kg": -1}, "mass_kg"),
        ("explain", {"rule_id": 12}, "rule_id"),
        ("doctor", {"all": True}, "all"),
    ],
)
def test_tool_input_errors_are_actionable_before_executor(name, args, field):
    def unexpected(*_):
        pytest.fail("invalid tool arguments reached execution")

    response = mcp.handle_mcp_message(tool("worldflux_" + name, args), tool_executor=unexpected)
    assert response["result"]["isError"] is True
    assert field in response["result"]["content"][0]["text"]


def test_tool_schemas_match_metadata_and_structured_receipts(tmp_path: Path, monkeypatch):
    listing = mcp.handle_mcp_message(modern("tools/list"))["result"]["tools"]
    assert all(t["inputSchema"]["additionalProperties"] is False for t in listing)
    assert all(t["annotations"] == {"readOnlyHint": True, "openWorldHint": False} for t in listing)
    source = tmp_path / "シフト.mcap"
    github_output = tmp_path / "outputs"
    github_summary = tmp_path / "summary"
    monkeypatch.setenv("GITHUB_OUTPUT", str(github_output))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(github_summary))
    original = build_warehouse_mcap_bytes()
    source.write_bytes(original)
    expected = audit_file(source)
    assert not expected.passed
    for i in range(16):
        result = mcp.handle_mcp_message(tool("worldflux_audit", {"path": str(source)}, i))["result"]
        assert result["isError"] is False
        assert result["structuredContent"] == json.loads(result["content"][0]["text"])
        assert result["structuredContent"]["passed"] is False
        assert result["structuredContent"]["report_sha256"] == expected.report_sha256
    assert source.read_bytes() == original
    assert not github_output.exists()
    assert not github_summary.exists()


def test_report_limit_is_an_error_without_partial_receipt(monkeypatch):
    monkeypatch.setattr(mcp, "_MAX_TOOL_TEXT_SIZE", 20)
    call = tool("worldflux_doctor", {})
    result = mcp.handle_mcp_message(call, tool_executor=lambda *_: ({"large": "a" * 512}, False))
    assert result["result"]["isError"]
    assert "structuredContent" not in result["result"]
    assert "output limit" in result["result"]["content"][0]["text"]


def test_unknown_flags_and_nonlocal_paths_fail_before_file_access():
    for call in [
        tool("worldflux_explain", {"rule_id": "--help"}),
        tool("worldflux_audit", {"path": "https://example.invalid/run.mcap"}),
        tool("worldflux_audit", {"path": r"\\example.invalid\share\run.mcap"}),
    ]:
        result = mcp.handle_mcp_message(call)["result"]
        assert result["isError"]
        assert "structuredContent" not in result
        assert "Traceback" not in result["content"][0]["text"]


def test_oversized_lines_malformed_json_and_invalid_utf8_recover(monkeypatch):
    monkeypatch.setattr(mcp, "_MAX_MCP_FRAME_BYTES", 128)
    stream = (
        b"x" * 10000
        + line(request("ping", 9))
        + b'{"jsonrpc":"2.0","id":1,"method":"ping","method":"tools/list"}\n'
        + b'{"id":NaN}\n'
        + b'{"id":"\xff"}\n'
        + b"bad json\n"
        + line(request("ping", 2))
    )
    out = io.BytesIO()
    assert mcp.serve_mcp_stdio(io.BytesIO(stream), out) == 0
    responses = [json.loads(row) for row in out.getvalue().splitlines()]
    assert [r["error"]["code"] for r in responses[:-1]] == [-32600, -32700, -32700, -32700, -32700]
    assert responses[-1] == {"jsonrpc": "2.0", "id": 2, "result": {}}


@pytest.mark.parametrize(
    "length", [b"1_2", b"-1", b"999999999", b"10\r\nContent-Length: 4", b"120"]
)
def test_broken_content_length_never_executes_its_body(length):
    frame = b"Content-Length: " + length + b"\r\n\r\n" + line(tool("worldflux_doctor", {}))
    output = io.BytesIO()
    mcp.serve_mcp_stdio(
        io.BytesIO(frame), output, tool_executor=lambda *_: pytest.fail("executed malformed frame")
    )
    head, body = output.getvalue().split(b"\r\n\r\n")
    assert head == f"Content-Length: {len(body)}".encode()
    assert json.loads(body)["error"]["code"] == -32600


def test_queue_is_bounded_and_cancellation_drops_queued_and_active_outputs(monkeypatch):
    monkeypatch.setattr(mcp, "_MAX_PENDING_CALLS", 2)
    started, release = Event(), Event()
    seen = []

    def execute(name, args):
        seen.append(args["rule_id"])
        started.set()
        assert release.wait(5)
        return {"gates": []}, False

    def cancel(target):
        return {
            "jsonrpc": "2.0",
            "method": "notifications/cancelled",
            "params": {"requestId": target},
        }

    frames = iter(
        [
            tool("worldflux_explain", {"rule_id": "P01"}, 1),
            tool("worldflux_explain", {"rule_id": "P02"}, 2),
            tool("worldflux_explain", {"rule_id": "P03"}, 3),
            request("ping", 2),
            cancel(99),
            cancel({}),
            cancel(2),
            cancel(1),
            request("ping", 4),
        ]
    )

    class Input:
        def readline(self, limit):
            item = next(frames, None)
            if item is None:
                release.set()
                return b""
            if item.get("id") != 1:
                assert started.wait(5)
            return line(item)

    output = io.BytesIO()
    assert mcp.serve_mcp_stdio(Input(), output, tool_executor=execute) == 0
    responses = [json.loads(row) for row in output.getvalue().splitlines()]
    assert seen == ["P01"]
    assert [r["id"] for r in responses] == [3, 2, 4]
    assert "queue full" in responses[0]["error"]["message"]
    assert "Duplicate" in responses[1]["error"]["message"]
    assert responses[-1]["result"] == {}


def test_oversized_json_with_carriage_returns_cannot_split_into_two_requests(monkeypatch):
    monkeypatch.setattr(mcp, "_MAX_MCP_FRAME_BYTES", 128)
    head = line(request("ping", 1)).rstrip(b"\n")
    stream = head.ljust(130, b"\r") + line(request("ping", 2)) + line(request("ping", 3))
    out = io.BytesIO()
    mcp.serve_mcp_stdio(io.BytesIO(stream), out)
    replies = [json.loads(row) for row in out.getvalue().splitlines()]
    assert len(replies) == 2
    assert replies[0]["error"]["code"] == -32600
    assert replies[1]["id"] == 3


@pytest.mark.parametrize("padding", [50, 200])
def test_content_length_header_budget_includes_padding_and_terminators(monkeypatch, padding):
    monkeypatch.setattr(mcp, "_MAX_MCP_HEADER_BYTES", 48)
    monkeypatch.setattr(mcp, "_MAX_MCP_FRAME_BYTES", 128)
    body = line(tool("worldflux_doctor", {}))
    header = f"Content-Length: {len(body)}".encode().ljust(padding) + b"\r\n\r\n"
    output = io.BytesIO()
    mcp.serve_mcp_stdio(
        io.BytesIO(header + body), output, tool_executor=lambda *_: pytest.fail("ran body")
    )
    assert json.loads(output.getvalue().split(b"\r\n\r\n")[1])["error"]["code"] == -32600


def test_mcp_text_limit_measures_utf8_bytes_and_bounds_error_details(monkeypatch):
    monkeypatch.setattr(mcp, "_MAX_TOOL_TEXT_SIZE", 120)
    call = tool("worldflux_doctor", {})
    for size, failed in [(40, False), (41, True)]:
        reply = mcp.handle_mcp_message(call, tool_executor=lambda *_: ("界" * size, False))
        assert reply["result"]["isError"] is failed

    def failed_call(*args):
        raise ValueError("界" * 200)

    result = mcp.handle_mcp_message(call, tool_executor=failed_call)["result"]
    assert result["isError"] and len(result["content"][0]["text"].encode()) <= 120


def test_mcp_disallows_special_files_before_starting_cli(tmp_path, monkeypatch):
    import os

    if not hasattr(os, "mkfifo"):
        pytest.skip("POSIX FIFO")
    pipe = tmp_path / "data.onnx"
    os.mkfifo(pipe)
    monkeypatch.setattr(mcp, "_invoke_cli", lambda *_a, **_k: pytest.fail("opened pipe"))
    message = tool("worldflux_inspect_onnx", {"model_path": str(pipe)})
    result = mcp.handle_mcp_message(message, allowed_root=tmp_path)["result"]
    assert result["isError"] and "regular file" in result["content"][0]["text"]
