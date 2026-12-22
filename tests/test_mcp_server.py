"""Tests for the zero-dependency stdio JSON-RPC 2.0 MCP server (`wflux mcp`)."""

from __future__ import annotations

import io
import json
from pathlib import Path
import sys

CLI_SRC = Path(__file__).resolve().parents[1] / "src"
if str(CLI_SRC) not in sys.path:
    sys.path.insert(0, str(CLI_SRC))

from worldflux_cli import __version__  # noqa: E402
from worldflux_cli.cli import main as cli_main  # noqa: E402
from worldflux_cli.mcp_server import handle_mcp_message, serve_mcp_stdio  # noqa: E402


def _frame_cl(payload: dict[str, object]) -> bytes:
    raw = json.dumps(payload).encode("utf-8")
    return f"Content-Length: {len(raw)}\r\n\r\n".encode("ascii") + raw


def test_mcp_initialize_ping_list_and_resources() -> None:
    init_reply = handle_mcp_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2025-06-18"},
        }
    )
    assert init_reply is not None
    assert init_reply["result"]["protocolVersion"] == "2025-06-18"
    assert init_reply["result"]["serverInfo"]["name"] == "worldflux-cli-mcp"
    assert init_reply["result"]["serverInfo"]["version"] == __version__

    assert handle_mcp_message({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None

    ping_reply = handle_mcp_message({"jsonrpc": "2.0", "id": 2, "method": "ping"})
    assert ping_reply == {"jsonrpc": "2.0", "id": 2, "result": {}}

    tools_reply = handle_mcp_message({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})
    assert tools_reply is not None
    names = {tool["name"] for tool in tools_reply["result"]["tools"]}
    assert names == {
        "worldflux_audit",
        "worldflux_diff",
        "worldflux_curate",
        "worldflux_chunk_audit",
        "worldflux_sim_check",
        "worldflux_runtime_audit",
        "worldflux_inspect_onnx",
        "worldflux_mod_gate",
        "worldflux_explain",
        "worldflux_doctor",
    }

    res_list = handle_mcp_message({"jsonrpc": "2.0", "id": 4, "method": "resources/list"})
    assert res_list is not None
    assert len(res_list["result"]["resources"]) == 2

    res_read = handle_mcp_message(
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "resources/read",
            "params": {"uri": "worldflux://agent-manifest"},
        }
    )
    assert res_read is not None
    manifest_doc = json.loads(res_read["result"]["contents"][0]["text"])
    assert manifest_doc["mcp_server"]["stdio"] == {"command": "wflux", "args": ["mcp"]}


def test_mcp_tools_execute_offline_verification(tmp_path: Path) -> None:
    assert cli_main(["sample", "--preset", "warehouse-mcap", "--out", str(tmp_path / "base.mcap")]) == 0
    assert cli_main(["sample", "--preset", "sunset-glare", "--out", str(tmp_path / "glare.jsonl")]) == 0

    sim_cfg = tmp_path / "env.json"
    sim_cfg.write_text(
        json.dumps(
            {
                "dt": 0.02,
                "joint_names": ["shoulder_pan", "elbow_flex"],
                "action_units": "rad",
            }
        ),
        encoding="utf-8",
    )
    target_cfg = tmp_path / "deploy.json"
    target_cfg.write_text(
        json.dumps(
            {
                "control_hz": 50.0,
                "joint_names": ["shoulder_pan", "elbow_flex"],
                "action_units": "rad",
            }
        ),
        encoding="utf-8",
    )

    # 1. Doctor & Explain
    doc_res = handle_mcp_message(
        {"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": {"name": "worldflux_doctor", "arguments": {}}}
    )
    assert doc_res is not None
    assert doc_res["result"]["isError"] is False
    doc_payload = json.loads(doc_res["result"]["content"][0]["text"])
    assert doc_payload["capabilities"]["mcp_stdio_server"] is True

    exp_res = handle_mcp_message(
        {
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {"name": "worldflux_explain", "arguments": {"rule_id": "P09"}},
        }
    )
    assert exp_res is not None
    assert "P09" in exp_res["result"]["content"][0]["text"]

    # 2. Audit, Diff, Curate, Chunk-Audit, Sim-Check
    audit_res = handle_mcp_message(
        {
            "jsonrpc": "2.0",
            "id": 12,
            "method": "tools/call",
            "params": {"name": "worldflux_audit", "arguments": {"path": str(tmp_path / "base.mcap")}},
        }
    )
    assert audit_res is not None
    assert audit_res["result"]["isError"] is False
    assert "report_sha256" in json.loads(audit_res["result"]["content"][0]["text"])

    diff_res = handle_mcp_message(
        {
            "jsonrpc": "2.0",
            "id": 13,
            "method": "tools/call",
            "params": {
                "name": "worldflux_diff",
                "arguments": {
                    "baseline_path": str(tmp_path / "base.mcap"),
                    "candidate_path": str(tmp_path / "glare.jsonl"),
                },
            },
        }
    )
    assert diff_res is not None
    assert diff_res["result"]["isError"] is False

    cur_res = handle_mcp_message(
        {
            "jsonrpc": "2.0",
            "id": 14,
            "method": "tools/call",
            "params": {"name": "worldflux_curate", "arguments": {"path": str(tmp_path / "glare.jsonl")}},
        }
    )
    assert cur_res is not None
    assert "curation_sha256" in json.loads(cur_res["result"]["content"][0]["text"])

    ca_res = handle_mcp_message(
        {
            "jsonrpc": "2.0",
            "id": 15,
            "method": "tools/call",
            "params": {
                "name": "worldflux_chunk_audit",
                "arguments": {"path": str(tmp_path / "glare.jsonl"), "chunk_size": 16, "control_hz": 30},
            },
        }
    )
    assert ca_res is not None
    assert "chunk_audit_sha256" in json.loads(ca_res["result"]["content"][0]["text"])

    sc_res = handle_mcp_message(
        {
            "jsonrpc": "2.0",
            "id": 16,
            "method": "tools/call",
            "params": {
                "name": "worldflux_sim_check",
                "arguments": {"sim_config_path": str(sim_cfg), "target_path": str(target_cfg)},
            },
        }
    )
    assert sc_res is not None
    assert json.loads(sc_res["result"]["content"][0]["text"])["passed"] is True

    # 3. Missing path returns structured isError instead of crashing
    missing_res = handle_mcp_message(
        {
            "jsonrpc": "2.0",
            "id": 17,
            "method": "tools/call",
            "params": {"name": "worldflux_audit", "arguments": {"path": str(tmp_path / "missing.mcap")}},
        }
    )
    assert missing_res is not None
    assert missing_res["result"]["isError"] is True


def test_mcp_stdio_framing_and_quickstart_mcp_config(tmp_path: Path, capsys) -> None:
    # 1. Newline-delimited JSON-RPC framing + malformed JSON error recovery
    ndjson_in = (
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}})
        + "\n{not valid json\n"
        + json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"})
        + "\n"
        + json.dumps({"jsonrpc": "2.0", "id": 2, "method": "ping"})
        + "\n"
    ).encode("utf-8")
    out_buf = io.BytesIO()
    rc = serve_mcp_stdio(io.BytesIO(ndjson_in), out_buf)
    assert rc == 0
    lines = [json.loads(line) for line in out_buf.getvalue().decode("utf-8").splitlines() if line.strip()]
    assert [line["id"] for line in lines] == [1, None, 2]
    assert lines[1]["error"]["code"] == -32700

    # 2. Content-Length LSP-style framing
    cl_in = _frame_cl({"jsonrpc": "2.0", "id": 99, "method": "ping"})
    cl_out = io.BytesIO()
    assert serve_mcp_stdio(io.BytesIO(cl_in), cl_out) == 0
    raw_cl_out = cl_out.getvalue().decode("utf-8")
    assert "Content-Length:" in raw_cl_out
    assert '"id":99' in raw_cl_out

    # 3. wflux quickstart --mcp writes .mcp.json snippet cleanly
    mcp_file = tmp_path / ".mcp.json"
    assert (
        cli_main(
            [
                "quickstart",
                "--dir",
                str(tmp_path),
                "--demo",
                "--no-ci",
                "--mcp",
                "--write-mcp-config",
                str(mcp_file),
                "--format",
                "json",
            ]
        )
        == 0
    )
    qs_payload = json.loads(capsys.readouterr().out)
    assert qs_payload["mcp_server"]["command"] == "wflux mcp"
    written = json.loads(mcp_file.read_text(encoding="utf-8"))
    assert written["mcpServers"]["worldflux"]["command"] == "uvx"
