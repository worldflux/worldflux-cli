"""Exercise the stdio server through the optional official MCP Python client.

Install mcp==2.4.0 and the checkout in an isolated Python 3.12 environment.
The reference is a typed MCPServer wrapper around the same audit function.
This probes request handling and result fidelity, not detector accuracy.
"""

import asyncio
from importlib.metadata import version
import json
from pathlib import Path
import sys
import tempfile
from typing import Literal

from mcp import Client, StdioServerParameters
from mcp.server import MCPServer
from mcp.types import ToolAnnotations
from pydantic import StrictBool, StrictStr

from worldflux_cli import POLICY_PROFILES, audit_file
from worldflux_cli.samples import build_warehouse_mcap_bytes


def reference():
    server = MCPServer("reference", version=version("mcp"), log_level="CRITICAL")

    @server.tool(annotations=ToolAnnotations(read_only_hint=True, open_world_hint=False))
    def worldflux_audit(
        path: StrictStr,
        ignore_non_kinematic: StrictBool = False,
        profile: Literal["iso15066", "warehouse-amr", "hospital-sidewalk"] = "iso15066",
    ) -> dict[str, object]:
        """Audit the local fixture using the same scoring code."""
        return audit_file(
            Path(path),
            policy=POLICY_PROFILES[profile],
            allow_non_kinematic_topics=ignore_non_kinematic,
        ).to_dict()

    @server.resource("worldflux://rules/wf-12")
    def rules() -> str:
        return "Test resource"

    server.run()


async def probe(args: list[str], mode: str, path: Path) -> dict:
    before = path.read_bytes()
    expected = audit_file(path)
    request = {"path": str(path)}
    server = StdioServerParameters(command=sys.executable, args=["-I", *args])
    async with Client(server, mode=mode, read_timeout_seconds=15) as client:
        listing = await client.list_tools()
        tool = next(t for t in listing.tools if t.name == "worldflux_audit")
        outcome = {
            "protocol": client.protocol_version,
            "read_only": bool(tool.annotations and tool.annotations.read_only_hint),
            "closed_schema": tool.input_schema.get("additionalProperties") is False,
            "templates": (await client.list_resource_templates()).resource_templates == [],
            "resources": bool((await client.list_resources()).resources),
            "read": bool((await client.read_resource("worldflux://rules/wf-12")).contents),
        }

        async def call(arguments):
            return await client.call_tool("worldflux_audit", arguments)

        result = await call(request)
        report = result.structured_content or {}
        outcome.update(
            valid=not result.is_error,
            structured=bool(report),
            text_matches=json.loads(result.content[0].text) == report,
            findings_preserved=report.get("passed") is False
            and report.get("report_sha256") == expected.report_sha256,
        )
        for key, args in {
            "missing_path": {},
            "bad_path": {"path": str(path) + ".missing"},
            "bad_type": dict(request, ignore_non_kinematic="false"),
            "bad_policy": dict(request, profile="invalid"),
            "unknown_option": dict(request, ignore_non_kinemetic=True),
            "null_skip": dict(request, ignore_non_kinematic=None),
        }.items():
            outcome[key] = (await call(args)).is_error

        profiles = ["iso15066", "warehouse-amr", "hospital-sidewalk", "iso15066"]
        responses = await asyncio.gather(*(call(dict(request, profile=p)) for p in profiles))
        outcome["concurrent_ids"] = all(
            (reply.structured_content or {}).get("report_sha256")
            == audit_file(path, policy=POLICY_PROFILES[p]).report_sha256
            for p, reply in zip(profiles, responses, strict=True)
        )
        for _ in range(12):
            reply = await call(request)
            if reply.is_error or reply.structured_content != report:
                outcome["recovery"] = False
                break
        else:
            outcome["recovery"] = True
        outcome["unchanged"] = path.read_bytes() == before
        return outcome


async def main():
    results = {}
    with tempfile.TemporaryDirectory() as root:
        path = Path(root) / "warehouse shift.mcap"
        path.write_bytes(build_warehouse_mcap_bytes())
        for label, args in (
            ("reference", [str(Path(__file__).resolve()), "--reference"]),
            ("cli", ["-m", "worldflux_cli.cli", "mcp"]),
        ):
            results[label] = {
                mode: await probe(args, mode, path) for mode in ("legacy", "auto", "2026-07-28")
            }
    print(json.dumps({"sdk": version("mcp"), "results": results}, indent=2))
    for mode, checks in results["cli"].items():
        expected = "2025-11-25" if mode == "legacy" else "2026-07-28"
        if checks["protocol"] != expected or not all(checks.values()):
            return 1
    return 0


if __name__ == "__main__":
    if sys.argv[1:] == ["--reference"]:
        reference()
    else:
        raise SystemExit(asyncio.run(main()))
