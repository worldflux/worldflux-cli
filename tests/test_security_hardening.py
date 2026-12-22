"""Security hardening regression tests for RFC 3161 and MCP stdio server."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import pytest

CLI_SRC = Path(__file__).resolve().parents[1] / "src"
if str(CLI_SRC) not in sys.path:
    sys.path.insert(0, str(CLI_SRC))

from worldflux_cli.mcp_server import (  # noqa: E402
    _MAX_MCP_FRAME_BYTES,
    _MAX_MCP_HEADER_BYTES,
    _resolve_existing_path,
    handle_mcp_message,
    serve_mcp_stdio,
)
from worldflux_cli.rfc3161 import (  # noqa: E402
    MAX_TSA_TIMEOUT_SEC,
    MAX_TSR_BYTES,
    _clamp_timeout,
    _verify_openssl_ts,
    request_timestamp_token,
)


def test_rfc3161_rejects_plaintext_http_and_invalid_timeout() -> None:
    digest = hashlib.sha256(b"artifact").digest()
    with pytest.raises(ValueError, match="Plaintext http://"):
        request_timestamp_token(digest, "http://insecure.example/tsr")

    assert _clamp_timeout(999.0) == MAX_TSA_TIMEOUT_SEC
    for bad in (0.0, -1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            _clamp_timeout(bad)  # type: ignore[arg-type]


def test_rfc3161_rejects_redirect_oversized_response_and_handles_timeout(tmp_path: Path) -> None:
    digest = hashlib.sha256(b"artifact").digest()

    class _RedirectOpener:
        def open(self, req, timeout=10.0):
            raise RuntimeError("TSA redirect blocked (HTTP 302 -> 'https://evil.example/tsr').")

    with patch("worldflux_cli.rfc3161.urllib.request.build_opener", return_value=_RedirectOpener()):
        with pytest.raises(RuntimeError, match="TSA redirect blocked"):
            request_timestamp_token(digest, "https://freetsa.org/tsr")

    class _OversizedResp(io.BytesIO):
        status = 200

        def __enter__(self):  # type: ignore[override]
            return self

        def __exit__(self, *args):  # type: ignore[override]
            self.close()

    class _OversizedOpener:
        def open(self, req, timeout=10.0):
            return _OversizedResp(b"\x30" * (MAX_TSR_BYTES + 10))

    with patch("worldflux_cli.rfc3161.urllib.request.build_opener", return_value=_OversizedOpener()):
        with pytest.raises(ValueError, match="maximum allowed size"):
            request_timestamp_token(digest, "https://freetsa.org/tsr")

    ca = tmp_path / "ca.pem"
    ca.write_text("dummy", encoding="utf-8")
    with patch("worldflux_cli.rfc3161.shutil.which", return_value="openssl"):
        with patch(
            "worldflux_cli.rfc3161.subprocess.run",
            side_effect=subprocess.TimeoutExpired(cmd="openssl", timeout=1.0),
        ):
            ok, msg = _verify_openssl_ts(b"\x30\x00", digest, ca, timeout_sec=1.0)
            assert ok is False
            assert "timed out" in msg


def test_mcp_allowed_root_confinement(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    inside = root / "ok.jsonl"
    inside.write_text("{}\n", encoding="utf-8")
    outside = tmp_path / "secret.jsonl"
    outside.write_text("{}\n", encoding="utf-8")

    assert _resolve_existing_path(str(inside), "path", allowed_root=root) == inside.resolve()
    with pytest.raises(PermissionError, match="outside allowed --root"):
        _resolve_existing_path(str(outside), "path", allowed_root=root)

    reply = handle_mcp_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "worldflux_audit", "arguments": {"path": str(outside)}},
        },
        allowed_root=root,
    )
    assert reply is not None
    assert reply["result"]["isError"] is True
    assert "outside allowed --root" in reply["result"]["content"][0]["text"]


def test_mcp_stdio_rejects_bad_content_length_and_header_overflow() -> None:
    # Oversized Content-Length
    oversized = f"Content-Length: {_MAX_MCP_FRAME_BYTES + 1}\r\n\r\n".encode("ascii")
    out_buf = io.BytesIO()
    assert serve_mcp_stdio(io.BytesIO(oversized), out_buf) == 0
    reply = json.loads(out_buf.getvalue().decode("utf-8").split("\r\n\r\n", 1)[1])
    assert reply["error"]["code"] == -32600

    # Header-bytes overflow
    pad_lines = b"X-Pad: " + (b"a" * 100) + b"\r\n"
    count = (_MAX_MCP_HEADER_BYTES // len(pad_lines)) + 2
    many_headers = b"Content-Length: 2\r\n" + (pad_lines * count) + b"\r\n{}"
    out_buf = io.BytesIO()
    assert serve_mcp_stdio(io.BytesIO(many_headers), out_buf) == 0
    reply = json.loads(out_buf.getvalue().decode("utf-8").split("\r\n\r\n", 1)[1])
    assert reply["error"]["code"] == -32600

    # Duplicate Content-Length
    dup_cl = b"Content-Length: 2\r\nContent-Length: 2\r\n\r\n{}"
    out_buf = io.BytesIO()
    assert serve_mcp_stdio(io.BytesIO(dup_cl), out_buf) == 0
    reply = json.loads(out_buf.getvalue().decode("utf-8").split("\r\n\r\n", 1)[1])
    assert reply["error"]["code"] == -32600
