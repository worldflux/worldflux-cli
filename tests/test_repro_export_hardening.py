"""Regression tests for atomic diff exports and minimal repro PII/topic redaction."""
from __future__ import annotations

import errno
import json
import os
from pathlib import Path
import re
from unittest import mock

import pytest

from worldflux_cli import __version__
from worldflux_cli.cli import _atomic_write_text, main, run_cli
from worldflux_cli.evaluator import (
    _REPRO_SAMPLE_KEYS,
    _validate_repro_sample_row,
    audit_bytes,
    build_minimal_repro_slice,
    diff_reports,
)


def test_repro_slice_excludes_raw_pii_and_redacts_sensitive_topics() -> None:
    baseline = "\n".join([
        json.dumps({"tick": 0, "timestamp": 0.0, "navigation": {"ego_speed_mps": 0.8}, "sensor_state": {"min_clearance_m": 1.8}}),
        json.dumps({"tick": 1, "timestamp": 1.0, "navigation": {"ego_speed_mps": 0.8}, "sensor_state": {"min_clearance_m": 1.8}}),
    ]).encode("utf-8")
    candidate = "\n".join([
        json.dumps({
            "tick": 0,
            "timestamp": 0.0,
            "navigation": {"ego_speed_mps": 0.8},
            "sensor_state": {"min_clearance_m": 1.8},
            "operator_name": "Alice",
            "face_mesh": [1, 2, 3],
        }),
        json.dumps({
            "tick": 1,
            "timestamp": 1.0,
            "navigation": {"ego_speed_mps": 1.5},
            "sensor_state": {"min_clearance_m": 0.5},
            "driver_id": "SECRET-123",
            "scenario_id": "SITE-SECRET-42",
        }),
    ]).encode("utf-8")

    rb = audit_bytes("base.jsonl", baseline)
    rc = audit_bytes("cand.jsonl", candidate)
    rc.evaluated_topics.extend([
        "/ops/alice@example.com/pose",
        "/net/192.168.10.22/state",
        "/id/123-45-6789/dbg",
        "/tel/415-555-0199/log",
        "face_embedding",
    ])
    diff = diff_reports(rb, rc)
    sl = build_minimal_repro_slice(diff)
    blob = json.dumps(sl)

    for row in sl["baseline_samples"] + sl["candidate_samples"]:
        assert set(row).issubset(_REPRO_SAMPLE_KEYS)
        _validate_repro_sample_row(row)
    with pytest.raises(ValueError, match="must be numeric or null"):
        _validate_repro_sample_row({"sec": "alice@example.com", "tick": 0})
    with pytest.raises(ValueError, match="disallowed non-allowlisted keys"):
        _validate_repro_sample_row({"sec": 0.0, "driver_id": "SECRET"})
    assert "Alice" not in blob
    assert "SECRET-123" not in blob
    assert "SITE-SECRET-42" not in blob
    assert "face_mesh" not in blob
    assert "alice@example.com" not in blob
    assert "192.168.10.22" not in blob
    assert "123-45-6789" not in blob
    assert "415-555-0199" not in blob
    assert "face_embedding" not in blob


def test_atomic_write_text_refuses_directory_and_preserves_existing_on_failure(tmp_path: Path) -> None:
    out_dir = tmp_path / "repro"
    out_dir.mkdir()
    with pytest.raises(IsADirectoryError):
        _atomic_write_text(out_dir, "{}")

    target = tmp_path / "repro.json"
    target.write_text("{\"keep\": true}\n", encoding="utf-8")
    with mock.patch("worldflux_cli.cli.os.replace", side_effect=OSError("disk full")):
        with pytest.raises(OSError, match="disk full"):
            _atomic_write_text(target, "{\"corrupt\": true}\n")

    assert target.read_text(encoding="utf-8") == "{\"keep\": true}\n"
    assert list(tmp_path.glob(".*.tmp")) == []

    # Transient PermissionError (e.g. Windows AV/indexer lock) retries and succeeds
    real_replace = os.replace
    calls = {"n": 0}

    def flaky_replace(src: Path | str, dst: Path | str) -> None:
        calls["n"] += 1
        if calls["n"] == 1:
            raise PermissionError("transient lock")
        real_replace(src, dst)

    with mock.patch("worldflux_cli.cli.os.replace", side_effect=flaky_replace):
        _atomic_write_text(target, "{\"updated\": true}\n")
    assert calls["n"] == 2
    assert target.read_text(encoding="utf-8") == "{\"updated\": true}\n"

    # Persistent PermissionError preserves existing content and cleans up temp file
    with mock.patch("worldflux_cli.cli.os.replace", side_effect=PermissionError("locked")):
        with pytest.raises(PermissionError, match="locked"):
            _atomic_write_text(target, "{\"overwrite\": true}\n")
    assert target.read_text(encoding="utf-8") == "{\"updated\": true}\n"
    assert list(tmp_path.glob(".*.tmp")) == []

    # EXDEV fails closed with actionable hint and preserves existing content
    exdev_err = OSError(errno.EXDEV, "Invalid cross-device link")
    with mock.patch("worldflux_cli.cli.os.replace", side_effect=exdev_err):
        with pytest.raises(OSError, match="crossed filesystem boundaries"):
            _atomic_write_text(target, "{\"exdev\": true}\n")
    assert target.read_text(encoding="utf-8") == "{\"updated\": true}\n"
    assert list(tmp_path.glob(".*.tmp")) == []

    # Normal success path leaves zero temp files
    _atomic_write_text(target, "{\"clean\": true}\n")
    assert target.read_text(encoding="utf-8") == "{\"clean\": true}\n"
    assert list(tmp_path.glob(".*.tmp")) == []


def test_diff_cli_preserves_existing_repro_when_candidate_missing(tmp_path: Path) -> None:
    base = tmp_path / "base.jsonl"
    base.write_text(
        json.dumps({"tick": 0, "timestamp": 0.0, "navigation": {"ego_speed_mps": 0.5}, "sensor_state": {"min_clearance_m": 1.8}}) + "\n",
        encoding="utf-8",
    )
    repro = tmp_path / "repro.json"
    repro.write_text("{\"sentinel\": \"intact\"}\n", encoding="utf-8")
    missing = tmp_path / "missing.jsonl"

    with pytest.raises(FileNotFoundError, match="Input file not found"):
        main(["diff", str(base), str(missing), "--export-repro", str(repro)])
    assert repro.read_text(encoding="utf-8") == "{\"sentinel\": \"intact\"}\n"


def test_package_version_matches_pyproject_toml() -> None:
    import worldflux_cli

    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    raw = pyproject.read_text(encoding="utf-8")
    try:
        import tomllib
    except ModuleNotFoundError:
        match = re.search(r'(?m)^version\s*=\s*"([^"]+)"\s*$', raw)
        assert match is not None
        version = match.group(1)
    else:
        version = tomllib.loads(raw)["project"]["version"]
    assert version == worldflux_cli.__version__ == "3.10.0"


def test_read_bounded_input_bytes_mcp_root_and_error_hint(tmp_path: Path, monkeypatch, capsys) -> None:
    import io
    from worldflux_cli import mcap_parser
    from worldflux_cli.cli import _format_cli_error
    from worldflux_cli.evaluator import audit_file
    from worldflux_cli.mcp_server import _resolve_existing_path, build_mcp_config_snippet, serve_mcp_stdio

    big = tmp_path / "huge.mcap"
    big.write_bytes(b"0123456789abcdef")
    monkeypatch.setattr(mcap_parser, "MAX_RAW_INPUT_BYTES", 8)
    with mock.patch.object(Path, "read_bytes", side_effect=AssertionError("read_bytes must not be called")):
        with pytest.raises(ValueError, match="mcap filter"):
            audit_file(big)

    eval_src = (Path(__file__).resolve().parents[1] / "src" / "worldflux_cli" / "evaluator.py").read_text(encoding="utf-8")
    assert "read_bounded_input_bytes(resolved)" in eval_src
    assert "read_bounded_input_bytes(src)" in eval_src

    snippet = build_mcp_config_snippet()
    assert snippet["mcpServers"]["worldflux"]["args"][-2:] == ["--root", "."]

    assert serve_mcp_stdio(io.BytesIO(b""), io.BytesIO(), allowed_root=None) == 0
    assert "--root not set" in capsys.readouterr().err

    outside = tmp_path.parent / "outside_secret_check.mcap"
    with pytest.raises(PermissionError, match="outside allowed --root"):
        _resolve_existing_path(str(outside), "path", allowed_root=tmp_path)

    hint = _format_cli_error(
        mcap_parser.UnsupportedMessageEncodingError(
            "MCAP contains 1 binary message(s) with unsupported schema(s) ['sensor_msgs/msg/PointCloud2']."
        )
    )
    assert "mcap filter in.mcap -o out.mcap" in hint
    assert "--ignore-non-kinematic" not in hint

    lic = (Path(__file__).resolve().parents[1] / "LICENSE").read_text(encoding="utf-8")
    assert lic.startswith("Business Source License 1.1")
    assert "Licensor: yoshihyoda (WorldFlux)" in lic
    assert f"WorldFlux CLI (worldflux-cli) v{__version__}" in lic
    assert "OSI-approved" in lic
    assert "Additional Use Grant:" in lic
    assert "Change Date: 2030-12-27" in lic
    assert "Change License: Apache-2.0" in lic
    assert "Covenants of Licensor" in lic
    normalized = " ".join(lic.split())
    assert "make non-production use of the Licensed Work" in normalized
    assert "fourth anniversary" in normalized
    assert "Nothing in this Additional Use Grant limits" in normalized


def test_validate_repro_sample_row_rejects_non_finite_and_negative_semantics() -> None:
    _validate_repro_sample_row({"sec": 0.0, "tick": 0, "clearance_m": 0.0, "speed_mps": -0.5, "glare": False, "collision": 0})
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="must be finite"):
            _validate_repro_sample_row({"sec": bad, "tick": 0})
        with pytest.raises(ValueError, match="must be finite"):
            _validate_repro_sample_row({"sec": 0.0, "clearance_m": bad})
        with pytest.raises(ValueError, match="must be finite"):
            _validate_repro_sample_row({"sec": 0.0, "speed_mps": bad})
        with pytest.raises(ValueError, match="must be finite"):
            _validate_repro_sample_row({"sec": 0.0, "glare": bad})
    with pytest.raises(ValueError, match="clearance_m.*non-negative"):
        _validate_repro_sample_row({"sec": 0.0, "clearance_m": -0.01})
    with pytest.raises(ValueError, match="sec.*non-negative"):
        _validate_repro_sample_row({"sec": -1.0, "tick": 0})


def test_run_cli_error_exit_code_opt_in_and_default(tmp_path: Path, monkeypatch) -> None:
    missing = str(tmp_path / "does_not_exist.jsonl")
    monkeypatch.delenv("WORLDFLUX_ERROR_EXIT_CODE", raising=False)
    monkeypatch.delenv("WORLDFLUX_DEBUG", raising=False)
    assert run_cli(["inspect", missing]) == 2

    monkeypatch.setenv("WORLDFLUX_ERROR_EXIT_CODE", "4")
    assert run_cli(["inspect", missing]) == 4

    for bad in ("0", "abc", "200", "-1"):
        monkeypatch.setenv("WORLDFLUX_ERROR_EXIT_CODE", bad)
        assert run_cli(["inspect", missing]) == 2


def test_atomic_write_text_newline_and_cmd_sign_atomic_preservation(tmp_path: Path) -> None:
    lf_file = tmp_path / "lf.txt"
    _atomic_write_text(lf_file, "a\nb\n", newline="\n")
    assert lf_file.read_bytes() == b"a\nb\n"

    target = tmp_path / "report.json"
    target.write_text('{"ok": true}\n', encoding="utf-8")
    key = tmp_path / "hmac.key"
    key.write_text("0" * 64, encoding="utf-8")
    sig_out = tmp_path / "report.sig.json"
    sig_out.write_text('{"sentinel": "sig-intact"}\n', encoding="utf-8")

    exdev_err = OSError(errno.EXDEV, "Invalid cross-device link")
    with mock.patch("worldflux_cli.cli.os.replace", side_effect=exdev_err):
        with pytest.raises(OSError, match="crossed filesystem boundaries"):
            main(["sign", str(target), "--algorithm", "hmac-sha256", "--key-file", str(key), "--out", str(sig_out)])
    assert sig_out.read_text(encoding="utf-8") == '{"sentinel": "sig-intact"}\n'
    assert list(tmp_path.glob(".*.tmp")) == []


def test_action_yml_supports_offline_and_wheelhouse_dir(tmp_path: Path) -> None:
    import shutil
    import subprocess
    import sys
    import yaml

    repo_root = Path(__file__).resolve().parents[3]
    action_dir = repo_root / "integrations" / "github-safety-action"
    config = yaml.safe_load((action_dir / "action.yml").read_text(encoding="utf-8"))
    assert config["inputs"]["wheelhouse-dir"]["default"] == ""
    assert config["inputs"]["offline"]["default"] == "false"

    install_step = next(s for s in config["runs"]["steps"] if "Install worldflux-cli" in s["name"])
    script = install_step["run"]
    assert "worldflux-cli>=3.0.0,<4.0.0" in script
    assert "--no-index" in script
    assert "--find-links" in script

    bash = (
        str(Path(os.environ["ProgramFiles"]) / "Git/bin/bash.exe")
        if sys.platform == "win32"
        else shutil.which("bash")
    )
    assert bash is not None
    script_file = tmp_path / "install.sh"
    script_file.write_text(script, encoding="utf-8", newline="\n")

    # Case 1: offline mode with pre-installed wflux stub exits 0 without pip
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stub = bin_dir / "wflux"
    stub.write_text('#!/usr/bin/env bash\necho "wflux 3.0.0"\n', encoding="utf-8", newline="\n")
    stub.chmod(0o755)
    base_env = {
        "PATH": os.pathsep.join((str(bin_dir), str(Path(sys.executable).parent), os.environ.get("PATH", ""))),
        "WF_ACTION_PATH": action_dir.as_posix(),
        "WF_INSTALL_ZSTD": "false",
        "WF_INSTALL_LZ4": "false",
        "WF_INSTALL_PARQUET": "false",
        "WF_WHEELHOUSE_DIR": "",
        "WF_OFFLINE": "true",
    }
    ok = subprocess.run([bash, "--noprofile", "--norc", str(script_file)], env=base_env, capture_output=True, text=True)
    assert ok.returncode == 0, (ok.stdout, ok.stderr)

    # Case 2: offline mode with non-existent wheelhouse-dir fails closed with exit 2
    bad_wh = subprocess.run(
        [bash, "--noprofile", "--norc", str(script_file)],
        env={**base_env, "WF_WHEELHOUSE_DIR": str(tmp_path / "missing_wh")},
        capture_output=True,
        text=True,
    )
    assert bad_wh.returncode == 2
    assert "wheelhouse-dir does not exist" in bad_wh.stderr

    # Case 3: offline mode without wheelhouse-dir or wflux fails closed with exit 2
    empty_bin = tmp_path / "empty_bin"
    empty_bin.mkdir()
    no_wflux = subprocess.run(
        [bash, "--noprofile", "--norc", str(script_file)],
        env={**base_env, "PATH": str(empty_bin)},
        capture_output=True,
        text=True,
    )
    assert no_wflux.returncode == 2
    assert "offline mode requires wheelhouse-dir" in no_wflux.stderr


def test_compliance_packs_bounded_and_dynamic_versions(tmp_path: Path, monkeypatch) -> None:
    from worldflux_cli import mcap_parser

    cli_src = Path(__file__).resolve().parents[1] / "src" / "worldflux_cli"
    assert ".read_bytes(" not in (cli_src / "compliance_packs.py").read_text(encoding="utf-8")
    assert '"version": __version__' in (cli_src / "reporter.py").read_text(encoding="utf-8")
    assert '"worldflux_cli_version": __version__' in (cli_src / "mutation_bench.py").read_text(encoding="utf-8")
    cli_py = (cli_src / "cli.py").read_text(encoding="utf-8")
    assert "return read_bounded_input_bytes(fpath)" in cli_py
    assert ".read_bytes(" not in cli_py

    # Boundary tests for read_bounded_input_bytes: 0B, at-limit, limit+1, explicit max_bytes, and missing file
    monkeypatch.setattr(mcap_parser, "MAX_RAW_INPUT_BYTES", 8)
    f_empty = tmp_path / "empty.bin"
    f_empty.write_bytes(b"")
    assert mcap_parser.read_bounded_input_bytes(f_empty) == b""
    f_at = tmp_path / "at.bin"
    f_at.write_bytes(b"12345678")
    assert mcap_parser.read_bounded_input_bytes(f_at) == b"12345678"
    f_over = tmp_path / "over.bin"
    f_over.write_bytes(b"123456789")
    with pytest.raises(ValueError, match="exceeds"):
        mcap_parser.read_bounded_input_bytes(f_over)
    f_four = tmp_path / "four.bin"
    f_four.write_bytes(b"1234")
    assert mcap_parser.read_bounded_input_bytes(f_four, max_bytes=4) == b"1234"
    f_five = tmp_path / "five.bin"
    f_five.write_bytes(b"12345")
    with pytest.raises(ValueError, match="exceeds"):
        mcap_parser.read_bounded_input_bytes(f_five, max_bytes=4)
    with pytest.raises(FileNotFoundError):
        mcap_parser.read_bounded_input_bytes(tmp_path / "missing.bin")
