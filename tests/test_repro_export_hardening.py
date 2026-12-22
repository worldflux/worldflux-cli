"""Regression tests for atomic diff exports and minimal repro PII/topic redaction."""
from __future__ import annotations

import errno
import json
import os
from pathlib import Path
import re
from unittest import mock

import pytest

from worldflux_cli.cli import _atomic_write_text, main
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
    assert version == worldflux_cli.__version__ == "2.6.1"
