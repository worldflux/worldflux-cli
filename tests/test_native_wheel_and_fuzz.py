"""Release artifact checks and deterministic, fault-injected fuzz harness tests."""

from __future__ import annotations

import base64
import csv
from email.parser import BytesParser
import hashlib
import importlib.util
import io
from pathlib import Path
import random
import stat
import subprocess
import sys
import zipfile

import pytest

from worldflux_cli import _native


def _script(name: str):
    path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


wheel = _script("build_native_wheel")
fuzz = _script("fuzz_worldflux")
INFO = "worldflux_cli-1.2.3.dist-info"
LIB = "worldflux_cli/libworldflux_core.so"
TAG = "manylinux_2_28_x86_64"


def _base_wheel(directory, *, lib=LIB, reverse=False, extra=(), override=None):
    directory.mkdir(exist_ok=True)
    path = directory / "worldflux_cli-1.2.3-py3-none-any.whl"
    data = {
        lib: b"native\0binary",
        "worldflux_cli/__init__.py": b"",
        "worldflux_cli/data,1.txt": "軸".encode(),
        f"{INFO}/WHEEL": (
            b"Wheel-Version: 1.0\r\nGenerator: test\r\nRoot-Is-Purelib: true\r\n"
            b"Tag: py2-none-any\r\ntag: py3-none-any\r\n\r\n"
        ),
        f"{INFO}/METADATA": b"Metadata-Version: 2.4\nName: worldflux-cli\nVersion: 1.2.3\n\n",
        f"{INFO}/RECORD": b"stale,record,123",
    }
    data.update(override or {})
    with zipfile.ZipFile(path, "w") as archive:
        for name in sorted(data, reverse=reverse):
            if data[name] is not None:
                info = zipfile.ZipInfo(name, (2024 if reverse else 2001, 2, 3, 4, 5, 6))
                info.external_attr = (0o100777 if reverse else 0o100600) << 16
                info.create_system = 0 if reverse else 3
                archive.writestr(info, data[name])
        for entry in extra:
            archive.writestr(entry, b"payload")
    return path


@pytest.mark.parametrize(
    ("tag", "lib"),
    [
        (TAG, LIB),
        ("linux_aarch64", LIB),
        ("macosx_11_0_arm64", "worldflux_cli/libworldflux_core.dylib"),
        ("win_amd64", "worldflux_cli/worldflux_core.dll"),
    ],
)
def test_wheel_reproducible_across_zip_order_modes_and_times(tmp_path, monkeypatch, tag, lib):
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "1609459201")
    outputs = []
    for reverse in (False, True):
        source = _base_wheel(tmp_path, lib=lib, reverse=reverse)
        result = wheel._retag_wheel(source, tmp_path / "dist", tag, lib)
        outputs.append(result.read_bytes())
    assert outputs[0] == outputs[1]
    assert result.name == f"worldflux_cli-1.2.3-py3-none-{tag}.whl"
    with zipfile.ZipFile(result) as archive:
        assert archive.testzip() is None
        headers = BytesParser().parsebytes(archive.read(f"{INFO}/WHEEL"))
        assert headers.get_all("Tag") == [f"py3-none-{tag}"]
        assert headers.get_all("Root-Is-Purelib") == ["false"]
        assert headers["Generator"] == "test"
        assert headers["Wheel-Version"] == "1.0"
        rows = list(csv.reader(io.StringIO(archive.read(f"{INFO}/RECORD").decode())))
        assert rows[-1] == [f"{INFO}/RECORD", "", ""]
        assert [r[0] for r in rows] == archive.namelist()
        for name, digest, size in rows[:-1]:
            raw = archive.read(name)
            assert int(size) == len(raw)
            assert digest.startswith("sha256=") and not digest.endswith("=")
            assert base64.urlsafe_b64decode(digest[7:] + "=") == hashlib.sha256(raw).digest()
        for info in archive.infolist():
            assert info.date_time == (2021, 1, 1, 0, 0, 0)
            assert info.create_system == 3
            assert info.external_attr >> 16 == (0o100755 if info.filename == lib else 0o100644)


@pytest.mark.parametrize(
    "name",
    [
        "../escape",
        "/absolute",
        "C:/drive",
        "a/../../b",
        "x//y",
        "x/./y",
        "worldflux_cli/../evil",
        "worldflux_cli/.. /evil",
        "worldflux_cli/__INIT__.py",
        "rogue.dist-info/WHEEL",
        "worldflux_cli/extra.dll",
        f"{INFO}/RECORD.jws",
    ],
)
def test_rejects_ambiguous_or_unsafe_members(tmp_path, name):
    source = _base_wheel(tmp_path, extra=[name])
    with pytest.raises(ValueError):
        wheel._retag_wheel(source, tmp_path / "dist", TAG, LIB)
    assert not (tmp_path / "dist").exists()


def test_rejects_zip_symlinks_and_duplicate_names(tmp_path):
    link = zipfile.ZipInfo("worldflux_cli/link")
    link.external_attr = (stat.S_IFLNK | 0o777) << 16
    source = _base_wheel(tmp_path, extra=[link])
    with pytest.raises(ValueError, match="Unsafe"):
        wheel._retag_wheel(source, tmp_path, TAG, LIB)
    with pytest.warns(UserWarning, match="Duplicate"):
        source = _base_wheel(tmp_path, extra=[LIB])
    with pytest.raises(ValueError, match="Duplicate"):
        wheel._retag_wheel(source, tmp_path, TAG, LIB)


@pytest.mark.parametrize(
    ("tag", "member"),
    [
        ("any", LIB),
        ("../linux", LIB),
        ("win_amd64", LIB),
        ("macosx_11_0_arm64", LIB),
        (TAG, "../libworldflux_core.so"),
        (TAG, "worldflux_cli/another.so"),
    ],
)
def test_invalid_target_fails_before_opening_wheel(tmp_path, tag, member):
    with pytest.raises(ValueError):
        wheel._retag_wheel(tmp_path / "missing.whl", tmp_path, tag, member)


@pytest.mark.parametrize(
    "override",
    [
        {LIB: None},
        {LIB: b""},
        {f"{INFO}/WHEEL": None},
        {f"{INFO}/METADATA": None},
        {f"{INFO}/WHEEL": b"Wheel-Version: 2.0\n"},
        {f"{INFO}/WHEEL": b"Wheel-Version: 1.0\n\nTag: hidden\n"},
        {f"{INFO}/METADATA": b"Metadata-Version: 2.4\nName: other\nVersion: 1.2.3\n"},
        {f"{INFO}/METADATA": b"Metadata-Version: 2.4\nName: worldflux_cli\nVersion: 2\n"},
        {f"{INFO}/METADATA": b"Name: worldflux_cli\nVersion: 1.2.3\n"},
    ],
)
def test_rejects_missing_binary_or_invalid_metadata(tmp_path, override):
    with pytest.raises((ValueError, RuntimeError)):
        wheel._retag_wheel(_base_wheel(tmp_path, override=override), tmp_path, TAG, LIB)


def test_build_subprocess_propagates_error_and_keeps_arguments_separate(tmp_path, monkeypatch):
    stage = tmp_path / "spaces ; and $variables"
    stage.mkdir()
    monkeypatch.setattr(wheel.shutil, "which", lambda _: "/tools/uv")

    def reject(cmd, **kwargs):
        assert cmd == ["/tools/uv", "build", "--wheel", "--out-dir", str(tmp_path), str(stage)]
        assert kwargs["check"] and not kwargs.get("shell")
        raise subprocess.CalledProcessError(17, cmd)

    monkeypatch.setattr(wheel.subprocess, "run", reject)
    with pytest.raises(subprocess.CalledProcessError) as error:
        wheel._build_base_wheel(stage, tmp_path)
    assert error.value.returncode == 17


def test_failed_smoke_preserves_prior_wheel_and_cleans_staging(tmp_path, monkeypatch):
    project = tmp_path / "project"
    package = project / "src/worldflux_cli"
    package.mkdir(parents=True)
    for name in ("pyproject.toml", "README.md", "LICENSE"):
        (project / name).write_text("", encoding="utf-8")
    lib = tmp_path / Path(LIB).name
    lib.write_bytes(b"native\0binary")
    out = tmp_path / "dist"
    out.mkdir()
    existing = out / f"worldflux_cli-1.2.3-py3-none-{TAG}.whl"
    existing.write_bytes(b"old")
    stages = []

    def build(stage, output):
        stages.append(stage)
        assert (stage / "src" / LIB).read_bytes() == lib.read_bytes()
        return _base_wheel(output)

    def fail(path, name):
        assert path.exists() and name == lib.name
        raise RuntimeError("smoke failure")

    monkeypatch.setattr(wheel, "_build_base_wheel", build)
    monkeypatch.setattr(wheel, "_smoke_test_wheel", fail)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_native_wheel.py",
            "--project-dir",
            str(project),
            "--lib-path",
            str(lib),
            "--out-dir",
            str(out),
            "--platform-tag",
            TAG,
            "--smoke-test",
        ],
    )
    with pytest.raises(RuntimeError, match="smoke failure"):
        wheel.main()
    assert len(stages) == 1 and not stages[0].exists()
    assert list(out.iterdir()) == [existing] and existing.read_bytes() == b"old"
    assert not list(package.iterdir()) and (project / "pyproject.toml").read_bytes() == b""


def test_fuzzer_replay_and_corpus_preserve_failure_input(tmp_path, monkeypatch, capsys):
    observed = []

    def crash(raw, native):
        observed.append(raw)
        raise _native.NativeInternalError("injected")

    monkeypatch.setattr(fuzz, "_check_weights", crash)
    full = fuzz.run_fuzz_campaign(seed=17, iters=10, corpus_dir=tmp_path)
    assert full["native_panics"] == 2
    original = observed[-1]
    monkeypatch.delenv("WORLDFLUX_REQUIRE_NATIVE", raising=False)
    monkeypatch.setattr(_native, "_LIB", None)
    replay = fuzz.run_fuzz_campaign(seed=17, start=9, iters=1, corpus_dir=tmp_path)
    assert replay["native_panics"] == 1
    assert observed[-1] == original == (tmp_path / "native_panics_weights_17_9.bin").read_bytes()
    assert len(list(tmp_path.iterdir())) == 2
    assert "--seed 17 --start 9 --iters 1" in capsys.readouterr().err


def test_fuzzer_restores_bridge_even_on_fallback_exception(monkeypatch):
    saved = _native._LIB

    def broken(*args):
        assert _native._LIB is None
        raise RuntimeError("injected")

    monkeypatch.setattr(fuzz.onnx_inspector, "_count_nonfinite_weight_bytes", broken)
    report = fuzz.run_fuzz_campaign(seed=1, start=1, iters=1)
    assert report["crashes"] == 1
    assert _native._LIB is saved


@pytest.mark.parametrize("schema", (*fuzz._SCHEMAS, fuzz._JT))
def test_structured_cdr_and_malformed_nested_fields(schema):
    for step in range(8):
        data, valid = fuzz._cdr_case(random.Random(step), step, schema)
        if step < 2:
            assert fuzz.mcap_parser._decode_ros2_cdr(schema, data, -1) is not None
        if step in (5, 6):
            assert valid is False
        assert fuzz._check_cdr(schema, data, valid, _native.is_native_available()) is None


def test_boundary_varints_include_uint64_overflow_and_truncation():
    cases = [fuzz._varint_case(step) for step in range(32)]
    assert (b"\xff" * 9 + b"\x01", 2**64 - 1) in cases
    assert (b"\x80" * 9 + b"\x02", None) in cases
    assert (b"\x80", None) in cases
    for raw, expected in cases:
        assert fuzz._check_varint(raw, expected) is None


def test_summary_oracle_catches_false_passes_and_different_counts(monkeypatch):
    bad = fuzz._build_mcap_with_stats(1, crc_corrupt=True)
    good = fuzz._build_mcap_with_stats(1)
    monkeypatch.setattr(
        _native, "mcap_summary_json", lambda data: {"engine": "test", "message_count": 7}
    )
    assert fuzz._check_summary(bad, False, True) == "false_passes"
    assert fuzz._check_summary(good, True, True) == "parity_mismatches"


def test_clean_campaign_never_creates_corpus_or_changes_global_rng(tmp_path):
    corpus = tmp_path / "corpus"
    before = random.getstate()
    report = fuzz.run_fuzz_campaign(seed=20270101, iters=320, corpus_dir=corpus)
    assert report == {
        "iters": 320,
        "crashes": 0,
        "native_panics": 0,
        "parity_mismatches": 0,
        "false_passes": 0,
    }
    assert random.getstate() == before
    assert not corpus.exists()


@pytest.mark.parametrize("start,iters", [(0, -1), (-1, 0)])
def test_campaign_rejects_negative_ranges(start, iters):
    with pytest.raises(ValueError, match="non-negative"):
        fuzz.run_fuzz_campaign(seed=0, start=start, iters=iters)


def test_retag_does_not_publish_a_substituted_library(tmp_path):
    source = _base_wheel(tmp_path)
    output = tmp_path / "out"
    with pytest.raises(RuntimeError, match="differs from"):
        wheel._retag_wheel(
            source, output, TAG, LIB, library_digest=hashlib.sha256(b"different").digest()
        )
    assert list(output.iterdir()) == []


def test_build_rejects_linked_source_files(tmp_path):
    source = tmp_path / "src"
    source.mkdir()
    for name in ("pyproject.toml", "README.md", "LICENSE"):
        (tmp_path / name).write_bytes(b"")
    try:
        (source / "data.py").symlink_to(tmp_path / "README.md")
    except OSError:
        pytest.skip("symlink creation unavailable")
    with pytest.raises(ValueError, match="Unsafe build input"):
        wheel._stage_project(tmp_path, tmp_path / "stage")


def test_fuzzer_detects_wrong_walker_fallback_offsets(monkeypatch):
    data = fuzz._build_cdr(random.Random(9), fuzz._IMU, 1)
    monkeypatch.setattr(
        _native,
        "walk_mcap_chunk_ros2_json",
        lambda *args, **kwargs: {
            "records": [{"fb": True, "op": 5, "at": 1, "len": len(data) + 22}]
        },
    )
    assert fuzz._check_cdr(fuzz._IMU, data, True, True) == "parity_mismatches"


def test_corpus_write_error_is_propagated_and_temporaries_are_removed(tmp_path, monkeypatch):
    def fail(*args):
        raise OSError("disk full")

    monkeypatch.setattr(fuzz.os, "replace", fail)
    with pytest.raises(OSError, match="disk full"):
        fuzz._save_case(tmp_path, "case.bin", b"data")
    assert not list(tmp_path.iterdir())
