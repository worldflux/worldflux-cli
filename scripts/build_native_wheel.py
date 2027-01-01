#!/usr/bin/env python3
"""Build a self-contained py3-none-<platform> wheel bundling worldflux_core.

Stages a clean copy of the project in a temporary directory so the working tree
never receives compiled `.so`/`.dylib`/`.dll` artifacts and the pure-Python
`py3-none-any.whl` + sdist stay binary-free (package-data is injected only into
the temporary stage's `pyproject.toml`).
"""

from __future__ import annotations

import argparse
import base64
import csv
from email.parser import Parser
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import venv
import zipfile

VALID_LIB_NAMES = frozenset({"libworldflux_core.so", "libworldflux_core.dylib", "worldflux_core.dll"})
PLATFORM_TAG_RE = re.compile(r"[a-z0-9]+(?:_[a-z0-9]+)*")
# The release wheel contains Python sources and a single small cdylib. Reject
# unexpected expansion before reading compressed members into memory.
MAX_WHEEL_BYTES = 256 * 1024 * 1024
COPY_IGNORE = shutil.ignore_patterns(
    ".git",
    ".venv",
    "__pycache__",
    "*.pyc",
    "*.pyo",
    ".pytest_cache",
    ".ruff_cache",
    "dist",
    "build",
    "*.egg-info",
    "target",
    "*.so",
    "*.dylib",
    "*.dll",
    "*.pyd",
    ".DS_Store",
)


def _sha256_b64(data: bytes) -> str:
    digest = hashlib.sha256(data).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def _inject_native_package_data(pyproject_path: Path, lib_name: str) -> None:
    if lib_name not in VALID_LIB_NAMES:
        raise ValueError(f"Unexpected native library filename {lib_name!r}")
    text = pyproject_path.read_text(encoding="utf-8")
    if "[tool.setuptools.package-data]" in text:
        raise RuntimeError(
            "Repository pyproject.toml must not define [tool.setuptools.package-data]; "
            "native binaries are injected only during temporary staged builds."
        )
    addition = f'\n[tool.setuptools.package-data]\nworldflux_cli = ["{lib_name}"]\n'
    marker = "[tool.ruff]"
    if marker in text:
        text = text.replace(marker, addition + "\n" + marker, 1)
    else:
        text = text.rstrip() + "\n" + addition
    pyproject_path.write_text(text, encoding="utf-8")


def _build_base_wheel(stage_dir: Path, out_dir: Path) -> Path:
    uv_bin = shutil.which("uv")
    if uv_bin:
        cmd = [uv_bin, "build", "--wheel", "--out-dir", str(out_dir), str(stage_dir)]
    elif importlib.util.find_spec("build") is not None:
        cmd = [sys.executable, "-m", "build", "--wheel", "--outdir", str(out_dir), str(stage_dir)]
    else:
        cmd = [
            sys.executable,
            "-m",
            "pip",
            "wheel",
            "--no-deps",
            "-w",
            str(out_dir),
            str(stage_dir),
        ]
    print(f"[build_native_wheel] Running: {' '.join(cmd)}", flush=True)
    env = dict(os.environ, SOURCE_DATE_EPOCH=str(_build_epoch()))
    subprocess.run(cmd, check=True, cwd=stage_dir, env=env)
    wheels = sorted(out_dir.glob("*.whl"))
    if len(wheels) != 1:
        raise RuntimeError(f"Expected exactly 1 wheel in {out_dir}, found: {[w.name for w in wheels]}")
    if wheels[0].is_symlink() or not wheels[0].is_file():
        raise RuntimeError("Build output must be a regular wheel file")
    return wheels[0]


def _check_target(platform_tag: str, member: str) -> None:
    if not PLATFORM_TAG_RE.fullmatch(platform_tag) or platform_tag == "any":
        raise ValueError(f"Invalid platform tag: {platform_tag!r}")
    if platform_tag == "win32" or platform_tag.startswith("win_"):
        lib = "worldflux_core.dll"
    elif platform_tag.startswith("macosx_"):
        lib = "libworldflux_core.dylib"
    elif platform_tag.startswith(("linux_", "manylinux_", "manylinux1_", "manylinux2010_",
                                  "manylinux2014_", "musllinux_", "freebsd_")):
        lib = "libworldflux_core.so"
    else:
        raise ValueError(f"Unsupported platform tag: {platform_tag!r}")
    if member != f"worldflux_cli/{lib}":
        raise ValueError(f"Expected worldflux_cli/{lib} for {platform_tag}, got {member!r}")


def _build_epoch() -> int:
    # DOS timestamps have two-second resolution and a 1980-2107 range.
    epoch = int(os.environ.get("SOURCE_DATE_EPOCH", "315532800"))
    return max(315532800, min(4354819198, epoch)) & ~1


def _wheel_members(archive: zipfile.ZipFile, prefix: str, lib: str) -> list[str]:
    names = []
    seen: set[str] = set()
    total = 0
    for info in archive.infolist():
        name = info.filename
        parts = name.removesuffix("/").split("/")
        if (
            name != info.orig_filename
            or any(ch in '\\:<>"|?*' or ord(ch) < 32 for ch in name)
            or any(not part or part.endswith((" ", ".")) for part in parts)
            or stat.S_IFMT(info.external_attr >> 16) not in (0, stat.S_IFDIR if info.is_dir() else stat.S_IFREG)
        ):
            raise ValueError(f"Unsafe wheel member: {name!r}")
        key = name.rstrip("/").casefold()
        if key in seen:
            raise ValueError(f"Duplicate wheel member: {name!r}")
        seen.add(key)
        if parts[0].endswith(".dist-info") and parts[0] != prefix:
            raise ValueError(f"Unexpected dist-info directory: {name!r}")
        if info.is_dir():
            continue
        if name != lib and name.lower().endswith((".so", ".dll", ".dylib", ".pyd")):
            raise ValueError(f"Unexpected native binary: {name!r}")
        if name in (f"{prefix}/RECORD.jws", f"{prefix}/RECORD.p7s"):
            raise ValueError("Cannot retag a signed wheel")
        total += info.file_size
        if total > MAX_WHEEL_BYTES:
            raise ValueError("Uncompressed wheel exceeds size limit")
        names.append(name)
    for required in (lib, f"{prefix}/WHEEL", f"{prefix}/METADATA", f"{prefix}/RECORD"):
        if required not in names:
            raise RuntimeError(f"Missing wheel member: {required}")
    if not archive.getinfo(lib).file_size:
        raise ValueError("Empty native library")
    # Place .dist-info last, with RECORD following all hashed files.
    names.remove(f"{prefix}/RECORD")
    return sorted(names, key=lambda name: (name.startswith(prefix + "/"), name))


def _metadata(archive: zipfile.ZipFile, prefix: str, dist: str, version: str, tag: str) -> bytes:
    metadata = Parser().parsestr(archive.read(f"{prefix}/METADATA").decode("utf-8"), headersonly=True)
    if (
        metadata.defects
        or len(metadata.get_all("Metadata-Version", [])) != 1
        or not re.fullmatch(r"1\.[12]|2\.[1-9][0-9]*", metadata["Metadata-Version"])
        or len(metadata.get_all("Name", [])) != 1
        or re.sub(r"[-_.]+", "_", metadata["Name"]).lower() != dist
        or metadata.get_all("Version") != [version]
    ):
        raise ValueError("Invalid METADATA or project name/version mismatch")

    wheel = Parser().parsestr(archive.read(f"{prefix}/WHEEL").decode("utf-8"))
    if (
        wheel.defects
        or wheel.is_multipart()
        or wheel.get_payload().strip()
        or wheel.get_all("Wheel-Version") != ["1.0"]
    ):
        raise ValueError("Malformed or unsupported WHEEL metadata")
    # Delete all occurrences (including folded and case-insensitive headers).
    del wheel["Root-Is-Purelib"]
    del wheel["Tag"]
    wheel["Root-Is-Purelib"] = "false"
    wheel["Tag"] = tag
    return wheel.as_string(maxheaderlen=0).encode("utf-8")


def _retag_wheel(
    src_wheel: Path,
    dest_dir: Path,
    platform_tag: str,
    expected_lib_member: str,
    *,
    library_digest: bytes | None = None,
) -> Path:
    _check_target(platform_tag, expected_lib_member)
    match = re.fullmatch(
        r"([a-z0-9]+(?:_[a-z0-9]+)*)-([0-9][a-zA-Z0-9.!+_]*)-py3-none-any\.whl", src_wheel.name
    )
    if not match:
        raise ValueError(f"Unexpected wheel filename format: {src_wheel.name}")
    dist, version = match.groups()
    tag = f"py3-none-{platform_tag}"
    dest_wheel = dest_dir / f"{dist}-{version}-{tag}.whl"
    prefix = f"{dist}-{version}.dist-info"
    record = f"{prefix}/RECORD"
    timestamp = time.gmtime(_build_epoch())[:6]

    def member_info(name: str) -> zipfile.ZipInfo:
        info = zipfile.ZipInfo(name, timestamp)
        info.create_system = 3
        info.compress_type = zipfile.ZIP_DEFLATED
        info.external_attr = (0o100755 if name == expected_lib_member else 0o100644) << 16
        return info

    with zipfile.ZipFile(src_wheel) as src:
        names = _wheel_members(src, prefix, expected_lib_member)
        wheel = _metadata(src, prefix, dist, version, tag)
        src.read(record)  # CRC check the replaced RECORD as well.
        dest_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest_dir, prefix=".wf_retag_") as td:
            staged = Path(td) / dest_wheel.name
            with zipfile.ZipFile(staged, "w") as dest, io.StringIO(newline="") as rows:
                writer = csv.writer(rows, lineterminator="\n")
                for name in names:
                    data = wheel if name == f"{prefix}/WHEEL" else src.read(name)
                    if name == expected_lib_member and library_digest is not None:
                        if hashlib.sha256(data).digest() != library_digest:
                            raise RuntimeError("Bundled native library differs from the staged input")
                    dest.writestr(member_info(name), data)
                    writer.writerow((name, "sha256=" + _sha256_b64(data), len(data)))
                writer.writerow((record, "", ""))
                dest.writestr(member_info(record), rows.getvalue().encode("utf-8"))
            with zipfile.ZipFile(staged) as check:
                bad = check.testzip()
                if bad is not None:
                    raise RuntimeError(f"Retagged wheel CRC check failed on member: {bad}")
            os.replace(staged, dest_wheel)
    return dest_wheel


def _smoke_test_wheel(wheel_path: Path, lib_name: str) -> None:
    print(f"[build_native_wheel] Smoke-testing {wheel_path.name} in isolated venv...", flush=True)
    with tempfile.TemporaryDirectory(prefix="wf_wheel_smoke_") as td:
        venv_dir = Path(td) / "venv"
        venv.create(venv_dir, with_pip=True, clear=True)
        if os.name == "nt":
            vpy = venv_dir / "Scripts" / "python.exe"
            wflux_bin = venv_dir / "Scripts" / "wflux.exe"
        else:
            vpy = venv_dir / "bin" / "python"
            wflux_bin = venv_dir / "bin" / "wflux"

        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONOPTIMIZE", None)
        env.pop("WORLDFLUX_NATIVE_LIB", None)
        env.pop("WORLDFLUX_DISABLE_NATIVE", None)
        env["WORLDFLUX_REQUIRE_NATIVE"] = "1"
        env.pop("PYTHONHOME", None)
        cwd = td

        subprocess.run(
            [str(vpy), "-I", "-m", "pip", "--isolated", "install", "--no-deps", "--no-index", "--quiet", str(wheel_path.resolve())],
            check=True,
            cwd=cwd,
            env=env,
        )
        check_code = f"""
import json, struct, zlib
from pathlib import Path
import worldflux_cli
from worldflux_cli import _native
from worldflux_cli.evaluator import audit_bytes

def _fail(msg):
    raise SystemExit(f"SMOKE_FAIL: {{msg}}")

st = _native.native_status()
print("STATUS:", json.dumps(st))
if st.get("available") is not True:
    _fail(f"native unavailable: {{st}}")
if not _native.has_cdr_nf_flags():
    _fail(f"missing cdr_nf_flags feature: {{st}}")
venv_root = Path({str(venv_dir.resolve())!r}).resolve()
lib_p = Path(st["path"]).resolve()
if not lib_p.is_relative_to(venv_root):
    _fail(f"{{lib_p}} not inside {{venv_root}}")
if lib_p.name != {lib_name!r}:
    _fail(f"unexpected lib name {{lib_p.name!r}}")
if _native.sha256_bytes(b"abc").hex() != "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad":
    _fail("sha256 NIST vector mismatch")

# JSONL smoke test
raw = (
    json.dumps({{"timestamp": 0.0, "ego_speed_mps": 0.5, "min_clearance_m": 2.0}}) + "\\n"
    + json.dumps({{"timestamp": 0.1, "ego_speed_mps": 0.6, "min_clearance_m": 1.9}}) + "\\n"
).encode("utf-8")
rep = audit_bytes("smoke.jsonl", raw)
if rep.passed is not True or rep.frame_count != 2:
    _fail(f"JSONL smoke failed: passed={{rep.passed}} frames={{rep.frame_count}}")

# Chunked MCAP with non-finite JointState effort through native Rust chunk walker (fail-closed)
def _rec(op, pl): return bytes([op]) + struct.pack("<Q", len(pl)) + pl
def _pstr(s):
    b = s.encode("utf-8")
    return struct.pack("<I", len(b)) + b
def _cstr(buf, s):
    while len(buf) % 4: buf.append(0)
    b = s.encode("utf-8") + b"\\x00"
    buf.extend(struct.pack("<I", len(b)) + b)
def _js(val):
    b = bytearray(struct.pack("<iI", 1, 0))
    _cstr(b, "base")
    while len(b) % 4: b.append(0)
    b.extend(struct.pack("<I", 1)); _cstr(b, "j0")
    for arr in ([0.1], [], [val]):
        while len(b) % 4: b.append(0)
        b.extend(struct.pack("<I", len(arr)))
        if arr:
            while len(b) % 8: b.append(0)
            b.extend(struct.pack(f"<{{len(arr)}}d", *arr))
    return b"\\x00\\x01\\x00\\x00" + bytes(b)

ok_cdr = _js(0.2)
nf_cdr = _js(float("inf"))
chunk = bytearray()
for i in range(60):
    pl = struct.pack("<HIQQ", 1, i, (i + 1) * 10_000_000, (i + 1) * 10_000_000) + (nf_cdr if i == 3 else ok_cdr)
    chunk.extend(_rec(0x05, pl))
cb = bytes(chunk)
if len(cb) < 4096:
    _fail(f"smoke chunk unexpectedly small: {{len(cb)}}")
ch = struct.pack("<QQQI", 0, 0, len(cb), zlib.crc32(cb) & 0xFFFFFFFF) + _pstr("none") + struct.pack("<Q", len(cb))
mcap = (
    b"\\x89MCAP0\\r\\n"
    + _rec(0x01, _pstr("ros2") + _pstr("wf"))
    + _rec(0x03, struct.pack("<H", 1) + _pstr("sensor_msgs/msg/JointState") + _pstr("ros2msg") + struct.pack("<I", 0))
    + _rec(0x04, struct.pack("<HH", 1, 1) + _pstr("/joint_states") + _pstr("cdr") + struct.pack("<I", 0))
    + _rec(0x06, ch + cb)
    + _rec(0x0F, struct.pack("<I", 0))
    + _rec(0x02, struct.pack("<QQI", 0, 0, 0))
    + b"\\x89MCAP0\\r\\n"
)
nf_calls = []
_orig_walk = _native.walk_mcap_chunk_ros2_json
def _spy_walk(*args, **kwargs):
    res = _orig_walk(*args, **kwargs)
    nf_calls.append(res)
    return res
_native.walk_mcap_chunk_ros2_json = _spy_walk
try:
    nf_rep = audit_bytes("smoke_nf.mcap", mcap)
finally:
    _native.walk_mcap_chunk_ros2_json = _orig_walk
if not nf_calls or nf_calls[0] is None:
    _fail("Native chunk walker was not invoked during MCAP smoke test")
saw_dnf = any(
    isinstance(rec, dict) and isinstance(rec.get("d"), dict) and rec["d"].get("k") == "js" and rec["d"].get("dnf") == 1
    for res in nf_calls if isinstance(res, dict)
    for rec in res.get("records", [])
)
if not saw_dnf:
    _fail("Native chunk walker did not decode a JointState record with dnf=1")
if nf_rep.passed is not False or nf_rep.non_finite_value_count < 1:
    _fail(f"MCAP non-finite fail-closed failed: passed={{nf_rep.passed}} nf={{nf_rep.non_finite_value_count}}")

print("SMOKE_OK:", worldflux_cli.__version__, rep.report_sha256[:16], "mcap_nf=", nf_rep.non_finite_value_count)
"""
        subprocess.run([str(vpy), "-I", "-c", check_code], check=True, cwd=cwd, env=env)
        subprocess.run([str(wflux_bin), "--version"], check=True, cwd=cwd, env=env)
        # Exercise the installed artifact, not the source checkout or an existing CLI.
        examples = Path(__file__).resolve().parents[1] / "examples"
        recordings = Path(td) / "recordings"
        subprocess.run(
            [str(vpy), str(examples / "input_contract_cases.py"), str(recordings)],
            check=True, cwd=td, env=env,
        )
        for name, expected, verdict in (
            ("base", 0, "CLEAN"), ("regression", 2, "REGRESSION_DETECTED"), ("both", 3, "INCOMPARABLE"),
        ):
            result = subprocess.run(
                [str(wflux_bin), "diff", str(recordings / "base.mcap"),
                 str(recordings / f"{name}.mcap"), "--input-contract",
                 str(examples / "paired-input-contract.json"), "--format", "json"],
                cwd=td, env=env, capture_output=True, text=True, encoding="utf-8",
            )
            if result.returncode != expected or json.loads(result.stdout)["verdict"] != verdict:
                raise RuntimeError(f"MCAP contract smoke failure for {name}: {result.stderr}")
        lot = Path(td) / "delivery"
        lot.mkdir()
        manifest = Path(td) / "inventory.json"
        for case, expected, verdict in (("base", 0, "ACCEPT"), ("blackout", 1, "REJECT")):
            shutil.copyfile(recordings / f"{case}.mcap", lot / "run.mcap")
            subprocess.run(
                [str(wflux_bin), "delivery-manifest", str(lot), "--out", str(manifest),
                 "--delivery-id", "arm-017"], cwd=td, env=env, check=True,
            )
            check = subprocess.run(
                [str(wflux_bin), "accept", str(lot), "--manifest", str(manifest),
                 "--requirements", str(examples / "delivery-mcap.json"), "--format", "json"],
                cwd=td, env=env, capture_output=True, text=True, encoding="utf-8",
            )
            if check.returncode != expected or json.loads(check.stdout)["verdict"] != verdict:
                raise RuntimeError(f"Delivery smoke failure for {case}: {check.stderr}")
        controls = Path(td).resolve() / "conversion"
        subprocess.run(
            [str(vpy), str(examples / "conversion_cases.py"), str(controls)], check=True, cwd=td, env=env,
        )
        for src, dst, contract, rc, verdict in (
            ("robot.mcap", "robot.jsonl", "ros.json", 0, "MATCH"),
            ("source", "shifted.jsonl", "rules.json", 1, "MISMATCH"),
        ):
            result = subprocess.run(
                [str(wflux_bin), "verify-conversion", str(controls / src), str(controls / dst),
                 "--contract", str(controls / contract), "--format", "json"],
                cwd=td, env=env, capture_output=True, text=True, encoding="utf-8",
            )
            if result.returncode != rc or json.loads(result.stdout)["verdict"] != verdict:
                raise RuntimeError(f"Conversion smoke failure for {src}: {result.stderr}")
        chain = Path(td).resolve() / "lineage"
        subprocess.run([str(vpy), str(examples / "lineage_cases.py"), str(chain)],
                       check=True, cwd=td, env=env)
        lineage = [str(wflux_bin), "lineage", str(chain / "final"), "--evidence", str(chain / "evidence"),
                   "--source", str(chain / "original"), "--format", "json"]
        def read_chain(*flags: str, expected: int = 0):
            check = subprocess.run([*lineage, *flags], cwd=td, env=env, capture_output=True, text=True)
            if check.returncode != expected:
                raise RuntimeError(f"Lineage smoke failed: {check.stderr}")
            return json.loads(check.stdout)

        pin = read_chain("--record")["lineage_sha256"]
        if read_chain("--expect", pin)["verdict"] != "VERIFIED":
            raise RuntimeError("Installed wheel did not verify the lineage pin")
        (chain / "final" / "added").write_bytes(b"x")
        if read_chain("--expect", pin, expected=1)["verdict"] != "BROKEN":
            raise RuntimeError("Installed wheel ignored a changed delivery")


def _stage_project(project: Path, stage: Path) -> None:
    # Only stage build inputs. In particular, never follow links into local
    # recordings, other checkouts or an output directory inside the project.
    def ignore(directory: str, names: list[str]) -> set[str]:
        ignored = COPY_IGNORE(directory, names)
        for name in names:
            path = Path(directory) / name
            if name not in ignored and (path.is_symlink() or not (path.is_file() or path.is_dir())):
                raise ValueError(f"Unsafe build input: {path}")
        return ignored

    stage.mkdir()
    for filename in ("pyproject.toml", "README.md", "LICENSE"):
        source = project / filename
        if source.is_symlink() or not source.is_file():
            raise ValueError(f"Missing or unsafe build input: {source}")
        shutil.copyfile(source, stage / filename)
    src = project / "src"
    if src.is_symlink() or stage.resolve().is_relative_to(src.resolve()):
        raise ValueError(f"Unsafe source directory: {src}")
    shutil.copytree(src, stage / "src", ignore=ignore)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a py3-none-<platform> wheel bundling worldflux_core.")
    parser.add_argument("--project-dir", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--lib-path", type=Path, required=True)
    parser.add_argument("--platform-tag", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    project_dir = args.project_dir.resolve()
    member = f"worldflux_cli/{args.lib_path.name}"
    _check_target(args.platform_tag, member)
    lib_path = args.lib_path.resolve()
    if not lib_path.is_file():
        raise FileNotFoundError(f"Native library not found: {lib_path}")
    if lib_path.name != args.lib_path.name:
        raise ValueError(f"Unexpected resolved native library filename {lib_path.name!r}")
    if not 0 < lib_path.stat().st_size <= MAX_WHEEL_BYTES:
        raise ValueError(f"Empty or oversized native library: {lib_path}")
    if not (project_dir / "pyproject.toml").is_file():
        raise FileNotFoundError(f"pyproject.toml not found in {project_dir}")

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="wf_native_wheel_") as td:
        stage_dir = Path(td) / "pkg"
        tmp_build_out = Path(td) / "build_out"
        tmp_build_out.mkdir()
        _stage_project(project_dir, stage_dir)
        _inject_native_package_data(stage_dir / "pyproject.toml", lib_path.name)
        staged_lib = stage_dir / "src" / member
        shutil.copyfile(lib_path, staged_lib)
        library_digest = hashlib.sha256(staged_lib.read_bytes()).digest()
        base_whl = _build_base_wheel(stage_dir, tmp_build_out)
        # Publish only a verified wheel. Keep the final rename on the same filesystem.
        with tempfile.TemporaryDirectory(dir=out_dir, prefix=".wf_publish_") as publish:
            staged_whl = _retag_wheel(
                base_whl, Path(publish), args.platform_tag, member, library_digest=library_digest,
            )
            if args.smoke_test:
                _smoke_test_wheel(staged_whl, lib_path.name)
            final_whl = out_dir / staged_whl.name
            os.replace(staged_whl, final_whl)

    print(f"[build_native_wheel] Built {final_whl} ({final_whl.stat().st_size:,} bytes)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
