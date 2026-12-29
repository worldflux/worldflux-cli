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
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import venv
import zipfile

VALID_LIB_NAMES = frozenset({"libworldflux_core.so", "libworldflux_core.dylib", "worldflux_core.dll"})
PLATFORM_TAG_RE = re.compile(r"^[a-z0-9_]+$")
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
    subprocess.run(cmd, check=True)
    wheels = sorted(out_dir.glob("*.whl"))
    if len(wheels) != 1:
        raise RuntimeError(f"Expected exactly 1 wheel in {out_dir}, found: {[w.name for w in wheels]}")
    return wheels[0]


def _retag_wheel(
    src_wheel: Path,
    dest_dir: Path,
    platform_tag: str,
    expected_lib_member: str,
) -> Path:
    if not PLATFORM_TAG_RE.fullmatch(platform_tag):
        raise ValueError(f"Invalid platform tag: {platform_tag!r}")
    parts = src_wheel.stem.split("-")
    if len(parts) != 5:
        raise ValueError(f"Unexpected wheel filename format: {src_wheel.name}")
    dist, ver, _py, _abi, _plat = parts
    dest_wheel = dest_dir / f"{dist}-{ver}-py3-none-{platform_tag}.whl"
    new_tag = f"py3-none-{platform_tag}"

    entries: list[tuple[zipfile.ZipInfo, bytes]] = []
    dist_info_prefix: str | None = None
    found_lib = False
    with zipfile.ZipFile(src_wheel, "r") as zf_in:
        bad = zf_in.testzip()
        if bad is not None:
            raise RuntimeError(f"Source wheel CRC check failed on member: {bad}")
        for info in zf_in.infolist():
            name = info.filename
            if name == expected_lib_member:
                found_lib = True
            if name.endswith(".dist-info/WHEEL"):
                dist_info_prefix = name.rsplit("/", 1)[0]
                text = zf_in.read(name).decode("utf-8")
                out_lines: list[str] = []
                saw_purelib = False
                saw_tag = False
                for line in text.splitlines():
                    if line.startswith("Root-Is-Purelib:"):
                        out_lines.append("Root-Is-Purelib: false")
                        saw_purelib = True
                    elif line.startswith("Tag:"):
                        if not saw_tag:
                            out_lines.append(f"Tag: {new_tag}")
                            saw_tag = True
                    else:
                        out_lines.append(line)
                if not saw_purelib:
                    out_lines.append("Root-Is-Purelib: false")
                if not saw_tag:
                    out_lines.append(f"Tag: {new_tag}")
                data = ("\n".join(out_lines) + "\n").encode("utf-8")
                entries.append((info, data))
            elif name.endswith(".dist-info/RECORD"):
                continue
            else:
                entries.append((info, zf_in.read(name)))

    if not found_lib:
        raise RuntimeError(f"Expected native library member {expected_lib_member!r} missing from {src_wheel.name}")
    if dist_info_prefix is None:
        raise RuntimeError(f"Missing .dist-info/WHEEL in {src_wheel.name}")

    record_name = f"{dist_info_prefix}/RECORD"
    record_buf = io.StringIO()
    writer = csv.writer(record_buf, lineterminator="\n")
    for info, data in entries:
        writer.writerow([info.filename, f"sha256={_sha256_b64(data)}", str(len(data))])
    writer.writerow([record_name, "", ""])
    record_bytes = record_buf.getvalue().encode("utf-8")

    dest_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dest_wheel, "w", compression=zipfile.ZIP_DEFLATED) as zf_out:
        for info, data in entries:
            zi = zipfile.ZipInfo(filename=info.filename, date_time=info.date_time)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = info.external_attr
            zi.create_system = info.create_system
            if info.filename == expected_lib_member and os.name != "nt":
                zi.external_attr = 0o100755 << 16
            zf_out.writestr(zi, data)
        rec_zi = zipfile.ZipInfo(filename=record_name, date_time=(2026, 1, 1, 0, 0, 0))
        rec_zi.compress_type = zipfile.ZIP_DEFLATED
        rec_zi.external_attr = 0o100644 << 16
        zf_out.writestr(rec_zi, record_bytes)

    with zipfile.ZipFile(dest_wheel, "r") as zf_chk:
        bad = zf_chk.testzip()
        if bad is not None:
            raise RuntimeError(f"Retagged wheel CRC check failed on member: {bad}")
        if expected_lib_member not in zf_chk.namelist():
            raise RuntimeError(f"Retagged wheel missing {expected_lib_member!r}")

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
        cwd = tempfile.gettempdir()

        subprocess.run(
            [str(vpy), "-m", "pip", "install", "--no-deps", "--no-index", "--quiet", str(wheel_path.resolve())],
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
        subprocess.run([str(vpy), "-c", check_code], check=True, cwd=cwd, env=env)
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





def main() -> int:
    parser = argparse.ArgumentParser(description="Build a py3-none-<platform> wheel bundling worldflux_core.")
    parser.add_argument("--project-dir", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--lib-path", type=Path, required=True)
    parser.add_argument("--platform-tag", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    project_dir = args.project_dir.resolve()
    lib_path = args.lib_path.resolve()
    if not lib_path.is_file():
        raise FileNotFoundError(f"Native library not found: {lib_path}")
    if lib_path.name not in VALID_LIB_NAMES:
        raise ValueError(f"Unexpected native library filename {lib_path.name!r}; expected one of {sorted(VALID_LIB_NAMES)}")
    if not (project_dir / "pyproject.toml").is_file():
        raise FileNotFoundError(f"pyproject.toml not found in {project_dir}")

    with tempfile.TemporaryDirectory(prefix="wf_native_wheel_") as td:
        stage_dir = Path(td) / "pkg"
        tmp_build_out = Path(td) / "build_out"
        tmp_retag_out = Path(td) / "retag_out"
        tmp_build_out.mkdir(parents=True, exist_ok=True)
        tmp_retag_out.mkdir(parents=True, exist_ok=True)
        shutil.copytree(project_dir, stage_dir, ignore=COPY_IGNORE)
        _inject_native_package_data(stage_dir / "pyproject.toml", lib_path.name)
        shutil.copy2(lib_path, stage_dir / "src" / "worldflux_cli" / lib_path.name)
        base_whl = _build_base_wheel(stage_dir, tmp_build_out)
        staged_whl = _retag_wheel(
            base_whl,
            tmp_retag_out,
            args.platform_tag,
            f"worldflux_cli/{lib_path.name}",
        )
        if args.smoke_test:
            _smoke_test_wheel(staged_whl, lib_path.name)

        out_dir = args.out_dir.resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        final_whl = out_dir / staged_whl.name
        tmp_dest = out_dir / f".{staged_whl.name}.{os.getpid()}.tmp"
        try:
            shutil.copy2(staged_whl, tmp_dest)
            os.replace(tmp_dest, final_whl)
        finally:
            if tmp_dest.exists():
                tmp_dest.unlink(missing_ok=True)

    print(f"[build_native_wheel] Built {final_whl} ({final_whl.stat().st_size:,} bytes)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
