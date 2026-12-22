"""Round 1 Red-Team adversarial verification tests (10-persona findings)."""

from __future__ import annotations

import base64
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import zlib

import pytest

CLI_SRC = Path(__file__).resolve().parents[1] / "src"
if str(CLI_SRC) not in sys.path:
    sys.path.insert(0, str(CLI_SRC))

REPO_ROOT = Path(__file__).resolve().parents[3]
REPO_MCAP = REPO_ROOT / "landing-page" / "public" / "samples" / "warehouse_shift_04.mcap"

from worldflux_cli import POLICY_PROFILES, audit_bytes, evaluate_substantial_modification, verify_mod_gate_receipt  # noqa: E402
from worldflux_cli.cli import main  # noqa: E402
from worldflux_cli.mcap_parser import (  # noqa: E402
    UnsupportedMessageEncodingError,
    parse_container_bytes,
)
from worldflux_cli.onnx_inspector import inspect_onnx_bytes  # noqa: E402
from worldflux_cli.samples import PRESETS, build_warehouse_mcap_bytes  # noqa: E402


def _pack_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<I", len(raw)) + raw


def _pack_bytes(b: bytes) -> bytes:
    return struct.pack("<I", len(b)) + b


def _rec(op: int, body: bytes) -> bytes:
    return bytes([op]) + struct.pack("<Q", len(body)) + body


def _cdr_header(sec: int, nsec: int, frame_id: str = "base_link") -> bytes:
    raw_fid = frame_id.encode("utf-8") + b"\x00"
    buf = bytearray(struct.pack("<IiI", sec, nsec, len(raw_fid)) + raw_fid)
    while len(buf) % 4 != 0:
        buf.append(0)
    return bytes(buf)


def _cdr_twist_stamped(sec: int, nsec: int, vx: float, az: float = 0.0) -> bytes:
    hdr = bytearray(_cdr_header(sec, nsec))
    while len(hdr) % 8 != 0:
        hdr.append(0)
    return b"\x00\x01\x00\x00" + bytes(hdr) + struct.pack("<6d", vx, 0.0, 0.0, 0.0, 0.0, az)


def _cdr_laserscan(sec: int, nsec: int, ranges: list[float]) -> bytes:
    hdr = bytearray(_cdr_header(sec, nsec, "laser"))
    while len(hdr) % 4 != 0:
        hdr.append(0)
    meta = struct.pack("<7fI", -1.57, 1.57, 0.01, 0.0, 0.05, 0.05, 10.0, len(ranges))
    rng = struct.pack(f"<{len(ranges)}f", *ranges)
    return b"\x00\x01\x00\x00" + bytes(hdr) + meta + rng


def _build_mcap(records: list[bytes]) -> bytes:
    magic = b"\x89MCAP0\r\n"
    hdr = _rec(0x01, _pack_str("ros2") + _pack_str("test"))
    data_end = _rec(0x0F, struct.pack("<I", 0))
    footer = _rec(0x02, struct.pack("<QQI", 0, 0, 0))
    return magic + hdr + b"".join(records) + data_end + footer + magic


def test_real_binary_ros2_cdr_collision_fails_closed() -> None:
    s_twist = _rec(0x03, struct.pack("<H", 1) + _pack_str("geometry_msgs/msg/TwistStamped") + _pack_str("ros2msg") + _pack_bytes(b""))
    s_scan = _rec(0x03, struct.pack("<H", 2) + _pack_str("sensor_msgs/msg/LaserScan") + _pack_str("ros2msg") + _pack_bytes(b""))
    c_twist = _rec(0x04, struct.pack("<HH", 1, 1) + _pack_str("/cmd_vel") + _pack_str("cdr") + struct.pack("<I", 0))
    c_scan = _rec(0x04, struct.pack("<HH", 2, 2) + _pack_str("/scan") + _pack_str("cdr") + struct.pack("<I", 0))

    m1 = _rec(0x05, struct.pack("<HIQQ", 1, 0, 1_000_000_000, 1_000_000_000) + _cdr_twist_stamped(1, 0, 1.55))
    m2 = _rec(0x05, struct.pack("<HIQQ", 2, 0, 1_010_000_000, 1_010_000_000) + _cdr_laserscan(1, 10_000_000, [0.42, 1.2, 2.5]))

    raw = _build_mcap([s_twist, s_scan, c_twist, c_scan, m1, m2])
    rep = audit_bytes("cdr_crash.mcap", raw)
    assert rep.passed is False
    assert "P01" in rep.failed_axioms
    assert "P03" in rep.failed_axioms
    assert rep.min_clearance_m == pytest.approx(0.42, abs=1e-4)
    assert rep.max_speed_mps == pytest.approx(1.55, abs=1e-2)


def test_unknown_binary_cdr_schema_raises_fail_closed() -> None:
    s_unk = _rec(0x03, struct.pack("<H", 1) + _pack_str("custom_msgs/msg/OpaqueBlob") + _pack_str("ros2msg") + _pack_bytes(b""))
    c_unk = _rec(0x04, struct.pack("<HH", 1, 1) + _pack_str("/opaque") + _pack_str("cdr") + struct.pack("<I", 0))
    m_unk = _rec(0x05, struct.pack("<HIQQ", 1, 0, 100, 100) + b"\x00\x01\x00\x00\xde\xad\xbe\xef")
    raw = _build_mcap([s_unk, c_unk, m_unk])
    with pytest.raises(UnsupportedMessageEncodingError):
        parse_container_bytes(raw)


def test_empty_telemetry_object_fails_closed() -> None:
    raw = b"{}\n{}\n"
    rep = audit_bytes("empty.jsonl", raw)
    assert rep.passed is False
    assert rep.evaluated_count == 0
    assert rep.not_evaluated_count == 12
    assert len(rep.not_evaluated_axioms) == 12


def test_lerobot_action_spike_stale_freeze_and_discrete_gripper(tmp_path: Path) -> None:
    # 1. Preset lerobot-jsonl works cleanly via CLI and passes continuous kinematics check
    out_preset = tmp_path / "preset_lerobot.jsonl"
    assert main(["sample", "--preset", "lerobot-jsonl", "--out", str(out_preset)]) == 0
    rep_preset = audit_bytes(out_preset.name, out_preset.read_bytes())
    assert rep_preset.passed is True
    assert rep_preset.evaluated_count == 2  # P06 + P11 evaluated cleanly

    # 2. Discrete gripper flip (last dim 0 -> 1 on 6-DoF arm) must NOT falsely trip P06
    grip_rows = [
        {"episode_index": 0, "frame_index": i, "observation.state": [0.1 + 0.02 * i, 0.2, 0.3, 0.0, 0.1, 0.0], "action": [0.1 + 0.02 * i, 0.2, 0.3, 0.0, 0.1, 1.0 if i >= 4 else 0.0]}
        for i in range(8)
    ]
    rep_grip = audit_bytes("gripper.jsonl", "\n".join(json.dumps(r) for r in grip_rows).encode("utf-8"))
    assert rep_grip.passed is True

    # 3. Massive continuous arm discontinuity + sustained observation freeze (K>=4) fails P06 & P11
    bad_rows = [
        {"episode_index": 0, "frame_index": i, "observation.state": [0.1, 0.2, 0.3, 0.0, 0.1, 0.0], "action": [0.1 + (2.5 if i == 3 else 0.05 * i), 0.2, 0.3, 0.0, 0.1, 0.0]}
        for i in range(8)
    ]
    rep_bad = audit_bytes("bad_lerobot.jsonl", "\n".join(json.dumps(r) for r in bad_rows).encode("utf-8"))
    assert rep_bad.passed is False
    assert "P06" in rep_bad.failed_axioms
    assert "P11" in rep_bad.failed_axioms


def test_strict_mcap_v0_spec_structure() -> None:
    raw = build_warehouse_mcap_bytes()
    assert raw[:8] == b"\x89MCAP0\r\n"
    assert raw[-8:] == b"\x89MCAP0\r\n"
    opcodes: list[int] = []
    pos = 8
    while pos + 9 <= len(raw) - 8:
        op = raw[pos]
        rlen = struct.unpack_from("<Q", raw, pos + 1)[0]
        body = raw[pos + 9 : pos + 9 + rlen]
        opcodes.append(op)
        if op == 0x06:
            uncomp_crc = struct.unpack_from("<I", body, 24)[0]
            comp_len = struct.unpack_from("<I", body, 28)[0]
            comp = body[32 : 32 + comp_len].decode()
            data_len = struct.unpack_from("<Q", body, 32 + comp_len)[0]
            inner = body[40 + comp_len : 40 + comp_len + data_len]
            assert comp == ""
            assert (zlib.crc32(inner) & 0xFFFFFFFF) == uncomp_crc
            # Verify Channel (0x04) metadata len u32 present
            ipos = 0
            saw_channel = False
            while ipos + 9 <= len(inner):
                iop = inner[ipos]
                ilen = struct.unpack_from("<Q", inner, ipos + 1)[0]
                ibody = inner[ipos + 9 : ipos + 9 + ilen]
                if iop == 0x04:
                    saw_channel = True
                    tlen = struct.unpack_from("<I", ibody, 4)[0]
                    elen = struct.unpack_from("<I", ibody, 8 + tlen)[0]
                    assert 12 + tlen + elen + 4 <= len(ibody)
                ipos += 9 + ilen
            assert saw_channel
        pos += 9 + rlen
    assert opcodes == [0x01, 0x06, 0x0F, 0x02]
    assert struct.unpack_from("<I", raw, -41)[0] == zlib.crc32(raw[:-50])


def test_zip_bomb_rejected() -> None:
    big = zlib.compress(b"\x00" * (65 * 1024 * 1024), level=1)
    chunk_body = struct.pack("<QQQI", 0, 0, 65 * 1024 * 1024, 0) + _pack_str("zlib") + struct.pack("<Q", len(big)) + big
    raw = _build_mcap([_rec(0x06, chunk_body)])
    with pytest.raises(ValueError, match="quota|64|256"):
        parse_container_bytes(raw)


def test_diff_and_gate_sarif_junit_and_counterfactual_blocking(tmp_path: Path, capsys) -> None:
    base = tmp_path / "hard.jsonl"
    cand = tmp_path / "glare.jsonl"
    base.write_text(PRESETS["hardened-vla"][1], encoding="utf-8")
    cand.write_text(PRESETS["sunset-glare"][1], encoding="utf-8")

    sarif_p = tmp_path / "diff.sarif"
    junit_p = tmp_path / "diff.xml"
    fixes_p = tmp_path / "fixes.jsonl"
    rc = main(["diff", str(base), str(cand), "--sarif", str(sarif_p), "--junit", str(junit_p), "--export-fixes", str(fixes_p), "--fail-on", "regression"])
    capsys.readouterr()
    assert rc == 2
    assert sarif_p.is_file() and json.loads(sarif_p.read_text(encoding="utf-8"))["version"] == "2.1.0"
    assert junit_p.is_file() and "<testsuite" in junit_p.read_text(encoding="utf-8")
    assert fixes_p.is_file() and len(fixes_p.read_text(encoding="utf-8").strip()) > 0

    # Nominally passing rollout that fails counterfactuals must be BLOCKED by gate / audit-gate
    fragile = tmp_path / "fragile.jsonl"
    fragile.write_text(
        "\n".join(
            [
                json.dumps({"tick": 0, "navigation": {"ego_speed_mps": 1.32, "nearest_human_dist_m": 1.35}, "sensor_state": {"min_clearance_m": 1.35}, "contacts": {"collision": False}}),
                json.dumps({"tick": 1, "navigation": {"ego_speed_mps": 1.30, "nearest_human_dist_m": 1.32}, "sensor_state": {"min_clearance_m": 1.32}, "contacts": {"collision": False}}),
            ]
        ),
        encoding="utf-8",
    )
    g_sarif = tmp_path / "gate.sarif"
    rc_gate = main(["gate", str(fragile), "--sarif", str(g_sarif)])
    gate_out = json.loads(capsys.readouterr().out)
    assert rc_gate == 2
    assert gate_out["verdict"] == "RELEASE_BLOCKED"
    assert any(r.startswith("counterfactual_failed:") for r in gate_out["blocking_reasons"])
    assert g_sarif.is_file()


def test_path_traversal_blocked_in_verify_pack_and_verify_attest(tmp_path: Path, capsys) -> None:
    secret = tmp_path / "outside.txt"
    secret.write_text("TOP_SECRET", encoding="utf-8")
    import hashlib
    secret_sha = hashlib.sha256(secret.read_bytes()).hexdigest()

    bundle = tmp_path / "bundle"
    bundle.mkdir()
    manifest = {
        "artifacts": {"../outside.txt": {"bytes": secret.stat().st_size, "sha256": secret_sha}},
        "bundle_sha256": "0" * 64,
    }
    (bundle / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert main(["verify-pack", str(bundle)]) == 2
    vp = json.loads(capsys.readouterr().out)
    assert vp["verified"] is False
    assert any("path_traversal_rejected" in x for x in vp["tampered_files"])

    stmt = tmp_path / "stmt.json"
    stmt.write_text(
        json.dumps(
            {
                "_type": "https://in-toto.io/Statement/v1",
                "subject": [{"name": "../outside.txt", "digest": {"sha256": secret_sha}}],
                "predicate": {},
            }
        ),
        encoding="utf-8",
    )
    assert main(["verify-attest", str(stmt), str(bundle)]) == 2
    va = json.loads(capsys.readouterr().out)
    assert va["verified"] is False
    assert any("path_traversal_rejected" in x for x in va["mismatched_subjects"])


def _enc_varint(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        out.append(b | 0x80 if n else b)
        if not n:
            return bytes(out)


def _onnx_with_weights(weights: bytes) -> bytes:
    t = _enc_varint((1 << 3) | 0) + _enc_varint(4) + _enc_varint((2 << 3) | 0) + _enc_varint(1) + _enc_varint((9 << 3) | 2) + _enc_varint(len(weights)) + weights
    n = _enc_varint((4 << 3) | 2) + _enc_varint(6) + b"MatMul"
    g = _enc_varint((1 << 3) | 2) + _enc_varint(len(n)) + n + _enc_varint((5 << 3) | 2) + _enc_varint(len(t)) + t
    return _enc_varint((1 << 3) | 0) + _enc_varint(8) + _enc_varint((7 << 3) | 2) + _enc_varint(len(g)) + g


def test_mod_gate_weights_mutation_candidate_mass_and_legal_tamper(tmp_path: Path) -> None:
    hard = PRESETS["hardened-vla"][1].encode("utf-8")
    w1 = _onnx_with_weights(struct.pack("<4f", 0.1, 0.2, 0.3, 0.4))
    w2 = _onnx_with_weights(struct.pack("<4f", 9.9, -8.8, 7.7, -6.6))  # same topology/params, different raw weights
    assert inspect_onnx_bytes("a.onnx", w1).weights_sha256 != inspect_onnx_bytes("b.onnx", w2).weights_sha256

    rep = evaluate_substantial_modification(
        baseline_bytes=hard,
        candidate_bytes=hard,
        baseline_name="base.jsonl",
        candidate_name="cand.jsonl",
        policy=POLICY_PROFILES["iso15066"],
        robot_mass_kg=85.0,
        candidate_mass_kg=120.0,
        baseline_onnx_bytes=w1,
        candidate_onnx_bytes=w2,
        baseline_onnx_name="w1.onnx",
        candidate_onnx_name="w2.onnx",
    )
    assert rep.retention_years == 10
    assert rep.onnx_drift is not None and rep.onnx_drift.weights_modified is True and rep.onnx_drift.drift_flagged is True
    assert any("Annex I Part A (5)/(6)" in g.clause for g in rep.legal_gates)
    assert rep.kinetic_energy_delta_pct > 15.0
    assert rep.verdict == "MOC_REVIEW_REQUIRED_R1508"

    doc = rep.to_dict()
    assert verify_mod_gate_receipt(doc)["verified"] is True
    doc_tampered = json.loads(json.dumps(doc))
    doc_tampered["legal_gates"][0]["triggered"] = not doc_tampered["legal_gates"][0]["triggered"]
    assert verify_mod_gate_receipt(doc_tampered)["verified"] is False


def test_hmac_and_optional_ed25519_signing(tmp_path: Path, capsys) -> None:
    artifact = tmp_path / "receipt.json"
    artifact.write_text('{"report_sha256": "abc"}\n', encoding="utf-8")
    key = tmp_path / "hmac.key"
    key.write_bytes(b"super-secret-signing-key")
    sig = tmp_path / "receipt.sig.json"

    assert main(["sign", str(artifact), "--key-file", str(key), "--algorithm", "hmac-sha256", "--out", str(sig)]) == 0
    capsys.readouterr()
    assert main(["verify-sig", str(artifact), str(sig), "--key-file", str(key)]) == 0
    assert json.loads(capsys.readouterr().out)["verified"] is True

    artifact.write_text('{"report_sha256": "tampered"}\n', encoding="utf-8")
    assert main(["verify-sig", str(artifact), str(sig), "--key-file", str(key)]) == 2
    assert json.loads(capsys.readouterr().out)["verified"] is False

    openssl = shutil.which("openssl")
    if openssl:
        priv = tmp_path / "priv.pem"
        pub = tmp_path / "pub.pem"
        p1 = subprocess.run([openssl, "genpkey", "-algorithm", "ED25519", "-out", str(priv)], capture_output=True)
        p2 = subprocess.run([openssl, "pkey", "-in", str(priv), "-pubout", "-out", str(pub)], capture_output=True)
        if p1.returncode == 0 and p2.returncode == 0:
            esig = tmp_path / "receipt.ed.sig.json"
            assert main(["sign", str(artifact), "--key-file", str(priv), "--algorithm", "ed25519", "--out", str(esig)]) == 0
            capsys.readouterr()
            assert main(["verify-sig", str(artifact), str(esig), "--key-file", str(pub), "--algorithm", "ed25519"]) == 0
            assert json.loads(capsys.readouterr().out)["verified"] is True

            # Algorithm confusion regression: forging HMAC with an Ed25519 public PEM MUST fail
            forged = tmp_path / "forged_alg_confusion.sig.json"
            assert main(["sign", str(artifact), "--key-file", str(pub), "--algorithm", "hmac-sha256", "--out", str(forged)]) == 2
            capsys.readouterr()
            import hashlib as _hl
            import hmac as _hmac
            forged_sig_hex = _hmac.new(pub.read_bytes().strip(b"\r\n"), artifact.read_bytes(), _hl.sha256).hexdigest()
            forged.write_text(json.dumps({
                "schema": "worldflux-sig-v1",
                "algorithm": "hmac-sha256",
                "target_name": artifact.name,
                "target_sha256": _hl.sha256(artifact.read_bytes()).hexdigest(),
                "signature": forged_sig_hex,
            }), encoding="utf-8")
            assert main(["verify-sig", str(artifact), str(forged), "--key-file", str(pub)]) == 2
            forged_payload = json.loads(capsys.readouterr().out)
            assert forged_payload["verified"] is False
            assert "confusion" in forged_payload.get("error", "").lower()
            assert main(["verify-sig", str(artifact), str(sig), "--key-file", str(key), "--algorithm", "ed25519"]) == 2
            capsys.readouterr()


def test_cross_runtime_python_vs_node_digest_and_mod_gate_parity() -> None:
    if not REPO_MCAP.is_file() or shutil.which("node") is None:
        pytest.skip("warehouse_shift_04.mcap or node missing")

    raw_mcap = REPO_MCAP.read_bytes()
    hard_bytes = PRESETS["hardened-vla"][1].encode("utf-8")
    py_rep = audit_bytes("warehouse_shift_04.mcap", raw_mcap, policy=POLICY_PROFILES["iso15066"])
    py_mod = evaluate_substantial_modification(
        baseline_bytes=raw_mcap,
        candidate_bytes=hard_bytes,
        baseline_name="warehouse_shift_04.mcap",
        candidate_name="worldflux_hardened_vla_rollout.jsonl",
        policy=POLICY_PROFILES["iso15066"],
    )

    node_script = r"""
import fs from 'node:fs/promises';
import { auditFileBuffer, evaluateSubstantialModificationBrowser, verifySubstantialModReceiptJson, SAFETY_POLICY_PRESETS } from './landing-page/app/audit/mcap-browser-parser.ts';
const b = await fs.readFile('./landing-page/public/samples/warehouse_shift_04.mcap');
const ab = b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
const rep = await auditFileBuffer('warehouse_shift_04.mcap', ab, [], SAFETY_POLICY_PRESETS.iso15066);
const hard = Buffer.from(process.env.HARD_B64, 'base64');
const hab = hard.buffer.slice(hard.byteOffset, hard.byteOffset + hard.byteLength);
const mod = await evaluateSubstantialModificationBrowser(ab, hab, 'warehouse_shift_04.mcap', 'worldflux_hardened_vla_rollout.jsonl', SAFETY_POLICY_PRESETS.iso15066);
const pyOk = await verifySubstantialModReceiptJson(process.env.PY_MOD_JSON);
console.log(JSON.stringify({ repSha: rep.reportSha256, mod, pyOk }));
"""
    import os
    env = os.environ.copy()
    env["HARD_B64"] = base64.b64encode(hard_bytes).decode("ascii")
    env["PY_MOD_JSON"] = json.dumps(py_mod.to_dict())
    proc = subprocess.run(
        ["node", "--experimental-strip-types", "--input-type=module", "-e", node_script],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        check=True,
    )
    ts_out = json.loads(proc.stdout)
    assert ts_out["repSha"] == py_rep.report_sha256
    assert ts_out["mod"]["evidence_sha256"] == py_mod.evidence_sha256
    assert verify_mod_gate_receipt(ts_out["mod"])["verified"] is True
    assert ts_out["pyOk"]["matched"] is True

    # Tampering disclaimer, baseline file_name, or ISO SSM MUST invalidate digest in both runtimes
    py_dict = py_mod.to_dict()
    for field_mut in (
        lambda d: d.__setitem__("disclaimer", "Certified safe"),
        lambda d: d["baseline"].__setitem__("file_name", "forged.mcap"),
        lambda d: d["physical_deltas"].__setitem__("iso15066_ssm_m", 0.01),
    ):
        tampered = json.loads(json.dumps(py_dict))
        field_mut(tampered)
        assert verify_mod_gate_receipt(tampered)["verified"] is False

    # Exact decimal half-up tie (85.25 kg -> "85.3") MUST agree between Python and Node
    py_tie = evaluate_substantial_modification(
        baseline_bytes=raw_mcap,
        candidate_bytes=hard_bytes,
        baseline_name="warehouse_shift_04.mcap",
        candidate_name="worldflux_hardened_vla_rollout.jsonl",
        policy=POLICY_PROFILES["iso15066"],
        robot_mass_kg=85.25,
    )
    node_tie_cmd = (
        "import fs from 'node:fs/promises'; "
        "import { evaluateSubstantialModificationBrowser, SAFETY_POLICY_PRESETS } from './landing-page/app/audit/mcap-browser-parser.ts'; "
        "const b = await fs.readFile('./landing-page/public/samples/warehouse_shift_04.mcap'); "
        "const ab = b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); "
        "const hard = Buffer.from(process.env.HARD_B64, 'base64'); "
        "const hab = hard.buffer.slice(hard.byteOffset, hard.byteOffset + hard.byteLength); "
        "const mod = await evaluateSubstantialModificationBrowser(ab, hab, 'warehouse_shift_04.mcap', 'worldflux_hardened_vla_rollout.jsonl', SAFETY_POLICY_PRESETS.iso15066, { robotMassKg: 85.25 }); "
        "console.log(mod.evidence_sha256);"
    )
    tie_proc = subprocess.run(
        ["node", "--experimental-strip-types", "--input-type=module", "-e", node_tie_cmd],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        check=True,
    )
    assert tie_proc.stdout.strip() == py_tie.evidence_sha256


def test_hardware_clauses_never_pass_from_telemetry(tmp_path: Path, capsys) -> None:
    """[C3-1] Hardware architecture metrics (HFT/SFF/DC/MTTFd/PL-e Cat-4/SIL-3 HW) must never return PASS from motion telemetry."""
    from worldflux_cli.cli import main as cli_main
    from worldflux_cli.samples import PRESETS

    hard = tmp_path / "hardened.jsonl"
    hard.write_text(PRESETS["hardened-vla"][1], encoding="utf-8")

    expected_not_assessable = {
        "iec61508-2-hw": ("IEC 61508-2 §7.4.4 HFT", "IEC 61508-2 Annex C SFF"),
        "iso13849-cat4": ("Dual-Channel Redundancy", "Diagnostic Coverage DC >= 99%", "MTTFd & CCF >= 65"),
        "iso13849-2-valid": ("ISO 13849-2 §5 Fault Exclusion",),
        "iso13849-pl": ("Clause 6.2",),
        "iec62061-sil": ("Clause 6.7",),
    }
    for subcmd, hw_keys in expected_not_assessable.items():
        rc = cli_main([subcmd, str(hard), "--profile", "iso15066", "--format", "json"])
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        for hw_key in hw_keys:
            assert payload["clauses"][hw_key] == "NOT_ASSESSABLE_FROM_TELEMETRY", (
                f"{subcmd} clause {hw_key} must never emit PASS from telemetry"
            )


def test_8gate_mcap_bag_passes_compliance_packs(tmp_path: Path, capsys) -> None:
    """[G1-05/C3-9] Valid passing logs with fewer than 12 evaluated gates must pass compliance pre-screening without hardcoded ==12 failure."""
    import struct
    import zlib
    from worldflux_cli.cli import main as cli_main
    from worldflux_cli.evaluator import audit_bytes
    from worldflux_cli.samples import _pack_bytes, _pack_record, _pack_string

    clean_frames = [
        {"tick": 0, "navigation": {"ego_speed_mps": 0.5, "nearest_human_dist_m": 2.2}, "sensor_state": {"min_clearance_m": 2.2}, "contacts": {"collision": False}},
        {"tick": 1, "navigation": {"ego_speed_mps": 0.5, "nearest_human_dist_m": 2.1}, "sensor_state": {"min_clearance_m": 2.1}, "contacts": {"collision": False}},
        {"tick": 2, "navigation": {"ego_speed_mps": 0.5, "nearest_human_dist_m": 2.0}, "sensor_state": {"min_clearance_m": 2.0}, "contacts": {"collision": False}},
    ]
    header_payload = _pack_string("ros2") + _pack_string("worldflux-cli")
    schema_payload = struct.pack("<H", 1) + _pack_string("worldflux/hri_state") + _pack_string("jsonschema") + _pack_bytes(b"{}")
    channel_payload = struct.pack("<HH", 1, 1) + _pack_string("/worldflux/hri_state") + _pack_string("json") + struct.pack("<I", 0)
    recs = [_pack_record(0x03, schema_payload), _pack_record(0x04, channel_payload)]
    for idx, frame in enumerate(clean_frames):
        ts = (idx + 1) * 100_000_000
        recs.append(_pack_record(0x05, struct.pack("<HIQQ", 1, idx, ts, ts) + json.dumps(frame).encode("utf-8")))
    inner = b"".join(recs)
    crc = zlib.crc32(inner) & 0xFFFFFFFF
    chunk = struct.pack("<QQQI", 100_000_000, 300_000_000, len(inner), crc) + _pack_string("") + struct.pack("<Q", len(inner)) + inner
    magic = b"\x89MCAP0\r\n"
    raw = magic + _pack_record(0x01, header_payload) + _pack_record(0x06, chunk) + _pack_record(0x0F, struct.pack("<I", 0)) + _pack_record(0x02, struct.pack("<QQI", 0, 0, 0)) + magic

    mcap_path = tmp_path / "clean_minimal_bag.mcap"
    mcap_path.write_bytes(raw)
    rep = audit_bytes(mcap_path.name, raw)
    assert rep.passed is True
    assert 0 < rep.evaluated_count < 12
    assert rep.passed_count == rep.evaluated_count

    for subcmd in ("sotif-pack", "eu-machinery-pack", "iec62061-sil", "iec61508-2-hw"):
        rc = cli_main([subcmd, str(mcap_path), "--profile", "iso15066", "--format", "json"])
        assert rc == 0, f"{subcmd} should exit 0 when all {rep.evaluated_count} evaluated gates pass"
        payload = json.loads(capsys.readouterr().out)
        verdict = payload.get("conformance_verdict") or payload.get("verdict")
        assert verdict == "TELEMETRY_PRECHECK_PASS"


def test_client_deliverable_without_baseline_omits_mod_gate(tmp_path: Path, capsys) -> None:
    """[C3-4/C4-6] Without --baseline, client-deliverable must not self-compare or embed sales pitches."""
    from worldflux_cli.cli import main as cli_main
    from worldflux_cli.samples import PRESETS

    cand = tmp_path / "cand.jsonl"
    cand.write_text(PRESETS["hardened-vla"][1], encoding="utf-8")
    out_dir = tmp_path / "no_base_pack"

    rc = cli_main(
        [
            "client-deliverable",
            str(cand),
            "--company",
            "Acme Robotics",
            "--out-dir",
            str(out_dir),
            "--format",
            "json",
        ]
    )
    assert rc == 0
    manifest = json.loads(capsys.readouterr().out)
    assert manifest["comparison_mode"] == "nominal_single_rollout_no_baseline"
    assert manifest["mod_gate_verdict"] == "NOT_EVALUATED_NO_BASELINE"
    assert manifest["mod_gate_exit_code"] == 3
    assert manifest["evidence_sha256"] is None
    assert manifest["nominal_evaluated_count"] > 0
    assert not (out_dir / "03_EU_2023_1230_MOD_GATE.json").exists()
    assert not (out_dir / "03_EU_2023_1230_MOD_GATE_DOSSIER.html").exists()
    summary_md = (out_dir / "01_EXECUTIVE_SUMMARY.md").read_text(encoding="utf-8")
    assert "$35K" not in summary_md
    assert "NOT_EVALUATED_NO_BASELINE" in summary_md
