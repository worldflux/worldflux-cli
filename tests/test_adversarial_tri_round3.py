"""Round 3 adversarial security, cryptography, compliance citation, and binary parser fuzzing tests."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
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
SAMPLES = REPO_ROOT / "landing-page" / "public" / "samples"

from worldflux_cli import (  # noqa: E402
    POLICY_PROFILES,
    audit_bytes,
    evaluate_substantial_modification,
    verify_mod_gate_receipt,
)
from worldflux_cli.cli import main  # noqa: E402
from worldflux_cli.evaluator import audit_batch_files, sanitize_file  # noqa: E402
from worldflux_cli.mcap_parser import parse_container_bytes  # noqa: E402
from worldflux_cli.onnx_inspector import inspect_onnx_bytes  # noqa: E402
from worldflux_cli.reporter import _csv_safe_cell, render_batch_csv, render_sarif_report  # noqa: E402
from worldflux_cli.samples import PRESETS  # noqa: E402


def _pstr(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<I", len(raw)) + raw


def _pbytes(b: bytes) -> bytes:
    return struct.pack("<I", len(b)) + b


def _rec(op: int, body: bytes) -> bytes:
    return bytes([op]) + struct.pack("<Q", len(body)) + body


def _pb_varint(v: int) -> bytes:
    uv = v & ((1 << 64) - 1) if v < 0 else v
    out = bytearray()
    while True:
        b = uv & 0x7F
        uv >>= 7
        if uv:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _pb_ld(fn: int, data: bytes) -> bytes:
    return _pb_varint((fn << 3) | 2) + _pb_varint(len(data)) + data


def _pb_int(fn: int, val: int) -> bytes:
    return _pb_varint((fn << 3) | 0) + _pb_varint(val)


def _wrap_onnx(graph_body: bytes) -> bytes:
    return _pb_int(1, 8) + _pb_ld(2, b"test") + _pb_ld(7, graph_body)


def _node(op_type: str = "Relu") -> bytes:
    return _pb_ld(4, op_type.encode("utf-8"))


def _value_info(name: str, elem_type: int, dims: list[int]) -> bytes:
    dim_msgs = b"".join(_pb_ld(1, _pb_int(1, d)) for d in dims)
    tensor_t = _pb_int(1, elem_type) + _pb_ld(2, dim_msgs)
    type_p = _pb_ld(1, tensor_t)
    return _pb_ld(1, name.encode("utf-8")) + _pb_ld(2, type_p)


def _mcap_envelope(records: list[bytes], *, with_trailer: bool = True) -> bytes:
    magic = b"\x89MCAP0\r\n"
    hdr = _rec(0x01, _pstr("ros2") + _pstr("r3"))
    end = _rec(0x0F, struct.pack("<I", 0)) + _rec(0x02, struct.pack("<QQI", 0, 0, 0)) + (magic if with_trailer else b"")
    return magic + hdr + b"".join(records) + end


def _run_node_ts(script: str) -> str:
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    proc = subprocess.run(
        [node, "--experimental-strip-types", "--input-type=module", "-e", script],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"Node TS failed:\n{proc.stderr}\n{proc.stdout}"
    return proc.stdout.strip()


def test_r3_mcap_truncation_crc_size_conflict_nested_and_undecoded() -> None:
    schema_rec = _rec(0x03, struct.pack("<H", 1) + _pstr("std_msgs/String") + _pstr("json") + _pbytes(b""))
    chan_rec = _rec(0x04, struct.pack("<HH", 1, 1) + _pstr("/hri") + _pstr("json") + struct.pack("<I", 0))
    msg_ok = _rec(0x05, struct.pack("<HIQQ", 1, 0, 100_000_000, 100_000_000) + b'{"ego_speed_mps": 0.4, "nearest_human_dist_m": 1.6}')

    # 1. Missing trailer magic must fail
    no_tail = _mcap_envelope([schema_rec, chan_rec, msg_ok], with_trailer=False)
    with pytest.raises(ValueError, match="trailer"):
        parse_container_bytes(no_tail)

    # 2. Chunk CRC32 mismatch and uncompressed_size mismatch must fail in Python + TS
    inner = schema_rec + chan_rec + msg_ok
    comp = zlib.compress(inner)
    bad_crc_chunk = _rec(
        0x06,
        struct.pack("<QQQI", 0, 0, len(inner), 0x12345678) + _pstr("zlib") + struct.pack("<Q", len(comp)) + comp,
    )
    bad_crc_mcap = _mcap_envelope([bad_crc_chunk])
    with pytest.raises(ValueError, match="CRC32"):
        parse_container_bytes(bad_crc_mcap)

    bad_size_chunk = _rec(
        0x06,
        struct.pack("<QQQI", 0, 0, len(inner) + 5, zlib.crc32(inner) & 0xFFFFFFFF)
        + _pstr("zlib")
        + struct.pack("<Q", len(comp))
        + comp,
    )
    bad_size_mcap = _mcap_envelope([bad_size_chunk])
    with pytest.raises(ValueError, match="uncompressed_size"):
        parse_container_bytes(bad_size_mcap)

    # 3. Nested chunk inside chunk rejected at depth >= 1
    inner_chunk = _rec(0x06, struct.pack("<QQQI", 0, 0, len(inner), 0) + _pstr("") + struct.pack("<Q", len(inner)) + inner)
    outer_chunk = _rec(0x06, struct.pack("<QQQI", 0, 0, len(inner_chunk), 0) + _pstr("") + struct.pack("<Q", len(inner_chunk)) + inner_chunk)
    with pytest.raises(ValueError, match="Nested MCAP"):
        parse_container_bytes(_mcap_envelope([outer_chunk]))

    # 4. Conflicting schema/channel ID rejected
    conflict_schema = _rec(0x03, struct.pack("<H", 1) + _pstr("evil/Other") + _pstr("ros2msg") + _pbytes(b""))
    with pytest.raises(ValueError, match="Conflicting MCAP schema"):
        parse_container_bytes(_mcap_envelope([schema_rec, conflict_schema, chan_rec, msg_ok]))

    conflict_chan = _rec(0x04, struct.pack("<HH", 1, 1) + _pstr("/other") + _pstr("cdr") + struct.pack("<I", 0))
    with pytest.raises(ValueError, match="Conflicting MCAP channel"):
        parse_container_bytes(_mcap_envelope([schema_rec, chan_rec, conflict_chan, msg_ok]))

    # 5. Undecoded binary message on another channel fails closed even when msg_ok passes
    s_unk = _rec(0x03, struct.pack("<H", 2) + _pstr("sensor_msgs/PointCloud2") + _pstr("ros2msg") + _pbytes(b""))
    c_unk = _rec(0x04, struct.pack("<HH", 2, 2) + _pstr("/pcd") + _pstr("cdr") + struct.pack("<I", 0))
    m_unk = _rec(0x05, struct.pack("<HIQQ", 2, 0, 200_000_000, 200_000_000) + b"\x00\x01\x00\x00\xca\xfe")
    partial_mcap = _mcap_envelope([schema_rec, s_unk, chan_rec, c_unk, msg_ok, m_unk])
    rep_partial = audit_bytes("partial.mcap", partial_mcap)
    assert rep_partial.undecoded_message_count == 1
    assert rep_partial.passed is False
    assert rep_partial.warnings

    # Mirror all 5 assertions in browser TS runtime
    _run_node_ts(
        "import assert from 'node:assert/strict';"
        "import { auditFileBuffer } from './landing-page/app/audit/mcap-browser-parser.ts';"
        f"await assert.rejects(() => auditFileBuffer('no_tail.mcap', new Uint8Array({list(no_tail)}).buffer), /trailer/);"
        f"await assert.rejects(() => auditFileBuffer('bad_crc.mcap', new Uint8Array({list(bad_crc_mcap)}).buffer), /CRC32/);"
        f"await assert.rejects(() => auditFileBuffer('bad_sz.mcap', new Uint8Array({list(bad_size_mcap)}).buffer), /uncompressed_size/);"
        f"await assert.rejects(() => auditFileBuffer('nest.mcap', new Uint8Array({list(_mcap_envelope([outer_chunk]))}).buffer), /Nested MCAP/);"
        f"await assert.rejects(() => auditFileBuffer('csch.mcap', new Uint8Array({list(_mcap_envelope([schema_rec, conflict_schema, chan_rec, msg_ok]))}).buffer), /Conflicting/);"
        f"const partial = await auditFileBuffer('partial.mcap', new Uint8Array({list(partial_mcap)}).buffer);"
        "assert.equal(partial.undecodedMessageCount, 1); assert.equal(partial.passed, false);"
    )


def test_r3_jsonl_corrupt_frames_key_nan_strings_and_proto_pollution() -> None:
    # 1. Corrupt JSONL row fails closed
    corrupt_jsonl = b'{"ego_speed_mps": 0.4, "nearest_human_dist_m": 1.6}\n{corrupt json line\n'
    rep_corrupt = audit_bytes("corrupt.jsonl", corrupt_jsonl)
    assert rep_corrupt.corrupt_line_count == 1
    assert rep_corrupt.passed is False

    # 2. JSONL line containing a "frames" key must NOT crash episode parsing
    jsonl_with_frames = b'{"ego_speed_mps": 0.5, "nearest_human_dist_m": 1.5, "frames": [1, 2]}\n{"ego_speed_mps": 0.6, "nearest_human_dist_m": 1.5}\n'
    rep_wf = audit_bytes("with_frames.jsonl", jsonl_with_frames)
    assert rep_wf.file_format == "JSONL / LeRobot"
    assert rep_wf.frame_count == 2
    assert rep_wf.passed is True

    # 3. Quoted string "NaN check" in browser must NOT trigger NAN_OR_NONFINITE or string rewrite, while __proto__ is stripped
    nan_quote_and_proto = (
        '{"timestamp": 0.0, "ego_speed_mps": 0.5, "nearest_human_dist_m": 1.5, "note": "NaN check", "__proto__": {"isAdmin": true}}\n'
        '{"timestamp": 0.1, "ego_speed_mps": 0.5, "nearest_human_dist_m": 1.5}\n'
    ).encode("utf-8")

    _run_node_ts(
        "import assert from 'node:assert/strict';"
        "import { auditFileBuffer, detectSilentFailuresBrowser } from './landing-page/app/audit/mcap-browser-parser.ts';"
        f"await assert.doesNotReject(async () => {{ const rc = await auditFileBuffer('c.jsonl', new Uint8Array({list(corrupt_jsonl)}).buffer); assert.equal(rc.corruptLineCount, 1); assert.equal(rc.passed, false); }});"
        f"const rf = await auditFileBuffer('wf.jsonl', new Uint8Array({list(jsonl_with_frames)}).buffer); assert.equal(rf.fileFormat, 'JSONL / LeRobot'); assert.equal(rf.frameCount, 2);"
        f"const rn = await auditFileBuffer('nq.jsonl', new Uint8Array({list(nan_quote_and_proto)}).buffer);"
        "assert.ok(rn.sanitizedJsonl.includes('NaN check')); assert.equal(rn.sanitizedJsonl.includes('__proto__'), false);"
        f"const silent = detectSilentFailuresBrowser(rn, undefined, new TextDecoder().decode(new Uint8Array({list(nan_quote_and_proto)})));"
        "assert.equal(silent.some((f) => f.code === 'NAN_OR_NONFINITE'), false);"
    )


def test_r3_onnx_hardening_varints_typed_storage_fp16_bf16_and_external_data() -> None:
    # 1. Malformed field_num=0 & truncated length-delimited field rejected in both Python & TS
    bad_fn0 = _pb_int(0, 1) + b"\x00" * 8
    with pytest.raises(ValueError, match="field number 0"):
        inspect_onnx_bytes("fn0.onnx", bad_fn0)

    trunc_ld = _pb_int(1, 8) + _pb_varint((2 << 3) | 2) + _pb_varint(999) + b"short"
    with pytest.raises(ValueError, match="Truncated"):
        inspect_onnx_bytes("trunc.onnx", trunc_ld)

    # 2. Signed 64-bit -1 dynamic batch dim parity Python vs TS
    vi_dyn = _value_info("obs", 1, [-1, 8])
    onnx_dyn = _wrap_onnx(_pb_ld(11, vi_dyn) + _pb_ld(1, _node("MatMul")))
    rep_dyn = inspect_onnx_bytes("dyn.onnx", onnx_dyn)
    assert rep_dyn.inputs[0].shape == [-1, 8]

    ts_shape = json.loads(
        _run_node_ts(
            "import assert from 'node:assert/strict';"
            "import { inspectOnnxBuffer } from './landing-page/app/audit/mcap-browser-parser.ts';"
            f"await assert.rejects(() => inspectOnnxBuffer('fn0.onnx', new Uint8Array({list(bad_fn0)}).buffer), /field number 0/);"
            f"await assert.rejects(() => inspectOnnxBuffer('t.onnx', new Uint8Array({list(trunc_ld)}).buffer), /Truncated/);"
            f"const r = await inspectOnnxBuffer('dyn.onnx', new Uint8Array({list(onnx_dyn)}).buffer);"
            "console.log(JSON.stringify(r.inputs[0].shape));"
        )
    )
    assert ts_shape == [-1, 8]

    # 3. int32_data weight modification changes weights_sha256
    t_int_a = _pb_ld(1, _pb_int(1, 2)) + _pb_int(2, 6) + _pb_ld(5, _pb_varint(1) + _pb_varint(2))
    t_int_b = _pb_ld(1, _pb_int(1, 2)) + _pb_int(2, 6) + _pb_ld(5, _pb_varint(1) + _pb_varint(9))
    w_a = inspect_onnx_bytes("a.onnx", _wrap_onnx(_pb_ld(1, _node()) + _pb_ld(5, t_int_a)))
    w_b = inspect_onnx_bytes("b.onnx", _wrap_onnx(_pb_ld(1, _node()) + _pb_ld(5, t_int_b)))
    assert w_a.weights_sha256 != w_b.weights_sha256

    # 4. fp16 & bf16 NaN detection
    fp16_nan = struct.pack("<ee", 1.0, float("nan"))
    t_fp16 = _pb_ld(1, _pb_int(1, 2)) + _pb_int(2, 10) + _pb_ld(9, fp16_nan)
    assert inspect_onnx_bytes("fp16.onnx", _wrap_onnx(_pb_ld(1, _node()) + _pb_ld(5, t_fp16))).nan_inf_weight_count == 1

    bf16_inf = struct.pack("<HH", 0x3F80, 0x7F80)  # 1.0 and +Inf in bfloat16
    t_bf16 = _pb_ld(1, _pb_int(1, 2)) + _pb_int(2, 16) + _pb_ld(9, bf16_inf)
    assert inspect_onnx_bytes("bf16.onnx", _wrap_onnx(_pb_ld(1, _node()) + _pb_ld(5, t_bf16))).nan_inf_weight_count == 1

    # 5. external_data_present flags mod_gate & canonical hash covers all onnx_drift fields
    t_ext = _pb_ld(1, _pb_int(1, 2)) + _pb_int(2, 1) + _pb_int(14, 1)
    onnx_ext = _wrap_onnx(_pb_ld(1, _node()) + _pb_ld(5, t_ext) + _pb_ld(11, _value_info("x", 1, [2])))
    ext_insp = inspect_onnx_bytes("ext.onnx", onnx_ext)
    assert ext_insp.has_external_data is True and ext_insp.to_dict()["external_data_present"] is True

    _, hard_txt = PRESETS["hardened-vla"]
    mod_rep = evaluate_substantial_modification(
        baseline_bytes=hard_txt.encode("utf-8"),
        candidate_bytes=hard_txt.encode("utf-8"),
        baseline_name="h.jsonl",
        candidate_name="h.jsonl",
        policy=POLICY_PROFILES["iso15066"],
        baseline_onnx_bytes=onnx_ext,
        candidate_onnx_bytes=onnx_ext,
        baseline_onnx_name="base_ext.onnx",
        candidate_onnx_name="cand_ext.onnx",
    )
    assert mod_rep.onnx_drift is not None
    assert mod_rep.onnx_drift.drift_flagged is True
    assert mod_rep.onnx_drift.external_data_present is True
    mod_dict = mod_rep.to_dict()
    mod_dict["onnx_drift"]["detail"] = "TAMPERED_DETAIL"
    assert verify_mod_gate_receipt(mod_dict)["verified"] is False


def test_r3_bundle_confinement_attest_sig_and_manifest_integrity(tmp_path: Path, capsys) -> None:
    fleet = tmp_path / "fleet"
    fleet.mkdir()
    ok_log = fleet / "ok.jsonl"
    assert main(["sample", "--preset", "hardened-vla", "--out", str(ok_log)]) == 0
    capsys.readouterr()

    pack_dir = tmp_path / "bundle"
    assert main(["compliance-pack", str(fleet), "--out-dir", str(pack_dir)]) == 0
    capsys.readouterr()
    assert main(["verify-pack", str(pack_dir)]) == 0
    capsys.readouterr()

    # 1. Forging manifest summary field failed_files breaks bundle_sha256
    manifest_p = pack_dir / "manifest.json"
    orig_manifest = manifest_p.read_text(encoding="utf-8")
    m_obj = json.loads(orig_manifest)
    m_obj["failed_files"] = 99
    manifest_p.write_text(json.dumps(m_obj, indent=2), encoding="utf-8")
    assert main(["verify-pack", str(pack_dir)]) == 2
    capsys.readouterr()
    manifest_p.write_text(orig_manifest, encoding="utf-8")

    # 2. Extra unlisted artifact in bundle triggers verify-pack failure
    stray = pack_dir / "stray.txt"
    stray.write_text("rogue", encoding="utf-8")
    assert main(["verify-pack", str(pack_dir)]) == 2
    res_stray = json.loads(capsys.readouterr().out)
    assert "stray.txt" in res_stray["unlisted_files"]
    stray.unlink()

    # 3. Attestation must reject dropped subject or missing manifest
    stmt_p = tmp_path / "attest.intoto.json"
    assert main(["attest", str(pack_dir), "--out", str(stmt_p)]) == 0
    capsys.readouterr()
    assert main(["verify-attest", str(stmt_p), str(pack_dir)]) == 0
    capsys.readouterr()

    stmt_doc = json.loads(stmt_p.read_text(encoding="utf-8"))
    stmt_doc["subject"] = stmt_doc["subject"][:-1]
    dropped_p = tmp_path / "dropped.intoto.json"
    dropped_p.write_text(json.dumps(stmt_doc, indent=2), encoding="utf-8")
    assert main(["verify-attest", str(dropped_p), str(pack_dir)]) == 2
    capsys.readouterr()

    # 4. Symlink escape on manifest.json rejected
    outside = tmp_path / "outside_manifest.json"
    outside.write_text(orig_manifest, encoding="utf-8")
    sym_dir = tmp_path / "sym_bundle"
    sym_dir.mkdir()
    try:
        os.symlink(outside, sym_dir / "manifest.json")
    except (OSError, NotImplementedError):
        pass
    else:
        assert main(["verify-pack", str(sym_dir)]) == 2
        capsys.readouterr()

    # 5. SPKI DER Ed25519 key rejected under hmac-sha256 & invalid envelope schema rejected
    spki_der = bytes.fromhex("302a300506032b6570032100") + b"\x11" * 32
    der_key_p = tmp_path / "pub.der"
    der_key_p.write_bytes(spki_der)
    target_p = tmp_path / "artifact.json"
    target_p.write_text('{"ok": true}\n', encoding="utf-8")
    assert main(["sign", str(target_p), "--key-file", str(der_key_p), "--algorithm", "hmac-sha256"]) == 2
    capsys.readouterr()

    forged_sig = tmp_path / "forged.sig.json"
    forged_sig.write_text(
        json.dumps(
            {
                "schema": "worldflux-sig-v1",
                "algorithm": "hmac-sha256",
                "target_sha256": hashlib.sha256(target_p.read_bytes()).hexdigest(),
                "signature": hmac.new(spki_der, target_p.read_bytes(), hashlib.sha256).hexdigest(),
            }
        ),
        encoding="utf-8",
    )
    assert main(["verify-sig", str(target_p), str(forged_sig), "--key-file", str(der_key_p)]) == 2
    capsys.readouterr()


def test_r3_sanitize_escaping_regulatory_precision_and_goldens(tmp_path: Path, capsys) -> None:
    # 1. sanitize video data URI & observation.images + strict allowlist + reject .mcap output
    dirty = tmp_path / "dirty.jsonl"
    dirty.write_text(
        json.dumps(
            {
                "timestamp": 0.1,
                "ego_speed_mps": 0.5,
                "nearest_human_dist_m": 1.6,
                "observation.images.cam_front": "base64img",
                "clip": "prefix data:video/mp4;base64," + ("A" * 40),
                "custom_private_note": "secret",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unsupported output extension"):
        sanitize_file(dirty, tmp_path / "out.parquet")

    san_mcap = tmp_path / "clean_strict.mcap"
    rep_mcap = sanitize_file(dirty, san_mcap, strict_allowlist=True)
    assert rep_mcap.output_written is True
    assert san_mcap.exists() and san_mcap.read_bytes().startswith(b"\x89MCAP0\r\n")
    from worldflux_cli.mcap_parser import inspect_mcap_channels, parse_container_bytes
    mcap_raw = san_mcap.read_bytes()
    assert inspect_mcap_channels(mcap_raw)
    parsed_mcap = parse_container_bytes(mcap_raw)
    assert parsed_mcap.undecoded_message_count == 0
    assert "observation.images" not in json.dumps(parsed_mcap.clean_frames)
    assert "custom_private_note" not in json.dumps(parsed_mcap.clean_frames)

    san_p = tmp_path / "clean_strict.jsonl"
    rep_san = sanitize_file(dirty, san_p, strict_allowlist=True)
    clean_txt = san_p.read_text(encoding="utf-8")
    assert "observation.images" not in clean_txt
    assert "data:video/mp4" not in clean_txt
    assert "custom_private_note" not in clean_txt
    assert rep_san.stripped_biometric_count >= 3

    # 2. CSV formula injection & SARIF URI escaping & EU 2023/1230 / ISO 15066 citations
    formula_log = tmp_path / "=SUM(1,2)!A0.jsonl"
    formula_log.write_text(PRESETS["sunset-glare"][1], encoding="utf-8")
    batch = audit_batch_files([formula_log])
    csv_out = render_batch_csv(batch)
    assert "'\n" not in csv_out and "'=SUM(1,2)!A0.jsonl" in csv_out
    assert _csv_safe_cell("=cmd|'calc'!A0.jsonl") == "'=cmd|'calc'!A0.jsonl"
    sarif_obj = render_sarif_report(batch.reports)
    assert "%3DSUM" in sarif_obj["runs"][0]["results"][0]["locations"][0]["physicalLocation"]["artifactLocation"]["uri"]
    rep_pipe = audit_bytes("=cmd|'calc'!A0.jsonl", PRESETS["sunset-glare"][1].encode("utf-8"))
    sarif_pipe = render_sarif_report([rep_pipe])
    assert "%3Dcmd%7C" in sarif_pipe["runs"][0]["results"][0]["locations"][0]["physicalLocation"]["artifactLocation"]["uri"]

    assert main(["eu-machinery-pack", str(dirty), "--format", "json"]) == 0
    eu_res = json.loads(capsys.readouterr().out)
    assert "EHSR 1.5.16" not in eu_res["markdown"]
    assert "EHSR 3.2.4 / 3.3.3" in eu_res["markdown"]
    assert "Annex IV" in eu_res["markdown"]

    assert main(["iso15066-bio", str(dirty), "--format", "json"]) == 0
    iso_res = json.loads(capsys.readouterr().out)
    assert iso_res["clauses"]["ISO/TS 15066 Annex A PFL"] == "NOT_ASSESSABLE_FROM_TELEMETRY"

    _, glare_txt = PRESETS["sunset-glare"]
    mod = evaluate_substantial_modification(
        baseline_bytes=glare_txt.encode("utf-8"),
        candidate_bytes=glare_txt.encode("utf-8"),
        baseline_name="a.jsonl",
        candidate_name="b.jsonl",
        policy=POLICY_PROFILES["iso15066"],
    )
    gate_clauses = [g.clause for g in mod.legal_gates]
    assert all("3(16)(c)" not in c for c in gate_clauses)
    assert any("Art. 3(16) (chapeau)" in c for c in gate_clauses)

    # 3. Clean golden SHA-256 preservation
    rep_mcap = audit_bytes("warehouse_shift_04.mcap", (SAMPLES / "legacy" / "warehouse_shift_04.mcap").read_bytes())
    assert rep_mcap.report_sha256 == "70b7d585e6d4ae8d5a603ce74c8560ef20bf7a68c16534d6b67fb8a3fbc3210b"
    glare_path = tmp_path / "sidewalk_sunset_glare_demo.jsonl"
    assert main(["sample", "--preset", "sunset-glare", "--out", str(glare_path)]) == 0
    capsys.readouterr()
    rep_glare = audit_bytes("sidewalk_sunset_glare_demo.jsonl", glare_path.read_bytes())
    assert rep_glare.report_sha256 == "f08c4e199b2c4c8f320507506f2b11c2b0ec19d550d98d3e6f7cfe98b9f550df"
    assert inspect_onnx_bytes("worldflux_neural_prm_dpo.onnx", (SAMPLES / "worldflux_neural_prm_dpo.onnx").read_bytes()).parameter_count == 268803
