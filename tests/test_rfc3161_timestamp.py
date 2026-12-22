"""Tests for pure-Python RFC 3161 Trusted Timestamping in worldflux-cli."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

_CLI_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_CLI_SRC) not in sys.path:
    sys.path.insert(0, str(_CLI_SRC))

from worldflux_cli.cli import main  # noqa: E402
from worldflux_cli.rfc3161 import (  # noqa: E402
    ID_CT_TST_INFO_OID,
    ID_SIGNED_DATA_OID,
    SHA256_OID,
    build_timestamp_request,
    der_encode_int,
    der_encode_oid,
    der_read_tlv,
    der_tlv,
    parse_and_verify_timestamp_response,
    request_timestamp_token,
)


def _make_synthetic_tsr(
    sha256_digest: bytes,
    *,
    pki_status: int = 0,
    gen_time: bytes = b"20261214123045Z",
    serial: int = 0x1A2B3C,
    nonce: int | None = None,
) -> bytes:
    """Build a minimal synthetic RFC 3161 TimeStampResp DER for unit tests."""
    status_info = der_tlv(0x30, der_encode_int(pki_status))
    alg_id = der_tlv(0x30, der_encode_oid(SHA256_OID) + der_tlv(0x05, b""))
    imprint = der_tlv(0x30, alg_id + der_tlv(0x04, sha256_digest))
    tst_parts = [
        der_encode_int(1),
        der_encode_oid("1.2.3.4"),
        imprint,
        der_encode_int(serial),
        der_tlv(0x18, gen_time),
    ]
    if nonce is not None:
        tst_parts.append(der_encode_int(nonce))
    tst_info_der = der_tlv(0x30, b"".join(tst_parts))
    encap = der_tlv(0x30, der_encode_oid(ID_CT_TST_INFO_OID) + der_tlv(0xA0, der_tlv(0x04, tst_info_der)))
    signed_data = der_tlv(0x30, der_encode_int(3) + der_tlv(0x31, b"") + encap)
    content_info = der_tlv(0x30, der_encode_oid(ID_SIGNED_DATA_OID) + der_tlv(0xA0, signed_data))
    return der_tlv(0x30, status_info + content_info)


class Rfc3161TimestampTests(unittest.TestCase):
    def test_build_and_parse_round_trip(self) -> None:
        payload = b'{"receipt": "eu_2023_1230_mod_gate"}\n'
        digest = hashlib.sha256(payload).digest()
        nonce = 987654321
        tsq = build_timestamp_request(digest, nonce=nonce, cert_req=True)
        tag, _, end = der_read_tlv(tsq, 0)
        self.assertEqual(tag, 0x30)
        self.assertEqual(end, len(tsq))

        tsr = _make_synthetic_tsr(digest, nonce=nonce)
        parsed = parse_and_verify_timestamp_response(tsr, digest, expected_nonce=nonce)
        self.assertEqual(parsed["schema"], "rfc3161-tsr-v1")
        self.assertEqual(parsed["imprint_sha256"], digest.hex())
        self.assertEqual(parsed["gen_time_utc"], "2026-12-14T12:30:45Z")
        self.assertEqual(parsed["serial_hex"], "1a2b3c")
        self.assertFalse(parsed["crypto_verified"])

    def test_rejects_mismatched_digest_nonce_or_pki_error(self) -> None:
        digest = hashlib.sha256(b"original").digest()
        other = hashlib.sha256(b"tampered").digest()
        tsr = _make_synthetic_tsr(digest, nonce=111)
        with self.assertRaises(ValueError):
            parse_and_verify_timestamp_response(tsr, other, expected_nonce=111)
        with self.assertRaises(ValueError):
            parse_and_verify_timestamp_response(tsr, digest, expected_nonce=222)
        rejected = _make_synthetic_tsr(digest, pki_status=2)
        with self.assertRaises(ValueError):
            parse_and_verify_timestamp_response(rejected, digest)

    def test_cli_sign_and_verify_sig_with_tsa_token_and_require_tsa(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "mod_gate.json"
            target.write_text('{"verdict": "REVIEW_REQUIRED"}\n', encoding="utf-8")
            key_file = root / "hmac.key"
            key_file.write_bytes(b"super-secret-signing-key")
            digest = hashlib.sha256(target.read_bytes()).digest()
            tsr_path = root / "token.tsr"
            tsr_path.write_bytes(_make_synthetic_tsr(digest, gen_time=b"20261214010203Z"))
            sig_out = root / "mod_gate.sig.json"

            # Without --tsa-token, default wflux sign works offline; --require-tsa fails closed
            rc = main(["sign", str(target), "--key-file", str(key_file), "--out", str(sig_out)])
            self.assertEqual(rc, 0)
            rc_req = main(["verify-sig", str(target), str(sig_out), "--key-file", str(key_file), "--require-tsa"])
            self.assertEqual(rc_req, 2)

            # With --tsa-token, verify-sig --require-tsa passes cleanly
            rc2 = main(
                [
                    "sign",
                    str(target),
                    "--key-file",
                    str(key_file),
                    "--tsa-token",
                    str(tsr_path),
                    "--out",
                    str(sig_out),
                ]
            )
            self.assertEqual(rc2, 0)
            env = json.loads(sig_out.read_text(encoding="utf-8"))
            self.assertEqual(env["rfc3161_timestamp"]["gen_time_utc"], "2026-12-14T01:02:03Z")
            rc_ok = main(
                [
                    "verify-sig",
                    str(target),
                    str(sig_out),
                    "--key-file",
                    str(key_file),
                    "--algorithm",
                    "hmac-sha256",
                    "--require-tsa",
                ]
            )
            self.assertEqual(rc_ok, 0)

            # Tampering target fails closed even if signature matches old target? Wait: test tampering envelope TSR
            bad_env = dict(env)
            bad_env["rfc3161_timestamp"] = dict(env["rfc3161_timestamp"], tsr_sha256="0" * 64)
            bad_sig = root / "bad.sig.json"
            bad_sig.write_text(json.dumps(bad_env), encoding="utf-8")
            self.assertEqual(
                main(["verify-sig", str(target), str(bad_sig), "--key-file", str(key_file)]),
                2,
            )

    def test_request_timestamp_token_posts_only_sha256_hash(self) -> None:
        secret_log_bytes = b"PROPRIETARY_CAMERA_FRAME_SECRET_DO_NOT_UPLOAD"
        digest = hashlib.sha256(secret_log_bytes).digest()
        captured_bodies: list[bytes] = []

        class _FakeResp(io.BytesIO):
            status = 200
            def __enter__(self):  # type: ignore[override]
                return self
            def __exit__(self, *args):  # type: ignore[override]
                self.close()

        class _FakeOpener:
            def open(self, req, timeout=10.0):
                body = req.data
                captured_bodies.append(body)
                # Extract nonce from request so synthetic response mirrors it cleanly
                _, top_payload, _ = der_read_tlv(body, 0)
                from worldflux_cli.rfc3161 import der_read_children
                children = der_read_children(top_payload)
                nonce_val = int.from_bytes(children[2][1], "big")
                return _FakeResp(_make_synthetic_tsr(digest, nonce=nonce_val))

        with patch("worldflux_cli.rfc3161.urllib.request.build_opener", return_value=_FakeOpener()):
            tsr_der, info = request_timestamp_token(digest, "https://freetsa.org/tsr")
        self.assertTrue(len(tsr_der) > 20)
        self.assertEqual(info["imprint_sha256"], digest.hex())
        self.assertEqual(len(captured_bodies), 1)
        self.assertNotIn(b"PROPRIETARY", captured_bodies[0])
        self.assertIn(digest, captured_bodies[0])


if __name__ == "__main__":
    unittest.main()
