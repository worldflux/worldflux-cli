"""Zero-dependency pure-Python RFC 3161 Trusted Timestamp (TSA) helpers."""

from __future__ import annotations

from datetime import datetime, timezone
import hmac
import math
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import tempfile
from typing import Any
from urllib.parse import urlparse
import urllib.request

SHA256_OID = "2.16.840.1.101.3.4.2.1"
ID_SIGNED_DATA_OID = "1.2.840.113549.1.7.2"
ID_CT_TST_INFO_OID = "1.2.840.113549.1.9.16.1.4"
MAX_TSR_BYTES = 1024 * 1024
MAX_TSA_TIMEOUT_SEC = 60.0
OPENSSL_TIMEOUT_SEC = 30.0

_TAG_BOOLEAN = 0x01
_TAG_INTEGER = 0x02
_TAG_OCTET_STRING = 0x04
_TAG_NULL = 0x05
_TAG_OID = 0x06
_TAG_GENERALIZED_TIME = 0x18
_TAG_SEQUENCE = 0x30


def _der_length(length: int) -> bytes:
    if length < 0x80:
        return bytes([length])
    raw = length.to_bytes((length.bit_length() + 7) // 8, "big")
    return bytes([0x80 | len(raw)]) + raw


def der_tlv(tag: int, payload: bytes) -> bytes:
    """Wrap payload bytes in an explicit DER tag-length-value frame."""
    return bytes([tag]) + _der_length(len(payload)) + payload


def der_encode_int(value: int) -> bytes:
    """Encode a non-negative integer in minimal big-endian DER INTEGER form."""
    if value < 0:
        raise ValueError("Only non-negative DER integers are supported.")
    if value == 0:
        return der_tlv(_TAG_INTEGER, b"\x00")
    raw = value.to_bytes((value.bit_length() + 7) // 8, "big")
    if raw[0] & 0x80:
        raw = b"\x00" + raw
    return der_tlv(_TAG_INTEGER, raw)


def der_encode_oid(oid: str) -> bytes:
    """Encode a dotted-decimal OID string into DER OBJECT IDENTIFIER bytes."""
    arcs = [int(part) for part in oid.split(".")]
    if len(arcs) < 2 or arcs[0] > 2 or (arcs[0] < 2 and arcs[1] >= 40):
        raise ValueError(f"Invalid OID: {oid!r}")
    out = bytearray([arcs[0] * 40 + arcs[1]])
    for arc in arcs[2:]:
        if arc < 0:
            raise ValueError(f"Negative OID arc in {oid!r}")
        chunks = [arc & 0x7F]
        arc >>= 7
        while arc:
            chunks.append((arc & 0x7F) | 0x80)
            arc >>= 7
        out.extend(reversed(chunks))
    return der_tlv(_TAG_OID, bytes(out))


def der_decode_oid(payload: bytes) -> str:
    """Decode DER OBJECT IDENTIFIER payload bytes to dotted string."""
    if not payload:
        raise ValueError("Empty OID payload.")
    first = payload[0]
    arcs = [first // 40, first % 40] if first < 80 else [2, first - 80]
    val = 0
    in_multi = False
    for b in payload[1:]:
        val = (val << 7) | (b & 0x7F)
        in_multi = True
        if not (b & 0x80):
            arcs.append(val)
            val = 0
            in_multi = False
    if in_multi:
        raise ValueError("Truncated OID encoding.")
    return ".".join(str(a) for a in arcs)


def der_read_tlv(data: bytes, offset: int = 0) -> tuple[int, bytes, int]:
    """Read a single DER TLV element starting at offset, returning (tag, value, next_offset)."""
    if offset >= len(data):
        raise ValueError("Unexpected end of DER input.")
    tag = data[offset]
    pos = offset + 1
    if pos >= len(data):
        raise ValueError("Truncated DER length.")
    first_len = data[pos]
    pos += 1
    if first_len & 0x80:
        num_bytes = first_len & 0x7F
        if num_bytes == 0 or pos + num_bytes > len(data):
            raise ValueError("Invalid or indefinite DER length.")
        length = int.from_bytes(data[pos : pos + num_bytes], "big")
        pos += num_bytes
    else:
        length = first_len
    end = pos + length
    if end > len(data):
        raise ValueError("DER value exceeds input buffer.")
    return tag, data[pos:end], end


def der_read_children(payload: bytes) -> list[tuple[int, bytes]]:
    """Parse sequential DER children inside a constructed TLV payload."""
    children: list[tuple[int, bytes]] = []
    pos = 0
    while pos < len(payload):
        tag, val, pos = der_read_tlv(payload, pos)
        children.append((tag, val))
    return children


def _parse_generalized_time(raw: bytes) -> str:
    txt = raw.decode("ascii")
    m = re.fullmatch(r"(\d{4})(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})(?:\.(\d+))?Z", txt)
    if not m:
        raise ValueError(f"Unsupported GeneralizedTime format: {txt!r}")
    yr, mo, dy, hr, mn, sc, frac = m.groups()
    micro = int((frac or "0").ljust(6, "0")[:6])
    dt = datetime(int(yr), int(mo), int(dy), int(hr), int(mn), int(sc), micro, tzinfo=timezone.utc)
    return dt.isoformat().replace("+00:00", "Z")


def build_timestamp_request(
    sha256_digest: bytes,
    *,
    nonce: int | None = None,
    cert_req: bool = True,
) -> bytes:
    """Build an RFC 3161 TimeStampReq DER message for a 32-byte SHA-256 digest."""
    if len(sha256_digest) != 32:
        raise ValueError(f"Expected 32-byte SHA-256 digest, got {len(sha256_digest)} bytes.")
    alg_id = der_tlv(_TAG_SEQUENCE, der_encode_oid(SHA256_OID) + der_tlv(_TAG_NULL, b""))
    imprint = der_tlv(_TAG_SEQUENCE, alg_id + der_tlv(_TAG_OCTET_STRING, sha256_digest))
    parts = [der_encode_int(1), imprint]
    if nonce is not None:
        parts.append(der_encode_int(nonce))
    if cert_req:
        parts.append(der_tlv(_TAG_BOOLEAN, b"\xff"))
    return der_tlv(_TAG_SEQUENCE, b"".join(parts))


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        raise RuntimeError(f"TSA redirect blocked (HTTP {code} -> {newurl!r}).")


def _clamp_timeout(timeout_sec: float) -> float:
    if isinstance(timeout_sec, bool) or not isinstance(timeout_sec, (int, float)):
        raise ValueError(f"Invalid TSA timeout: {timeout_sec!r}")
    val = float(timeout_sec)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"TSA timeout must be a finite positive number, got {timeout_sec!r}")
    return min(val, MAX_TSA_TIMEOUT_SEC)


def request_timestamp_token(
    sha256_digest: bytes,
    tsa_url: str,
    *,
    timeout_sec: float = 10.0,
    allow_insecure_http: bool = False,
) -> tuple[bytes, dict[str, Any]]:
    """Post ONLY the 32-byte SHA-256 hash to an RFC 3161 TSA endpoint and verify response."""
    parsed = urlparse(tsa_url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"TSA URL must be http(s):// with a valid host: {tsa_url!r}")
    if parsed.scheme == "http" and not allow_insecure_http:
        raise ValueError(f"Plaintext http:// TSA URL rejected by default (use https://): {tsa_url!r}")
    clamped_timeout = _clamp_timeout(timeout_sec)
    nonce = secrets.randbits(63)
    tsq = build_timestamp_request(sha256_digest, nonce=nonce, cert_req=True)
    req = urllib.request.Request(
        tsa_url,
        data=tsq,
        method="POST",
        headers={
            "Content-Type": "application/timestamp-query",
            "Accept": "application/timestamp-reply",
        },
    )
    opener = urllib.request.build_opener(_NoRedirectHandler())
    with opener.open(req, timeout=clamped_timeout) as resp:
        status = getattr(resp, "status", 200)
        if status != 200:
            raise RuntimeError(f"TSA endpoint returned HTTP {status}")
        tsr_der = resp.read(MAX_TSR_BYTES + 1)
    if len(tsr_der) > MAX_TSR_BYTES:
        raise ValueError(f"TSA response exceeded maximum allowed size ({MAX_TSR_BYTES} bytes).")
    info = parse_and_verify_timestamp_response(
        tsr_der,
        sha256_digest,
        expected_nonce=nonce,
    )
    return tsr_der, info


def _verify_openssl_ts(
    tsr_der: bytes,
    expected_sha256_digest: bytes,
    ca_file: Path,
    *,
    timeout_sec: float = OPENSSL_TIMEOUT_SEC,
) -> tuple[bool, str]:
    openssl = shutil.which("openssl")
    if not openssl:
        return False, "OpenSSL binary not found for TSA certificate chain verification."
    if not ca_file.is_file():
        return False, f"TSA CA bundle not found: {ca_file}"
    clamped_timeout = _clamp_timeout(timeout_sec)
    with tempfile.NamedTemporaryFile(suffix=".tsr", delete=False) as tf:
        tf.write(tsr_der)
        tmp_tsr = Path(tf.name)
    try:
        try:
            proc = subprocess.run(
                [
                    openssl,
                    "ts",
                    "-verify",
                    "-digest",
                    expected_sha256_digest.hex(),
                    "-in",
                    str(tmp_tsr),
                    "-CAfile",
                    str(ca_file),
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=clamped_timeout,
            )
        except subprocess.TimeoutExpired:
            return False, f"openssl ts -verify timed out after {clamped_timeout}s."
        ok = proc.returncode == 0
        msg = (proc.stderr or proc.stdout or "").strip()
        return ok, "" if ok else (msg or f"openssl ts -verify failed ({proc.returncode})")
    finally:
        tmp_tsr.unlink(missing_ok=True)


def parse_and_verify_timestamp_response(
    tsr_der: bytes,
    expected_sha256_digest: bytes,
    *,
    expected_nonce: int | None = None,
    ca_file: Path | None = None,
) -> dict[str, Any]:
    """Parse RFC 3161 TimeStampResp DER and verify status, imprint hash, nonce, and optional CA chain."""
    if len(expected_sha256_digest) != 32:
        raise ValueError("Expected 32-byte SHA-256 digest.")
    tag, top_payload, next_off = der_read_tlv(tsr_der, 0)
    if tag != _TAG_SEQUENCE or next_off != len(tsr_der):
        raise ValueError("Invalid TimeStampResp top-level DER SEQUENCE.")
    top_children = der_read_children(top_payload)
    if len(top_children) < 2 or top_children[0][0] != _TAG_SEQUENCE:
        raise ValueError("TimeStampResp missing PKIStatusInfo or timeStampToken.")

    status_children = der_read_children(top_children[0][1])
    if not status_children or status_children[0][0] != _TAG_INTEGER:
        raise ValueError("PKIStatusInfo missing integer status.")
    pki_status = int.from_bytes(status_children[0][1], "big", signed=True)
    if pki_status not in (0, 1):
        raise ValueError(f"TSA rejected timestamp request (PKIStatus={pki_status}).")

    token_tag, token_payload = top_children[1]
    if token_tag != _TAG_SEQUENCE:
        raise ValueError("Invalid timeStampToken ContentInfo.")
    ci_children = der_read_children(token_payload)
    if len(ci_children) < 2 or ci_children[0][0] != _TAG_OID:
        raise ValueError("Malformed ContentInfo inside timeStampToken.")
    if der_decode_oid(ci_children[0][1]) != ID_SIGNED_DATA_OID:
        raise ValueError("timeStampToken ContentInfo is not CMS SignedData.")
    sd_tag, sd_payload, _ = der_read_tlv(ci_children[1][1], 0)
    if sd_tag != _TAG_SEQUENCE:
        raise ValueError("Malformed SignedData sequence.")
    sd_children = der_read_children(sd_payload)
    if len(sd_children) < 3 or sd_children[2][0] != _TAG_SEQUENCE:
        raise ValueError("SignedData missing encapContentInfo.")

    encap_children = der_read_children(sd_children[2][1])
    if len(encap_children) < 2 or encap_children[0][0] != _TAG_OID:
        raise ValueError("Malformed encapContentInfo.")
    if der_decode_oid(encap_children[0][1]) != ID_CT_TST_INFO_OID:
        raise ValueError("encapContentInfo is not id-ct-TSTInfo.")
    oct_tag, tst_der, _ = der_read_tlv(encap_children[1][1], 0)
    if oct_tag != _TAG_OCTET_STRING:
        raise ValueError("Expected OCTET STRING wrapping TSTInfo.")

    tst_tag, tst_payload, _ = der_read_tlv(tst_der, 0)
    if tst_tag != _TAG_SEQUENCE:
        raise ValueError("Malformed TSTInfo SEQUENCE.")
    tst_children = der_read_children(tst_payload)
    if len(tst_children) < 5:
        raise ValueError("Incomplete TSTInfo structure.")

    imprint_children = der_read_children(tst_children[2][1])
    if len(imprint_children) != 2 or imprint_children[0][0] != _TAG_SEQUENCE or imprint_children[1][0] != _TAG_OCTET_STRING:
        raise ValueError("Malformed TSTInfo messageImprint.")
    alg_children = der_read_children(imprint_children[0][1])
    if not alg_children or alg_children[0][0] != _TAG_OID or der_decode_oid(alg_children[0][1]) != SHA256_OID:
        raise ValueError("TSTInfo hashAlgorithm is not SHA-256.")

    imprint_digest = imprint_children[1][1]
    if not hmac.compare_digest(imprint_digest, expected_sha256_digest):
        raise ValueError("TSTInfo SHA-256 messageImprint does not match target artifact.")

    serial_hex = tst_children[3][1].hex()
    gen_time_utc = _parse_generalized_time(tst_children[4][1])

    nonce_val: int | None = None
    for child_tag, child_val in tst_children[5:]:
        if child_tag == _TAG_INTEGER:
            nonce_val = int.from_bytes(child_val, "big")
            break
    if expected_nonce is not None and nonce_val != expected_nonce:
        raise ValueError("TSA response nonce mismatch.")

    crypto_verified = False
    crypto_error = ""
    if ca_file is not None:
        crypto_verified, crypto_error = _verify_openssl_ts(tsr_der, expected_sha256_digest, ca_file)
        if not crypto_verified:
            raise ValueError(crypto_error)

    return {
        "schema": "rfc3161-tsr-v1",
        "pki_status": pki_status,
        "hash_algorithm": "sha256",
        "imprint_sha256": imprint_digest.hex(),
        "serial_hex": serial_hex,
        "gen_time_utc": gen_time_utc,
        "nonce_present": nonce_val is not None,
        "crypto_verified": crypto_verified,
    }
