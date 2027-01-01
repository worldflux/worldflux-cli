"""Local field and text filtering plus a separate typed telemetry projection."""

from __future__ import annotations

from functools import lru_cache
import ipaddress
import math
import re
from typing import Any
import unicodedata


# Strict exports select explicit shape and type, including inside trusted sections.
# A list cannot donate a shorter vector by having individual entries filtered out.
_NUMBERS = frozenset("""
    t ts time tick timestamp log_time timestamp_ns log_time_ns episode_index frame_index task_index latency_ms
    ego_speed_mps speed_mps nearest_human_dist_m min_clearance_m clearance_m ttc_s
    jerk_mps3 executed_accel_mps2 accel_mps2 zmp_x_m support_radius_m corridor_width_cm
    drop_cm step_cm localization_error_m abort_prob friction_mu commanded_speed_mps actual_speed_mps
    commanded_linear_x actual_linear_x angular_z_rps inference_ms chunk_id chunk_index
""".split())
_FLAGS = frozenset("collision rgb_glare_active sun_glare safety_override_active unsigned_override".split())
TELEMETRY_VECTORS = frozenset(
    "action observation.state requested_action executed_action joint_positions joint_velocities".split()
)
_SECTIONS = {
    "navigation": frozenset("""
        ego_speed_mps commanded_speed_mps nearest_human_dist_m angular_z_rps pose_x_m pose_y_m pose_z_m
    """.split()),
    "sensor_state": frozenset({"min_clearance_m", "rgb_glare_active", "localization_error_m"}),
    "contacts": frozenset({"collision"}),
    "dynamics": frozenset({"accel_mps2", "zmp_x_m", "support_radius_m"}),
    "geometry": frozenset({"corridor_width_cm", "drop_cm", "step_cm"}),
    "action_provenance": frozenset({"jerk_mps3", "executed_accel_mps2"}),
    "interlock": frozenset({"safety_override_active", "unsigned_override"}),
    "chunk_state": frozenset({"abort_prob", "inference_ms", "chunk_id", "chunk_index"}),
}
TELEMETRY_ALLOWLIST_TOP_KEYS = _NUMBERS | _FLAGS | TELEMETRY_VECTORS | frozenset(_SECTIONS)
_SAFE_FIELDS = TELEMETRY_ALLOWLIST_TOP_KEYS | frozenset().union(*_SECTIONS.values())


def _number(value: Any) -> bool:
    if isinstance(value, int):
        return not isinstance(value, bool)
    return isinstance(value, float) and math.isfinite(value)


def _scalar(key: str, value: Any) -> bool:
    if key in _FLAGS:
        return isinstance(value, bool) or (_number(value) and value in (0, 1))
    return _number(value)


def telemetry_only(frame: dict[str, Any]) -> tuple[dict[str, Any], int]:
    """Keep only numeric telemetry, flags and flat numeric vectors. Count discarded fields."""
    result: dict[str, Any] = {}
    dropped = 0
    for key, value in frame.items():
        if key in _SECTIONS and isinstance(value, dict):
            selected = {
                name: item for name, item in value.items()
                if name in _SECTIONS[key] and _scalar(name, item)
            }
            dropped += len(value) - len(selected)
            if selected:
                result[key] = selected
        elif key in TELEMETRY_VECTORS and isinstance(value, list) and all(_number(item) for item in value):
            result[key] = value
        elif (key in _NUMBERS or key in _FLAGS) and _scalar(key, value):
            result[key] = value
        else:
            dropped += 1
    return result, dropped


PROHIBITED_BIOMETRIC_KEYS = frozenset("""
    face_mesh iris_scan voiceprint fingerprint biometric_id raw_face_crop face_embedding face_landmarks
    person_id operator_name operator_id full_name phone_number phone ip_address license_plate patient_mrn
    rgb_frame raw_image raw_video video_frame camera_rgb raw_audio gps_coordinates gps pii ssn email
    email_address user_email user_name first_name last_name user_id employee_id employee_name patient_id
    patient_name date_of_birth dob home_address street_address postal_address mobile_number mobile_phone
    latitude longitude gps_latitude gps_longitude geolocation client_ip source_ip mac_address
    api_key password pwd access_token refresh_token bearer_token client_secret authorization cookie set_cookie
    credit_card credit_card_number card_number images image image_data video audio
""".split())
_COMPACT = {key.replace("_", ""): key for key in PROHIBITED_BIOMETRIC_KEYS}
_CAMEL = re.compile(r"([a-z0-9])([A-Z])")
_FORMAT = re.compile("[\u200b-\u200f\u2060\ufeff]")


def normalize_key(key: str) -> str:
    cleaned = _FORMAT.sub("", unicodedata.normalize("NFKC", key)) if not key.isascii() else key
    words = _CAMEL.sub(r"\1_\2", cleaned)
    return re.sub(r"[^a-zA-Z0-9]+", "_", words).strip("_").lower()


def sensitive_category(key: str) -> str | None:
    """Return a fixed category, never the source's potentially identifying key text."""
    if len(key) <= 128:
        return _cached_category(key)
    return _sensitive_category(key)


@lru_cache(maxsize=4096)
def _cached_category(key: str) -> str | None:
    return _sensitive_category(key)


def _sensitive_category(key: str) -> str | None:
    if key in _SAFE_FIELDS:
        return None
    if key in PROHIBITED_BIOMETRIC_KEYS:
        return key
    if "%" in key:
        encoded = key.encode("utf-8", "surrogatepass")
        for _ in range(_MAX_QUOTING_LAYERS):
            decoded = _unquote_view(encoded)
            if decoded == encoded:
                break
            encoded = decoded
        key = encoded.decode("utf-8", "surrogateescape")
    if not key.isascii():
        key = _FORMAT.sub("", unicodedata.normalize("NFKC", key))
    if key.strip().lower() in {"__proto__", "constructor", "prototype"}:
        return "reserved_key"
    norm = normalize_key(key)
    if norm.startswith("observation_image"):
        return "observation.images"
    parts = norm.rsplit("_", 4)
    for width in range(min(len(parts), 4), 0, -1):
        category = _COMPACT.get("".join(parts[-width:]))
        if category:
            return category
    return None


# Bound local parts and candidate lengths so long metadata values cannot induce
# repeated rescans. Only the matched substring is replaced, never surrounding text.
_EMAIL = re.compile(
    r"(?<![\w!#$%&*+^_`{|}~-])[\w!#$%&*+^_`{|}~-][\w.!#$%&'*+^_`{|}~-]{0,255}(?:[@＠]|%(?:25)*40)"
    r"(?:[\w-]{1,63}(?:[.．]|%(?:25)*2[eE]))+[^\W\d_][\w-]{1,62}", re.UNICODE,
)
_DASH = r"\-\u2010-\u2015\u2212\uff0d"
_SEP = r"[\t ./\u00a0\u2000-\u200a\u202f\u205f\u3000" + _DASH + "]"
_SSN = re.compile(rf"(?<![0-9])[0-9]{{3}}[{_DASH}][0-9]{{2}}[{_DASH}][0-9]{{4}}(?![0-9])")
_PHONE = re.compile(
    rf"(?<!\w)(?:[+＋][0-9](?:[()\t .\u00a0\u2000-\u200a\u202f\u205f\u3000{_DASH}]{{0,3}}[0-9]){{7,14}}"
    rf"|(?:\([0-9]{{3}}\){_SEP}?|[0-9]{{3}}{_SEP})[0-9]{{3}}{_SEP}[0-9]{{4}})(?![0-9])"
    r"(?:(?:;ext=|[ \t]*(?:ext(?:ension)?\.?|x)[ \t.:]*)[0-9]{1,8})?", re.IGNORECASE,
)
_ADDRESS = re.compile(
    r"(?<![\w.])(?:[a-fA-F0-9:]{1,38}:)?[0-9]{1,3}(?:\.[0-9]{1,3}){3}(?!\w)"
    r"|(?<![\w:])[a-fA-F0-9:]{2,39}(?![\w:])"
)
_CARD = re.compile(r"(?<!\w)[0-9](?:[ -]?[0-9]){12,18}(?![0-9])")
_SAFE_CONTEXT = re.compile(r"(?:version|release|firmware|build|epoch|timestamp|tick|error[_ -]?code)[ :=#-]*$", re.I)
_CREDENTIAL = re.compile(
    r"""\b(?P<prefix>authorization[ \t]*:[ \t]*(?:basic|bearer)[ \t]+|(?P<bare>bearer[ \t]+)"""
    r"""|(?:api[_ -]?key|(?:access|refresh)[_ -]?token|client[_ -]?secret|password|pwd)"""
    r"""(?:\\?["'])?[ \t]*[:=][ \t]*)"""
    # Keep the exact delimiters. A missing closing quote masks to the line boundary.
    r"""(?:(?P<quote>\\?["'])(?P<quoted>(?:(?!(?P=quote))(?:\\[^\r\n]|[^\\\r\n]))*)"""
    r"""(?P<closing>(?P=quote))?"""
    r"""|(?P<plain>[^\s,;&"']+))""",
    re.I | re.ASCII,
)
_BEARER_TOKEN = re.compile(r"[A-Za-z0-9._~+/-]{8,}=*")
_MEDIA = re.compile(
    r"(?:data:(?:image|audio|video|application)/[A-Za-z0-9.+-]+;base64,[A-Za-z0-9+/=]{16,}"
    r"|(?:/9j/|iVBORw0KGgo|R0lGOD|UklGR|JVBERi0)[A-Za-z0-9+/=]{16,}"
    r"|[A-Za-z0-9+/]{128,}={0,2})",
    re.IGNORECASE | re.ASCII,
)
_MASK = "[REDACTED_PII]"
_MAIL_HINT = re.compile(r"[@＠]|%(?:25|40|[eE][fF])")
_SPACE = re.compile(r"\s")
_ESCAPED_OCTET = re.compile(rb"%([0-9a-fA-F]{2})")
_OCTETS = tuple(bytes([n]) for n in range(256))
_MAX_QUOTING_LAYERS = 8


def _unquote_view(raw: bytes) -> bytes:
    return _ESCAPED_OCTET.sub(lambda token: _OCTETS[int(token[1], 16)], raw)


def _source_positions(encoded: bytes, positions: list[int]) -> None:
    """Translate ordered byte boundaries back through one decoding step in linear time."""
    tokens = _ESCAPED_OCTET.finditer(encoded)
    token = next(tokens, None)
    shift = 0
    for i, offset in enumerate(positions):
        while token is not None and token.start() < offset + shift:
            shift += token.end() - token.start() - 1
            token = next(tokens, None)
        positions[i] = offset + shift


def _mail_positions(data: bytes) -> list[int]:
    """Treat combining marks as part of names without changing character offsets."""
    decoded = data.decode("utf-8", "surrogateescape")
    view = decoded
    if not decoded.isascii():
        view = "".join("m" if unicodedata.category(c).startswith("M") else c for c in decoded)
    positions: list[int] = []
    previous = byte_end = 0
    for match in _EMAIL.finditer(view):
        for boundary in match.span():
            byte_end += len(decoded[previous:boundary].encode("utf-8", "surrogateescape"))
            positions.append(byte_end)
            previous = boundary
    return positions


def _mailbox_token(text: str) -> tuple[str, int]:
    """Match encoded mailboxes but replace only the corresponding original byte spans."""
    raw = text.encode("utf-8", "surrogatepass")
    current = raw
    layers = []
    # The URL itself may be quoted. Mark structural delimiters when they
    # become visible. A '#' or '&' decoded along with a mailbox inside an
    # already visible URL may belong to the local part and must stay masked.
    url_seen = False
    for depth in range(_MAX_QUOTING_LAYERS + 1):
        if b"://" in current or current.startswith(b"?"):
            if not url_seen or (b"@" not in current and "＠".encode() not in current):
                current = current.replace(b"#", b" ", 1)
                head, query, rest = current.partition(b"?")
                current = head + query + rest.replace(b"&", b" ")
            url_seen = True
        if depth == _MAX_QUOTING_LAYERS or b"%" not in current:
            break
        decoded = _unquote_view(current)
        if decoded == current:
            break
        layers.append(current)
        current = decoded
    positions = _mail_positions(current)
    if not positions:
        return _EMAIL.subn(_MASK, text)
    for layer in reversed(layers):
        _source_positions(layer, positions)
    output = bytearray()
    previous = 0
    for i in range(0, len(positions), 2):
        output.extend(raw[previous:positions[i]])
        output.extend(_MASK.encode("ascii"))
        previous = positions[i + 1]
    output.extend(raw[previous:])
    return output.decode("utf-8", "surrogatepass"), len(positions) // 2


def _mask_mailboxes(text: str) -> tuple[str, int]:
    """Limit matching work to non-space runs containing possible mailbox delimiters."""
    hits = cursor = 0
    parts: list[str] = []
    while hint := _MAIL_HINT.search(text, cursor):
        start = hint.start()
        while start > cursor and not text[start - 1].isspace():
            start -= 1
        space = _SPACE.search(text, hint.end())
        end = space.start() if space else len(text)
        cleaned, count = _mailbox_token(text[start:end])
        parts.extend((text[cursor:start], cleaned))
        hits += count
        cursor = end
    if not hits:
        return text, 0
    parts.append(text[cursor:])
    return "".join(parts), hits


def _card_checksum(token: str) -> bool:
    """Luhn checksum to avoid treating every long measurement as a payment card."""
    digits = [int(c) for c in token if "0" <= c <= "9"]
    if len(set(digits)) < 2:
        return False
    total = 0
    for i, d in enumerate(reversed(digits)):
        n = d * 2 if i % 2 else d
        total += n - 9 if n > 9 else n
    return total % 10 == 0


@lru_cache(maxsize=4096)
def _scrub_text_cached(value: str) -> tuple[str, int]:
    return _scrub_text_impl(value)


def scrub_text(value: str) -> tuple[str, int]:
    if len(value) <= 128:
        return _scrub_text_cached(value)
    return _scrub_text_impl(value)


def _scrub_text_impl(value: str) -> tuple[str, int]:
    hits = 0

    def mask_secret(match: re.Match[str]) -> str:
        nonlocal hits
        token = match["plain"] or match["quoted"]
        if token == _MASK:
            return match[0]
        if match["bare"] and not _BEARER_TOKEN.fullmatch(token):
            return match[0]
        hits += 1
        opening = match["quote"] or ""
        closing = match["closing"] or ""
        return match["prefix"] + opening + _MASK + closing

    # Mask the entire credential before an embedded mailbox or IP can split it.
    text = _CREDENTIAL.sub(mask_secret, value)
    text, mail_hits = _mask_mailboxes(text)
    hits += mail_hits

    def replace_valid(match: re.Match[str]) -> str:
        nonlocal hits
        candidate = match.group()
        if _SAFE_CONTEXT.search(match.string[max(0, match.start() - 24):match.start()]):
            return candidate
        if match.re is _CARD:
            if not _card_checksum(candidate):
                return candidate
        else:
            if "." not in candidate and ":" not in candidate:
                return candidate
            try:
                ipaddress.ip_address(candidate)
            except ValueError:
                return candidate
        hits += 1
        return _MASK

    if "." in text or ":" in text:
        text = _ADDRESS.sub(replace_valid, text)
    if len(text) >= 8:
        for pattern in (_SSN, _PHONE):
            text, count = pattern.subn(_MASK, text)
            hits += count
    if len(text) >= 13:
        text = _CARD.sub(replace_valid, text)
    if len(text) >= 16:
        text, count = _MEDIA.subn("[REDACTED_MEDIA]", text)
        hits += count
    return text, hits


def strip_biometrics(value: Any, found_keys: set[str]) -> tuple[Any, int]:
    """Filter known sensitive fields and recognized inline values in decoded rows."""
    if isinstance(value, str):
        result, count = scrub_text(value)
        if count:
            found_keys.add("inline_pii_value")
        return result, count

    if type(value) is list:
        # Fast path for pure numeric/bool/None robotics vectors (avoids millions of recursive calls).
        all_primitive = True
        for item in value:
            ti = type(item)
            if ti is not float and ti is not int and ti is not bool and item is not None:
                all_primitive = False
                break
        if all_primitive:
            return list(value), 0
        total = 0
        items = []
        for item in value:
            ti = type(item)
            if ti is float or ti is int or ti is bool or item is None:
                items.append(item)
            else:
                cleaned, count = strip_biometrics(item, found_keys)
                items.append(cleaned)
                total += count
        return items, total

    if type(value) is dict:
        total = 0
        fields: dict[str, Any] = {}
        for raw_key, item in value.items():
            key = raw_key if type(raw_key) is str else str(raw_key)
            if key in _SAFE_FIELDS:
                ti = type(item)
                if ti is float or ti is int or ti is bool or item is None:
                    fields[key] = item
                    continue
                if ti is list:
                    all_prim = True
                    for el in item:
                        te = type(el)
                        if te is not float and te is not int and te is not bool and el is not None:
                            all_prim = False
                            break
                    if all_prim:
                        fields[key] = list(item)
                        continue
            category = sensitive_category(key)
            if category is None and key not in _SAFE_FIELDS and scrub_text(key)[1]:
                # Dropping the entire entry also avoids collisions between masked keys.
                category = "inline_pii_key"
            if category:
                found_keys.add(category)
                total += 1
                continue
            fields[key], count = strip_biometrics(item, found_keys)
            total += count
        return fields, total

    return value, 0
