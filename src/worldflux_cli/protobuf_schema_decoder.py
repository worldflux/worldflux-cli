"""Zero-dependency, DoS-bounded embedded Protobuf FileDescriptorSet decoder.

Parses MCAP ``OP_SCHEMA`` records with encoding ``protobuf`` (serialized
``google.protobuf.FileDescriptorSet``) and strictly validates/decodes message
wire payloads without requiring ``protoc`` or generated Python classes.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import struct
from typing import Any

from .redaction import scrub_text, sensitive_category

MAX_SCHEMA_BYTES = 262_144
MAX_TYPES = 128
MAX_FIELDS = 256
MAX_DEPTH = 16
MAX_REPEATED = 65_536
MAX_MSG_BYTES = 16_777_216
MAX_STR_LEN = 65_536
MAX_FIELD_OPS = 200_000
_MAX_FIELD_NUMBER = (1 << 29) - 1

# Protobuf FieldDescriptorProto.Type enum values
_T_DOUBLE = 1
_T_FLOAT = 2
_T_INT64 = 3
_T_UINT64 = 4
_T_INT32 = 5
_T_FIXED64 = 6
_T_FIXED32 = 7
_T_BOOL = 8
_T_STRING = 9
_T_GROUP = 10
_T_MESSAGE = 11
_T_BYTES = 12
_T_UINT32 = 13
_T_ENUM = 14
_T_SFIXED32 = 15
_T_SFIXED64 = 16
_T_SINT32 = 17
_T_SINT64 = 18

_LABEL_REQUIRED = 2
_LABEL_REPEATED = 3

_VARINT_TYPES = frozenset({_T_INT64, _T_UINT64, _T_INT32, _T_BOOL, _T_UINT32, _T_ENUM, _T_SINT32, _T_SINT64})
_FIXED32_TYPES = frozenset({_T_FLOAT, _T_FIXED32, _T_SFIXED32})
_FIXED64_TYPES = frozenset({_T_DOUBLE, _T_FIXED64, _T_SFIXED64})
_PACKABLE_TYPES = _VARINT_TYPES | _FIXED32_TYPES | _FIXED64_TYPES


@dataclass(frozen=True)
class ProtoField:
    name: str
    number: int
    field_type: int
    repeated: bool
    type_name: str = ""
    required: bool = False
    oneof_index: int | None = None


@dataclass(frozen=True)
class ProtoSchema:
    root_type: str
    messages: dict[str, dict[int, ProtoField]]


def _read_varint(buf: memoryview, off: int, end: int) -> tuple[int, int] | None:
    val = 0
    shift = 0
    while off < end and shift < 70:
        b = buf[off]
        off += 1
        val |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            if val > 0xFFFFFFFFFFFFFFFF:
                return None
            return val, off
        shift += 7
    return None


def _iter_wire(buf: memoryview, start: int = 0, end: int | None = None):
    limit = len(buf) if end is None else end
    off = start
    while off < limit:
        tag_res = _read_varint(buf, off, limit)
        if tag_res is None:
            raise ValueError("Truncated protobuf tag varint.")
        tag, off = tag_res
        field_num = tag >> 3
        wire_type = tag & 0x07
        if not 1 <= field_num <= _MAX_FIELD_NUMBER:
            raise ValueError(f"Invalid protobuf field number {field_num}.")
        if wire_type == 0:
            v_res = _read_varint(buf, off, limit)
            if v_res is None:
                raise ValueError("Truncated protobuf varint value.")
            val, off = v_res
            yield field_num, wire_type, val
        elif wire_type == 1:
            if off + 8 > limit:
                raise ValueError("Truncated protobuf 64-bit value.")
            yield field_num, wire_type, buf[off : off + 8]
            off += 8
        elif wire_type == 2:
            l_res = _read_varint(buf, off, limit)
            if l_res is None:
                raise ValueError("Truncated protobuf length prefix.")
            length, off = l_res
            if length > limit - off:
                raise ValueError("Truncated protobuf length-delimited payload.")
            yield field_num, wire_type, buf[off : off + length]
            off += length
        elif wire_type == 5:
            if off + 4 > limit:
                raise ValueError("Truncated protobuf 32-bit value.")
            yield field_num, wire_type, buf[off : off + 4]
            off += 4
        else:
            # Wire types 3/4 (proto2 groups) and 6/7 are rejected fail-closed.
            raise ValueError(f"Unsupported protobuf wire type: {wire_type}")


def _decode_utf8_len(mv: memoryview, max_len: int = MAX_STR_LEN) -> str | None:
    if len(mv) > max_len:
        return None
    try:
        return bytes(mv).decode("utf-8")
    except UnicodeDecodeError:
        return None


def _parse_descriptor_proto(
    mv: memoryview,
    prefix: str,
    out: dict[str, dict[int, ProtoField]],
    depth: int,
) -> bool:
    if depth > MAX_DEPTH or len(out) >= MAX_TYPES:
        return False
    name = ""
    fields: dict[int, ProtoField] = {}
    field_names: set[str] = set()
    nested: list[memoryview] = []
    oneof_count = 0
    try:
        for fnum, wt, val in _iter_wire(mv):
            if fnum == 1 and wt == 2:
                s = _decode_utf8_len(val, 256)
                if s is None:
                    return False
                name = s
            elif fnum == 2 and wt == 2:
                pf = _parse_field_proto(val)
                if pf is None:
                    return False
                if pf.number in fields or pf.name in field_names:
                    return False
                fields[pf.number] = pf
                field_names.add(pf.name)
                if len(fields) > MAX_FIELDS:
                    return False
            elif fnum == 3 and wt == 2:
                nested.append(val)
            elif fnum == 8 and wt == 2:
                oneof_count += 1
                if oneof_count > MAX_FIELDS:
                    return False
    except ValueError:
        return False
    if not name:
        return False
    for pf in fields.values():
        if pf.oneof_index is not None and pf.oneof_index >= oneof_count:
            return False
    full = f"{prefix}.{name}".lstrip(".")
    if full in out:
        return False
    out[full] = fields
    for sub in nested:
        if not _parse_descriptor_proto(sub, full, out, depth + 1):
            return False
    return True


def _parse_field_proto(mv: memoryview) -> ProtoField | None:
    name = ""
    number = 0
    label = 1
    ftype = 0
    type_name = ""
    oneof_index: int | None = None
    try:
        for fnum, wt, val in _iter_wire(mv):
            if fnum == 1 and wt == 2:
                s = _decode_utf8_len(val, 256)
                if s is None:
                    return None
                name = s
            elif fnum == 3 and wt == 0:
                number = int(val)
            elif fnum == 4 and wt == 0:
                label = int(val)
            elif fnum == 5 and wt == 0:
                ftype = int(val)
            elif fnum == 6 and wt == 2:
                s = _decode_utf8_len(val, 512)
                if s is None:
                    return None
                type_name = s.lstrip(".")
            elif fnum == 9 and wt == 0:
                idx = _decode_varint_scalar(_T_INT32, int(val))
                if idx < 0 or idx >= MAX_FIELDS:
                    return None
                oneof_index = int(idx)
    except ValueError:
        return None
    if not name or not 1 <= number <= _MAX_FIELD_NUMBER or not 1 <= ftype <= 18 or ftype == _T_GROUP:
        return None
    if label not in (1, _LABEL_REQUIRED, _LABEL_REPEATED):
        return None
    if oneof_index is not None and label in (_LABEL_REPEATED, _LABEL_REQUIRED):
        return None
    return ProtoField(
        name=name,
        number=number,
        field_type=ftype,
        repeated=(label == _LABEL_REPEATED),
        type_name=type_name,
        required=(label == _LABEL_REQUIRED),
        oneof_index=oneof_index,
    )


def parse_protobuf_schema(schema_name: str, schema_bytes: bytes) -> ProtoSchema | None:
    """Parse an MCAP ``protobuf`` FileDescriptorSet OP_SCHEMA blob."""
    if not schema_name or not schema_bytes or len(schema_bytes) > MAX_SCHEMA_BYTES:
        return None
    messages: dict[str, dict[int, ProtoField]] = {}
    root_mv = memoryview(schema_bytes)
    try:
        for fnum, wt, file_mv in _iter_wire(root_mv):
            if fnum != 1 or wt != 2:
                continue
            pkg = ""
            msg_mvs: list[memoryview] = []
            for ff, fwt, fval in _iter_wire(file_mv):
                if ff == 2 and fwt == 2:
                    s = _decode_utf8_len(fval, 256)
                    if s is None:
                        return None
                    pkg = s
                elif ff == 4 and fwt == 2:
                    msg_mvs.append(fval)
            for msg_mv in msg_mvs:
                if not _parse_descriptor_proto(msg_mv, pkg, messages, 0):
                    return None
    except ValueError:
        return None
    norm_root = schema_name.strip().lstrip(".")
    if norm_root not in messages:
        # Match case-insensitively only if unambiguous.
        matches = [k for k in messages if k.lower() == norm_root.lower()]
        if len(matches) != 1:
            return None
        norm_root = matches[0]
    return ProtoSchema(root_type=norm_root, messages=messages)


_BYTES_SENTINEL = object()


class _PbNode:
    """Internal unredacted message node keeping per-instance required/oneof state."""

    __slots__ = ("msg_name", "values", "seen", "oneof_active")

    def __init__(self, msg_name: str) -> None:
        self.msg_name = msg_name
        self.values: dict[str, Any] = {}
        self.seen: set[int] = set()
        self.oneof_active: dict[int, str] = {}


class _PbDecodeState:
    __slots__ = ("non_finite", "stripped_pii", "omitted_bytes", "repeated_count", "field_ops", "active")

    def __init__(self) -> None:
        self.non_finite = 0
        self.stripped_pii = 0
        self.omitted_bytes = 0
        self.repeated_count = 0
        self.field_ops = 0
        self.active: set[str] = set()


def _zigzag_decode(v: int) -> int:
    return (v >> 1) ^ -(v & 1)


def _decode_varint_scalar(ft: int, raw_v: int) -> Any:
    if ft in (_T_SINT32, _T_SINT64):
        v = _zigzag_decode(raw_v)
        bits = 32 if ft == _T_SINT32 else 64
        if not (-(1 << (bits - 1)) <= v < (1 << (bits - 1))):
            raise ValueError("Signed zigzag integer out of range.")
        return v
    if ft == _T_BOOL:
        if raw_v not in (0, 1):
            return bool(raw_v)
        return bool(raw_v)
    if ft in (_T_INT32, _T_ENUM):
        u64 = raw_v & 0xFFFFFFFFFFFFFFFF
        if u64 >= (1 << 63):
            u64 -= 1 << 64
        if not (-(1 << 31) <= u64 < (1 << 31)):
            raise ValueError("int32/enum varint out of range.")
        return int(u64)
    if ft == _T_INT64:
        u64 = raw_v & 0xFFFFFFFFFFFFFFFF
        if raw_v >= (1 << 64):
            raise ValueError("int64 varint out of range.")
        return int(u64 - (1 << 64)) if u64 >= (1 << 63) else int(u64)
    if ft == _T_UINT32:
        if raw_v >= (1 << 32):
            raise ValueError("uint32 varint out of range.")
        return int(raw_v)
    if ft == _T_UINT64:
        if raw_v >= (1 << 64):
            raise ValueError("uint64 varint out of range.")
        return int(raw_v)
    return int(raw_v)


def _decode_proto_node(
    schema: ProtoSchema,
    msg_name: str,
    mv: memoryview,
    st: _PbDecodeState,
    depth: int,
    *,
    base: _PbNode | None = None,
) -> _PbNode | None:
    if depth > MAX_DEPTH:
        return None
    fields = schema.messages.get(msg_name)
    if fields is None or msg_name in st.active:
        return None
    st.active.add(msg_name)
    node = base if base is not None else _PbNode(msg_name)
    try:
        for fnum, wt, val in _iter_wire(mv):
            st.field_ops += 1
            if st.field_ops > MAX_FIELD_OPS:
                return None
            pf = fields.get(fnum)
            if pf is None:
                # Unknown forward-compatible field: framing already validated.
                continue
            node.seen.add(fnum)
            ft = pf.field_type
            # Packed primitives charge by element below. Every other repeated
            # value consumes one slot, including omitted bytes and submessages.
            if pf.repeated and not (wt == 2 and ft in _PACKABLE_TYPES):
                st.repeated_count += 1
                if st.repeated_count > MAX_REPEATED:
                    return None
            decoded_vals: list[Any] = []
            if wt == 2 and ft in _VARINT_TYPES:
                if not pf.repeated:
                    return None
                # Packed repeated varints
                off = 0
                end = len(val)
                while off < end:
                    vr = _read_varint(val, off, end)
                    if vr is None:
                        return None
                    raw_v, off = vr
                    decoded_vals.append(_decode_varint_scalar(ft, raw_v))
                    st.repeated_count += 1
                    if st.repeated_count > MAX_REPEATED:
                        return None
            elif wt == 2 and ft in _FIXED32_TYPES:
                if not pf.repeated:
                    return None
                if len(val) % 4 != 0:
                    return None
                count = len(val) // 4
                st.repeated_count += count
                if st.repeated_count > MAX_REPEATED:
                    return None
                fmt = "f" if ft == _T_FLOAT else ("i" if ft == _T_SFIXED32 else "I")
                vals = list(struct.unpack(f"<{count}{fmt}", val))
                if ft == _T_FLOAT:
                    for x in vals:
                        if not math.isfinite(float(x)):
                            st.non_finite += 1
                decoded_vals.extend(vals)
            elif wt == 2 and ft in _FIXED64_TYPES:
                if not pf.repeated:
                    return None
                if len(val) % 8 != 0:
                    return None
                count = len(val) // 8
                st.repeated_count += count
                if st.repeated_count > MAX_REPEATED:
                    return None
                fmt = "d" if ft == _T_DOUBLE else ("q" if ft == _T_SFIXED64 else "Q")
                vals = list(struct.unpack(f"<{count}{fmt}", val))
                if ft == _T_DOUBLE:
                    for x in vals:
                        if not math.isfinite(float(x)):
                            st.non_finite += 1
                decoded_vals.extend(vals)
            elif wt == 0 and ft in _VARINT_TYPES:
                decoded_vals.append(_decode_varint_scalar(ft, int(val)))
            elif wt == 5 and ft in _FIXED32_TYPES:
                fmt = "<f" if ft == _T_FLOAT else ("<i" if ft == _T_SFIXED32 else "<I")
                (v,) = struct.unpack(fmt, val)
                if ft == _T_FLOAT and not math.isfinite(float(v)):
                    st.non_finite += 1
                decoded_vals.append(v)
            elif wt == 1 and ft in _FIXED64_TYPES:
                fmt = "<d" if ft == _T_DOUBLE else ("<q" if ft == _T_SFIXED64 else "<Q")
                (v,) = struct.unpack(fmt, val)
                if ft == _T_DOUBLE and not math.isfinite(float(v)):
                    st.non_finite += 1
                decoded_vals.append(v)
            elif wt == 2 and ft == _T_STRING:
                s = _decode_utf8_len(val)
                if s is None:
                    return None
                cleaned, hits = scrub_text(s)
                st.stripped_pii += hits
                decoded_vals.append(cleaned)
            elif wt == 2 and ft == _T_BYTES:
                if pf.oneof_index is not None:
                    prev_oneof = node.oneof_active.get(pf.oneof_index)
                    if prev_oneof is not None and prev_oneof != pf.name:
                        node.values.pop(prev_oneof, None)
                    node.oneof_active[pf.oneof_index] = pf.name
                    node.values[pf.name] = _BYTES_SENTINEL
                # Validate framing, omit raw binary media payload (video/image frames).
                st.omitted_bytes += len(val)
                continue
            elif wt == 2 and ft == _T_MESSAGE:
                same_oneof_ok = (pf.oneof_index is None) or (node.oneof_active.get(pf.oneof_index) == pf.name)
                cur = node.values.get(pf.name)
                existing_sub = cur if (not pf.repeated and same_oneof_ok and isinstance(cur, _PbNode)) else None
                sub = _decode_proto_node(schema, pf.type_name, val, st, depth + 1, base=existing_sub)
                if sub is None:
                    return None
                decoded_vals.append(sub)
            else:
                return None

            if pf.oneof_index is not None:
                prev_oneof = node.oneof_active.get(pf.oneof_index)
                if prev_oneof is not None and prev_oneof != pf.name:
                    node.values.pop(prev_oneof, None)
                node.oneof_active[pf.oneof_index] = pf.name
            if sensitive_category(pf.name) is not None:
                st.stripped_pii += 1
            if pf.repeated:
                existing = node.values.setdefault(pf.name, [])
                existing.extend(decoded_vals)
            elif decoded_vals:
                node.values[pf.name] = decoded_vals[-1]
    except ValueError:
        return None
    finally:
        st.active.discard(msg_name)
    return node


def _validate_and_redact_node(
    schema: ProtoSchema,
    node: _PbNode,
    depth: int,
) -> dict[str, Any] | None:
    if depth > MAX_DEPTH:
        return None
    fields = schema.messages.get(node.msg_name)
    if fields is None:
        return None
    by_name = {pf.name: pf for pf in fields.values()}
    for fnum, pf in fields.items():
        if pf.required and fnum not in node.seen:
            return None
    out: dict[str, Any] = {}
    for fname, val in node.values.items():
        if val is _BYTES_SENTINEL:
            continue
        pf = by_name.get(fname)
        is_pii = sensitive_category(fname) is not None
        if pf is not None and pf.field_type == _T_MESSAGE:
            if pf.repeated and isinstance(val, list):
                red_list: list[dict[str, Any]] = []
                for item in val:
                    if isinstance(item, _PbNode):
                        sub = _validate_and_redact_node(schema, item, depth + 1)
                        if sub is None:
                            return None
                        red_list.append(sub)
                if not is_pii:
                    out[fname] = red_list
                continue
            if isinstance(val, _PbNode):
                sub = _validate_and_redact_node(schema, val, depth + 1)
                if sub is None:
                    return None
                if not is_pii:
                    out[fname] = sub
                continue
        if not is_pii:
            out[fname] = val
    return out


def _decode_proto_msg(
    schema: ProtoSchema,
    msg_name: str,
    mv: memoryview,
    st: _PbDecodeState,
    depth: int,
) -> dict[str, Any] | None:
    node = _decode_proto_node(schema, msg_name, mv, st, depth)
    if node is None:
        return None
    return _validate_and_redact_node(schema, node, depth)


def _is_num_list(val: Any) -> bool:
    return isinstance(val, list) and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in val)


def decode_protobuf_with_schema(
    schema: ProtoSchema,
    msg_bytes: bytes,
    log_time_ns: int,
    *,
    topic: str = "",
) -> tuple[dict[str, Any], int, int] | None:
    """Strictly validate/decode one MCAP protobuf message.

    Returns ``(normalized_frame, non_finite_count, stripped_pii_count)`` or
    ``None`` when malformed/unsupported.
    """
    if len(msg_bytes) > MAX_MSG_BYTES:
        return None
    st = _PbDecodeState()
    decoded = _decode_proto_msg(schema, schema.root_type, memoryview(msg_bytes), st, 0)
    if decoded is None:
        return None

    frame: dict[str, Any] = {
        "schema_decoded": True,
        "schema_name": schema.root_type,
        "topic": topic,
    }
    if log_time_ns >= 0:
        frame["timestamp_ns"] = int(log_time_ns)
        frame["timestamp"] = log_time_ns / 1_000_000_000.0
    if st.omitted_bytes:
        frame["omitted_bytes"] = st.omitted_bytes

    low_keys = {k.lower(): k for k in decoded}
    root_low = schema.root_type.lower()
    ts_obj = decoded.get(low_keys.get("timestamp", ""))
    if isinstance(ts_obj, dict):
        sec = ts_obj.get("seconds")
        nanos = ts_obj.get("nanos", 0)
        if isinstance(sec, int) and not isinstance(sec, bool) and isinstance(nanos, int) and not isinstance(nanos, bool):
            frame["header_stamp"] = float(sec) + float(nanos) / 1_000_000_000.0
    if "jointstate" in root_low:
        pos_key = low_keys.get("position") or low_keys.get("positions") or low_keys.get("joint_positions")
        if pos_key and _is_num_list(decoded[pos_key]):
            frame["action"] = [float(x) for x in decoded[pos_key]]
            name_key = low_keys.get("name") or low_keys.get("names") or low_keys.get("joint_names")
            if name_key and isinstance(decoded[name_key], list):
                frame["joint_names"] = list(decoded[name_key])
    elif "twist" in root_low:
        lin = decoded.get(low_keys.get("linear", ""))
        ang = decoded.get(low_keys.get("angular", ""))
        if isinstance(lin, dict) and isinstance(ang, dict):
            lx, ly, az = lin.get("x"), lin.get("y"), ang.get("z")
            if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (lx, ly, az)):
                frame.setdefault("navigation", {})["ego_speed_mps"] = math.hypot(float(lx), float(ly))
                frame["navigation"]["angular_z_rps"] = float(az)

    return frame, st.non_finite, st.stripped_pii
