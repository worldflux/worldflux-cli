"""Zero-dependency pure-Python ONNX ModelProto protobuf wire-format inspector."""

from __future__ import annotations

from array import array
from collections import Counter
from dataclasses import dataclass, field
import hashlib
import math
from pathlib import Path
import struct
import sys
from typing import Any, Iterator

ELEM_TYPE_NAMES: dict[int, str] = {
    0: "undefined",
    1: "float32",
    2: "uint8",
    3: "int8",
    4: "uint16",
    5: "int16",
    6: "int32",
    7: "int64",
    8: "string",
    9: "bool",
    10: "float16",
    11: "float64",
    12: "uint32",
    13: "uint64",
    14: "complex64",
    15: "complex128",
    16: "bfloat16",
    17: "float8e4m3fn",
    18: "float8e4m3fnuz",
    19: "float8e5m2",
    20: "float8e5m2fnuz",
    21: "uint4",
    22: "int4",
    23: "float4e2m1",
    24: "float8e8m0",
    25: "uint2",
    26: "int2",
    27: "float6e2m3",
    28: "float6e3m2",
}


@dataclass(frozen=True)
class TensorSpec:
    """Input or output tensor signature decoded from ONNX ValueInfoProto."""

    name: str
    dtype: str
    shape: list[int | str]


@dataclass(frozen=True)
class OnnxInspectReport:
    """Metadata, tensor signatures, weight integrity, and parameter telemetry for an `.onnx` checkpoint."""

    file_name: str
    file_format: str
    bytes_processed: int
    bytes_uploaded: int
    ir_version: int
    producer_name: str
    producer_version: str
    opset_versions: list[dict[str, Any]]
    graph_name: str
    inputs: list[TensorSpec]
    outputs: list[TensorSpec]
    node_count: int
    initializer_count: int
    parameter_count: int
    op_histogram: dict[str, int]
    file_sha256: str
    weights_sha256: str = ""
    nan_inf_weight_count: int = 0
    has_external_data: bool = False
    external_data_missing: bool = False
    external_data_verified: bool | None = None
    estimated_weights_bytes: int = 0
    tensor_bytes: int = 0
    attribute_tensor_count: int = 0
    tensor_issue_count: int = 0
    tensor_findings: list[dict[str, Any]] = field(default_factory=list)

    @property
    def numeric_coverage(self) -> str:
        if self.tensor_issue_count or (
            self.has_external_data and self.external_data_verified is not True
        ):
            return "INCOMPLETE"
        return "COMPLETE"

    def to_dict(self) -> dict[str, Any]:
        """Serialize ONNX inspection report into a JSON-friendly dict."""
        out: dict[str, Any] = {
            "file_name": self.file_name,
            "file_format": self.file_format,
            "bytes_processed": self.bytes_processed,
            "bytes_uploaded": self.bytes_uploaded,
            "ir_version": self.ir_version,
            "producer_name": self.producer_name,
            "producer_version": self.producer_version,
            "opset_versions": self.opset_versions,
            "graph_name": self.graph_name,
            "inputs": [{"name": t.name, "dtype": t.dtype, "shape": t.shape} for t in self.inputs],
            "outputs": [{"name": t.name, "dtype": t.dtype, "shape": t.shape} for t in self.outputs],
            "node_count": self.node_count,
            "initializer_count": self.initializer_count,
            "parameter_count": self.parameter_count,
            "op_histogram": self.op_histogram,
            "file_sha256": self.file_sha256,
            "weights_sha256": self.weights_sha256,
            "nan_inf_weight_count": self.nan_inf_weight_count,
            "has_external_data": self.has_external_data,
            "external_data_present": self.has_external_data,
            "external_data_missing": self.external_data_missing,
            "estimated_weights_bytes": self.estimated_weights_bytes,
            "tensor_bytes": self.tensor_bytes,
            "tensor_issue_count": self.tensor_issue_count,
            "attribute_tensor_count": self.attribute_tensor_count,
            "tensor_findings": self.tensor_findings,
            "numeric_coverage": self.numeric_coverage,
        }
        if self.external_data_verified is not None:
            out["external_data_verified"] = self.external_data_verified
        return out


_MAX_PB_DEPTH = 32
_MAX_SAFE_NUMEL = (1 << 53) - 1
_MAX_EXTERNAL_WEIGHT_BYTES = 512 * 1024 * 1024

_DTYPE_BITS = {
    1: 32,
    2: 8,
    3: 8,
    4: 16,
    5: 16,
    6: 32,
    7: 64,
    9: 8,
    10: 16,
    11: 64,
    12: 32,
    13: 64,
    14: 64,
    15: 128,
    16: 16,
    17: 8,
    18: 8,
    19: 8,
    20: 8,
    21: 4,
    22: 4,
    23: 4,
    24: 8,
    25: 2,
    26: 2,
    27: 6,
    28: 6,
}


def _read_varint(buf: memoryview, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    length = len(buf)
    step = 0
    while pos < length:
        byte = buf[pos]
        pos += 1
        step += 1
        if step == 10 and ((byte & 0x80) != 0 or byte > 0x01):
            raise ValueError("Malformed protobuf varint overflow.")
        result |= (byte & 0x7F) << shift
        if (byte & 0x80) == 0:
            return result, pos
        shift += 7
    raise ValueError("Truncated protobuf varint.")


def _to_signed_int64(val: int) -> int:
    val &= (1 << 64) - 1
    if val >= (1 << 63):
        return val - (1 << 64)
    return val


def _iter_fields(buf: memoryview, depth: int = 0):
    if depth > _MAX_PB_DEPTH:
        raise ValueError("Maximum protobuf nesting depth exceeded.")
    pos = 0
    length = len(buf)
    while pos < length:
        tag, pos = _read_varint(buf, pos)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if field_num == 0 or field_num >= 1 << 29:
            raise ValueError(f"Invalid protobuf field number {field_num}.")
        if wire_type == 0:
            val, pos = _read_varint(buf, pos)
            yield field_num, wire_type, val
        elif wire_type == 1:
            end = pos + 8
            if end > length:
                raise ValueError("Truncated 64-bit protobuf field.")
            yield field_num, wire_type, buf[pos:end]
            pos = end
        elif wire_type == 2:
            size, pos = _read_varint(buf, pos)
            end = pos + size
            if size < 0 or end > length:
                raise ValueError("Truncated length-delimited protobuf field.")
            yield field_num, wire_type, buf[pos:end]
            pos = end
        elif wire_type == 5:
            end = pos + 4
            if end > length:
                raise ValueError("Truncated 32-bit protobuf field.")
            yield field_num, wire_type, buf[pos:end]
            pos = end
        else:
            raise ValueError(f"Unsupported protobuf wire type: {wire_type}")


def _decode_str(raw: memoryview) -> str:
    return bytes(raw).decode("utf-8", errors="replace")


def _parse_dimension(buf: memoryview) -> int | str:
    dim_val: int | str = "?"
    for field_num, wire_type, val in _iter_fields(buf):
        if field_num == 1 and wire_type == 0:
            dim_val = _to_signed_int64(int(val))
        elif field_num == 2 and wire_type == 2:
            dim_val = _decode_str(val) or "?"
    return dim_val


def _parse_tensor_shape(buf: memoryview) -> list[int | str]:
    dims: list[int | str] = []
    for field_num, wire_type, val in _iter_fields(buf):
        if field_num == 1 and wire_type == 2:
            dims.append(_parse_dimension(val))
    return dims


def _parse_tensor_type(buf: memoryview) -> tuple[str, list[int | str]]:
    dtype = "unknown"
    shape: list[int | str] = []
    for field_num, wire_type, val in _iter_fields(buf):
        if field_num == 1 and wire_type == 0:
            dtype = ELEM_TYPE_NAMES.get(int(val), f"type_{val}")
        elif field_num == 2 and wire_type == 2:
            shape = _parse_tensor_shape(val)
    return dtype, shape


def _parse_type_proto(buf: memoryview) -> tuple[str, list[int | str]]:
    for field_num, wire_type, val in _iter_fields(buf):
        if field_num == 1 and wire_type == 2:
            return _parse_tensor_type(val)
    return "unknown", []


def _parse_value_info(buf: memoryview) -> TensorSpec:
    name = ""
    dtype = "unknown"
    shape: list[int | str] = []
    for field_num, wire_type, val in _iter_fields(buf):
        if field_num == 1 and wire_type == 2:
            name = _decode_str(val)
        elif field_num == 2 and wire_type == 2:
            dtype, shape = _parse_type_proto(val)
    return TensorSpec(name=name or "unnamed", dtype=dtype, shape=shape)


def _hash_ld(hasher: Any, tag: bytes, data: bytes | memoryview) -> None:
    hasher.update(tag)
    hasher.update(struct.pack("<I", len(data)))
    hasher.update(data)


def _integers(value: int | memoryview, signed: bool = True) -> Iterator[int]:
    if isinstance(value, int):
        yield _to_signed_int64(value) if signed else value
        return
    pos = 0
    while pos < len(value):
        item, pos = _read_varint(value, pos)
        yield _to_signed_int64(item) if signed else item


def _count_nonfinite_weight_bytes(dtype: int, blob: bytes | memoryview) -> int:
    # A short trailing element is a storage error. Only count complete numbers.
    fmt = {1: "<f", 14: "<f", 11: "<d", 15: "<d", 10: "<e", 16: "<H"}.get(dtype)
    if fmt:
        size = struct.calcsize(fmt)
        values = struct.iter_unpack(fmt, memoryview(blob)[: len(blob) // size * size])
        if dtype == 16:
            return sum((bits & 0x7F80) == 0x7F80 for (bits,) in values)
        return sum(not math.isfinite(x) for (x,) in values)
    if dtype == 17:
        return sum((b & 0x7F) == 0x7F for b in blob)
    if dtype in (18, 20):
        return sum(b == 0x80 for b in blob)
    if dtype == 19:
        return sum((b & 0x7C) == 0x7C for b in blob)
    if dtype == 24:
        return sum(b == 0xFF for b in blob)
    return 0


@dataclass(frozen=True)
class _ExternalTensor:
    location: str
    dtype: int
    size: int
    entries: list[bytes]


@dataclass
class _TensorAudit:
    nonfinite: int = 0
    malformed: int = 0
    tensor_bytes: int = 0
    attributes: int = 0
    findings: list[dict[str, Any]] = field(default_factory=list)
    external: list[_ExternalTensor] = field(default_factory=list)

    def report(self, location: str, reason: str, count: int = 1) -> None:
        if reason == "nonfinite":
            self.nonfinite += count
        elif not reason.startswith("external_"):
            self.malformed += 1
        if len(self.findings) < 32:
            self.findings.append({"location": location, "reason": reason, "count": count})


def _parse_initializer_details(
    buf: memoryview, hasher: Any, audit: _TensorAudit, location: str, depth: int
) -> int:
    """Read a TensorProto once. Preserve the v1 digest ordering for existing files."""
    dims: list[int] = []
    dtype = 0
    name = b""
    raw = memoryview(b"")
    floats: list[memoryview] = []
    doubles: list[memoryview] = []
    ints = {5: array("q"), 7: array("q"), 11: array("Q")}
    strings: list[memoryview] = []
    external: list[bytes] = []
    is_external = False
    fields: set[int] = set()
    issue = ""

    for key, wire, val in _iter_fields(buf, depth=depth):
        if key == 1 and wire in (0, 2):
            for dim in _integers(val):
                if dim < 0:
                    raise ValueError("Invalid negative dimension in ONNX initializer.")
                dims.append(dim)
        elif key == 2 and wire == 0:
            dtype = int(val)
        elif key == 3 and wire == 2:
            issue = "unsupported_segment"
        elif key == 4 and wire in (2, 5):
            floats.append(val)
            fields.add(key)
        elif key in ints and wire in (0, 2):
            ints[key].extend(_integers(val, signed=key != 11))
            fields.add(key)
        elif key == 6 and wire == 2:
            strings.append(val)
            fields.add(key)
        elif key == 8 and wire == 2:
            name = bytes(val)
        elif key == 9 and wire == 2:
            if key in fields:
                issue = "duplicate_raw_data"
            raw = val
            fields.add(key)
        elif key == 10 and wire in (1, 2):
            doubles.append(val)
            fields.add(key)
        elif key == 13 and wire == 2:
            external.append(bytes(val))
            is_external = True
        elif key == 14 and wire == 0:
            if val not in (0, 1):
                issue = "invalid_data_location"
            is_external |= val == 1

    if name:
        location += "/" + name[:120].decode("utf-8", errors="replace")
    numel = 0 if 0 in dims else 1
    for d in dims:
        numel *= d
        if numel > _MAX_SAFE_NUMEL:
            raise ValueError("ONNX initializer element count exceeds safe integer limit.")

    # See TensorProto in onnx.proto. Packed 2- and 4-bit values also share an
    # int32_data entry. The 6-bit formats use one entry per element in that field.
    bits = _DTYPE_BITS.get(dtype, 0)
    size = (numel * bits + 7) // 8 if dtype != 8 else sum(map(len, strings))
    if is_external:
        audit.external.append(_ExternalTensor(location, dtype, size, external))
    if not bits and dtype != 8:
        issue = "unsupported_dtype"
    elif len(fields) + int(is_external) > 1:
        issue = "mixed_storage"
    elif is_external:
        if dtype == 8:
            issue = "invalid_external_string_storage"
    elif not fields:
        if numel:
            issue = "missing_values"
    elif 9 in fields:
        if dtype == 8:
            issue = "wrong_storage"
        elif len(raw) != size:
            issue = "raw_length_mismatch"
        elif dtype == 9 and any(b > 1 for b in raw):
            issue = "invalid_boolean"
    else:
        expected = {1: 4, 14: 4, 7: 7, 8: 6, 11: 10, 15: 10, 12: 11, 13: 11}.get(dtype, 5)
        if expected not in fields:
            issue = "wrong_storage"
        elif expected in (4, 10):
            blocks = floats if expected == 4 else doubles
            width = 4 if expected == 4 else 8
            if sum(map(len, blocks)) != size or any(len(block) % width for block in blocks):
                issue = "typed_length_mismatch"
        elif expected == 6:
            if len(strings) != numel:
                issue = "typed_length_mismatch"
        elif len(ints[expected]) != (size if bits in (2, 4) else numel):
            issue = "typed_length_mismatch"
        elif dtype == 9 and any(v not in (0, 1) for v in ints[5]):
            issue = "invalid_boolean"
        elif dtype in (27, 28) and any(not 0 <= v <= 63 for v in ints[5]):
            issue = "invalid_float6_encoding"

    audit.tensor_bytes = min(_MAX_SAFE_NUMEL, audit.tensor_bytes + max(len(raw), size))
    if issue:
        audit.report(location, issue)
    nonfinite = _count_nonfinite_weight_bytes(dtype, raw)
    if dtype in (10, 16):
        mask = 0x7C00 if dtype == 10 else 0x7F80
        nonfinite += sum((v & mask) == mask for v in ints[5])
    elif dtype in (17, 18, 19, 20, 24) and ints[5]:
        nonfinite += _count_nonfinite_weight_bytes(dtype, bytes(v & 0xFF for v in ints[5]))
    nonfinite += sum(_count_nonfinite_weight_bytes(1, b) for b in floats)
    nonfinite += sum(_count_nonfinite_weight_bytes(11, b) for b in doubles)
    if nonfinite:
        audit.report(location, "nonfinite", nonfinite)
    if hasher is not None:
        _hash_ld(
            hasher,
            b"T",
            struct.pack("<I", dtype & 0xFFFFFFFF) + b"".join(struct.pack("<q", d) for d in dims),
        )
        if name:
            _hash_ld(hasher, b"N", name)
        if raw:
            _hash_ld(hasher, b"R", raw)
        for tag, blocks in ((b"F", floats), (b"D", doubles)):
            for block in blocks:
                _hash_ld(hasher, tag, block)
        for key, tag in ((5, b"I32"), (7, b"I64"), (11, b"U64")):
            if ints[key]:
                if sys.byteorder != "little":
                    ints[key].byteswap()
                _hash_ld(hasher, tag, memoryview(ints[key]).cast("B"))
        for tag, blocks in ((b"S", strings), (b"EXT", external)):
            for block in blocks:
                _hash_ld(hasher, tag, block)
    return numel


def _external_fields(entries: list[bytes]) -> dict[str, str]:
    result = {}
    for entry in entries:
        parts = {}
        for key, wire, value in _iter_fields(memoryview(entry)):
            if key in (1, 2) and wire == 2:
                if key in parts:
                    raise ValueError("duplicate metadata field")
                parts[key] = bytes(value).decode("utf-8")
        if not parts.get(1) or parts[1] in result or 2 not in parts:
            raise ValueError("invalid external metadata")
        result[parts[1]] = parts[2]
    return result


def _external_path(root: Path, location: str) -> Path:
    # External locations are relative POSIX paths. Reject links before resolving
    # them, and reject drive/UNC paths before any filesystem operation.
    if not location or location.startswith("/") or any(x in location for x in (":", "\\", "\0")):
        raise ValueError("non-local location")
    path = root
    for part in location.split("/"):
        if part == "..":
            raise ValueError("non-local location")
        path = path / part
        if path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction()):
            raise ValueError("link in external tensor path")
    if not path.resolve().is_relative_to(root) or not path.is_file():
        raise ValueError("missing tensor file")
    return path


def _scan_external(audit: _TensorAudit, directory: Path, hasher: Any) -> bool:
    root = directory.resolve()
    valid = True
    checksums: dict[Path, str] = {}
    checked = loaded = 0
    for ref in audit.external:
        location = ""
        issue = "external_metadata_invalid"
        try:
            meta = _external_fields(ref.entries)
            location = meta.get("location", "")
            for key in ("offset", "length"):
                if key in meta and not (meta[key].isascii() and meta[key].isdigit()):
                    raise ValueError("invalid range")
            offset = int(meta.get("offset", "0"))
            issue = "external_file_unavailable"
            path = _external_path(root, location)
            file_size = path.stat().st_size
            issue = "external_range_mismatch"
            length = int(meta["length"]) if "length" in meta else file_size - offset
            if length != ref.size or offset + length > file_size:
                raise ValueError("range does not match shape")
            issue = "external_read_limit"
            if loaded + length > _MAX_EXTERNAL_WEIGHT_BYTES:
                raise ValueError("external tensor budget")
            with path.open("rb") as stream:
                if "checksum" in meta:
                    if path not in checksums:
                        if checked + file_size > _MAX_EXTERNAL_WEIGHT_BYTES:
                            raise ValueError("external checksum budget")
                        # ONNX defines this optional field as the SHA-1 of the
                        # whole file, independent of the current tensor slice.
                        h = hashlib.sha1(usedforsecurity=False)
                        checked += file_size
                        remaining = file_size
                        while remaining:
                            block = stream.read(min(1 << 20, remaining))
                            if not block:
                                raise ValueError("short checksum read")
                            h.update(block)
                            remaining -= len(block)
                        checksums[path] = h.hexdigest()
                    issue = "external_checksum_mismatch"
                    if checksums[path] != meta["checksum"].lower():
                        raise ValueError("checksum mismatch")
                issue = "external_file_unavailable"
                stream.seek(offset)
                loaded += length
                hasher.update(b"EXT_BYTES" + struct.pack("<I", length))
                nonfinite = 0
                while length:
                    n = min(length, 1 << 20)
                    block = stream.read(n)
                    if len(block) != n:
                        raise ValueError("short read")
                    hasher.update(block)
                    nonfinite += _count_nonfinite_weight_bytes(ref.dtype, block)
                    length -= n
                if nonfinite:
                    audit.report(ref.location, "nonfinite", nonfinite)
        except (OSError, ValueError, OverflowError, RuntimeError):
            valid = False
            audit.report(ref.location, issue)
            _hash_ld(
                hasher,
                b"EXT_LIMIT" if issue == "external_read_limit" else b"EXT_MISSING",
                location.encode(),
            )
    return valid


def _parse_opset(buf: memoryview) -> dict[str, Any]:
    domain = "ai.onnx"
    version = 0
    for field_num, wire_type, val in _iter_fields(buf):
        if field_num == 1 and wire_type == 2:
            decoded = _decode_str(val)
            domain = decoded or "ai.onnx"
        elif field_num == 2 and wire_type == 0:
            version = int(val)
    return {"domain": domain, "version": version}


def _inspect_onnx_impl(
    file_name: str,
    raw_bytes: bytes,
    *,
    external_dir: Path | None = None,
    report_path: Path | None = None,
) -> OnnxInspectReport:
    if len(raw_bytes) < 8:
        raise ValueError("File is too small to be a valid ONNX ModelProto.")
    ir_version = node_count = init_count = param_count = 0
    producer_name = producer_version = graph_name = ""
    graph_seen = False
    opsets: list[dict[str, Any]] = []
    inputs: list[TensorSpec] = []
    outputs: list[TensorSpec] = []
    op_counts: Counter[str] = Counter()
    audit = _TensorAudit()
    weight_hasher = hashlib.sha256()

    def tensor(buf: memoryview, depth: int, location: str, *, role: str, top: bool = False) -> None:
        nonlocal param_count
        size = _parse_initializer_details(
            buf, weight_hasher if top else None, audit, location, depth
        )
        if role == "initializer":
            param_count += size
            if param_count > _MAX_SAFE_NUMEL:
                raise ValueError("ONNX model total parameter count exceeds safe integer limit.")
        elif role == "attribute":
            audit.attributes += 1

    def sparse(buf: memoryview, depth: int, location: str, role: str) -> None:
        for key, wire, sub in _iter_fields(buf, depth):
            if wire == 2 and key in (1, 2):
                suffix = "values" if key == 1 else "indices"
                tensor(
                    sub, depth + 1, location + "/" + suffix, role=role if key == 1 else "indices"
                )

    def attribute(buf: memoryview, depth: int, location: str, op: str) -> None:
        # AttributeProto uses fields 6 and 11 for graphs. Fields 7 and 8 are
        # repeated numeric attributes and can be length-delimited when packed.
        name = next(
            (_decode_str(v[:120]) for f, w, v in _iter_fields(buf, depth) if f == 1 and w == 2),
            "attribute",
        )
        location += "/" + name
        for key, wire, value in _iter_fields(buf, depth):
            if wire == 2 and key in (6, 11):
                graph(value, depth + 1, location)
            elif wire == 2 and key in (5, 10):
                tensor(value, depth + 1, location, role="attribute")
            elif wire == 2 and key in (22, 23):
                sparse(value, depth + 1, location, "attribute")
            elif op == "Constant" and key in (2, 7) and wire in (2, 5):
                count = _count_nonfinite_weight_bytes(1, value)
                if count:
                    audit.report(location, "nonfinite", count)

    def node(buf: memoryview, depth: int, location: str, top: bool) -> None:
        nonlocal node_count
        op = "Unknown"
        canonical_length = 0
        for key, wire, value in _iter_fields(buf, depth):
            if key == 4 and wire == 2:
                op = _decode_str(value) or "Unknown"
            if top:
                canonical_length += 16 if wire == 0 else 12 + len(value)
        location += f"/{op[:120]}[{node_count}]"
        node_count += 1
        op_counts[op] += 1
        if top:
            # Hash each field in order without copying an embedded graph or
            # Constant tensor into a second full-size canonical node buffer.
            weight_hasher.update(b"NODE" + struct.pack("<I", canonical_length))
        for key, wire, value in _iter_fields(buf, depth):
            if top:
                if wire == 0:
                    weight_hasher.update(struct.pack("<IIq", key, wire, _to_signed_int64(value)))
                else:
                    weight_hasher.update(struct.pack("<III", key, wire, len(value)))
                    weight_hasher.update(value)
            if key == 5 and wire == 2:
                attribute(value, depth + 1, location, op)

    def graph(buf: memoryview, depth: int, location: str, top: bool = False) -> None:
        nonlocal init_count, graph_name
        for key, wire, value in _iter_fields(buf, depth):
            if wire != 2:
                continue
            if key == 1:
                node(value, depth + 1, location, top)
            elif top and key == 2:
                graph_name = _decode_str(value)
            elif key in (5, 15):
                where = f"{location}/initializer[{init_count}]"
                init_count += 1
                if key == 5:
                    tensor(value, depth + 1, where, role="initializer", top=top)
                else:
                    if top:
                        _hash_ld(weight_hasher, b"SPARSE", value)
                    sparse(value, depth + 1, where, "initializer")
            elif top and key == 11:
                inputs.append(_parse_value_info(value))
            elif top and key == 12:
                outputs.append(_parse_value_info(value))

    for key, wire, value in _iter_fields(memoryview(raw_bytes)):
        if key == 1 and wire == 0:
            ir_version = value
        elif key == 2 and wire == 2:
            producer_name = _decode_str(value)
        elif key == 3 and wire == 2:
            producer_version = _decode_str(value)
        elif key == 8 and wire == 2:
            opsets.append(_parse_opset(value))
            _hash_ld(weight_hasher, b"OPSET", value)
        elif key == 7 and wire == 2:
            if graph_seen:
                raise ValueError("Multiple top-level ONNX graphs.")
            graph_seen = True
            graph(value, 1, "graph", True)
        elif key not in (2, 3, 4, 5, 6, 14):
            payload = value if wire in (1, 2, 5) else str(value).encode("utf-8")
            _hash_ld(weight_hasher, f"MODEL_F{key}_{wire}".encode("ascii"), payload)
            if key == 25 and wire == 2:
                # Inspect each local function definition once, never execute it
                # or expand its call graph.
                fn_name = next(
                    (_decode_str(v[:120]) for f, w, v in _iter_fields(value) if f == 1 and w == 2),
                    "unnamed",
                )
                for f, w, v in _iter_fields(value, 1):
                    if f == 7 and w == 2:
                        node(v, 2, "function/" + fn_name, False)
                    elif f == 11 and w == 2:
                        attribute(v, 2, "function/" + fn_name, "")

    if not graph_seen or ir_version <= 0 or (node_count == 0 and not inputs and not outputs):
        raise ValueError("Invalid or unrecognized ONNX ModelProto payload.")

    verified = None
    if audit.external:
        if external_dir is not None:
            if report_path is not None and report_path.exists():
                for ref in audit.external:
                    try:
                        location = _external_fields(ref.entries).get("location", "")
                        source = _external_path(external_dir.resolve(), location)
                    except (OSError, ValueError, RuntimeError):
                        continue
                    if report_path.samefile(source):
                        raise ValueError("Report output would replace an external ONNX tensor file.")
            verified = _scan_external(audit, external_dir, weight_hasher)
        else:
            for ref in audit.external:
                audit.report(ref.location, "external_unverified")
    return OnnxInspectReport(
        file_name=file_name,
        file_format="ONNX ModelProto",
        bytes_processed=len(raw_bytes),
        bytes_uploaded=0,
        ir_version=ir_version,
        producer_name=producer_name or "unknown",
        producer_version=producer_version,
        opset_versions=opsets,
        graph_name=graph_name or "main_graph",
        inputs=inputs,
        outputs=outputs,
        node_count=node_count,
        initializer_count=init_count,
        parameter_count=param_count,
        op_histogram=dict(sorted(op_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        file_sha256=hashlib.sha256(raw_bytes).hexdigest(),
        weights_sha256=weight_hasher.hexdigest(),
        nan_inf_weight_count=audit.nonfinite,
        has_external_data=bool(audit.external),
        external_data_missing=verified is False,
        external_data_verified=verified,
        estimated_weights_bytes=max(len(raw_bytes), audit.tensor_bytes),
        tensor_bytes=audit.tensor_bytes,
        tensor_issue_count=audit.malformed,
        attribute_tensor_count=audit.attributes,
        tensor_findings=audit.findings,
    )


def inspect_onnx_bytes(file_name: str, raw_bytes: bytes) -> OnnxInspectReport:
    """Decode an `.onnx` protobuf ModelProto in pure Python without external packages."""
    return _inspect_onnx_impl(file_name, raw_bytes, external_dir=None)


def inspect_onnx_file(path: Path, *, report_path: Path | None = None) -> OnnxInspectReport:
    """Load and inspect a local `.onnx` file cleanly, verifying sibling external weight blobs if referenced."""
    resolved = Path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"ONNX file not found: {resolved}")
    if report_path is not None and report_path.exists() and report_path.samefile(resolved):
        raise ValueError("Report output would replace the ONNX model.")
    return _inspect_onnx_impl(
        resolved.name, resolved.read_bytes(), external_dir=resolved.parent, report_path=report_path
    )
