"""Zero-dependency pure-Python ONNX ModelProto protobuf wire-format inspector."""

from __future__ import annotations

from array import array
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field
import hashlib
import math
import os
from pathlib import Path
import stat
import struct
import sys
from typing import Any, BinaryIO, Iterator

from .mcap_parser import read_bounded_input_bytes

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
    estimated_macs: int = 0
    quantized_op_count: int = 0
    dominant_weight_dtype: str = "float32"
    macs_status: str = "COMPLETE"
    macs_overflow: bool = False
    unestimated_node_count: int = 0
    unknown_shape_count: int = 0
    estimated_activation_bytes: int = 0
    total_activation_traffic_bytes: int = 0
    initializers_in_graph_inputs_count: int = 0
    initializers_in_graph_inputs_complete: bool = True
    macs_by_precision: dict[str, int] = field(default_factory=dict)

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
            "estimated_macs": self.estimated_macs,
            "quantized_op_count": self.quantized_op_count,
            "dominant_weight_dtype": self.dominant_weight_dtype,
            "macs_status": self.macs_status,
            "macs_overflow": self.macs_overflow,
            "unestimated_node_count": self.unestimated_node_count,
            "unknown_shape_count": self.unknown_shape_count,
            "estimated_activation_bytes": self.estimated_activation_bytes,
            "total_activation_traffic_bytes": self.total_activation_traffic_bytes,
            "initializers_in_graph_inputs_count": self.initializers_in_graph_inputs_count,
            "initializers_in_graph_inputs_complete": self.initializers_in_graph_inputs_complete,
            "macs_by_precision": self.macs_by_precision,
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


def _count_hi_mask(buf: memoryview, start: int, step: int, n_bytes: int, min_prev: int) -> int:
    """Exact C-speed IEEE-754 non-finite count: fast-rejects via bytes.count (0x7F/0xFF)."""
    exps = buf[start:n_bytes:step].tobytes()
    c7f = exps.count(0x7F)
    cff = exps.count(0xFF)
    if c7f == 0 and cff == 0:
        return 0
    bad = 0
    prev_off = start - 1
    for target in (0x7F, 0xFF):
        if (target == 0x7F and c7f == 0) or (target == 0xFF and cff == 0):
            continue
        pos = exps.find(target, 0)
        while pos != -1:
            if buf[prev_off + pos * step] >= min_prev:
                bad += 1
            pos = exps.find(target, pos + 1)
    return bad


def _count_nonfinite_weight_bytes(dtype: int, blob: bytes | memoryview) -> int:
    # A short trailing element is a storage error. Only count complete numbers.
    from ._native import count_nonfinite_weights as _native_nf

    native_hit = _native_nf(dtype, blob)
    if native_hit is not None:
        return native_hit
    mv = memoryview(blob)
    if dtype in (1, 14):  # float32 / complex64
        n_bytes = (len(mv) // 4) * 4
        return 0 if n_bytes == 0 else _count_hi_mask(mv, 3, 4, n_bytes, 0x80)
    if dtype in (11, 15):  # float64 / complex128
        n_bytes = (len(mv) // 8) * 8
        return 0 if n_bytes == 0 else _count_hi_mask(mv, 7, 8, n_bytes, 0xF0)
    if dtype == 10:  # float16
        n_bytes = (len(mv) // 2) * 2
        if n_bytes == 0:
            return 0
        his = mv[1:n_bytes:2].tobytes()
        bad = 0
        for b in range(256):
            if (b & 0x7C) == 0x7C:
                bad += his.count(b)
        return bad
    if dtype == 16:  # bfloat16
        n_bytes = (len(mv) // 2) * 2
        return 0 if n_bytes == 0 else _count_hi_mask(mv, 1, 2, n_bytes, 0x80)
    if dtype == 17:
        raw = mv.tobytes()
        return raw.count(0x7F) + raw.count(0xFF)
    if dtype in (18, 20):
        return mv.tobytes().count(0x80)
    if dtype == 19:
        raw = mv.tobytes()
        bad = 0
        for b in range(256):
            if (b & 0x7C) == 0x7C:
                bad += raw.count(b)
        return bad
    if dtype == 24:
        return mv.tobytes().count(0xFF)
    return 0


@dataclass(frozen=True)
class _ExternalTensor:
    location: str
    dtype: int
    size: int
    entries: list[bytes]


@dataclass(frozen=True)
class _ExternalDirectory:
    path: Path
    identity: os.stat_result


class _ReportConflict(ValueError):
    """An output alias is a caller error, not a tensor diagnostic."""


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
    buf: memoryview,
    hasher: Any,
    audit: _TensorAudit,
    location: str,
    depth: int,
    meta_out: tuple[str, list[int], int] | None = None,
    meta_sink: list[tuple[str, list[int], int]] | None = None,
    int_values_sink: dict[str, list[int]] | None = None,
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
    if meta_sink is not None and name:
        name_str = name.decode("utf-8", errors="replace")
        meta_sink.append((name_str, list(dims), dtype))
        if int_values_sink is not None and dtype == 7 and 0 < numel <= _MAX_SHAPE_RANK and len(int_values_sink) < _MAX_TRACKED_SHAPES:
            if 7 in fields and len(ints[7]) == numel:
                int_values_sink[name_str] = [int(v) for v in ints[7]]
            elif 9 in fields and len(raw) == numel * 8:
                int_values_sink[name_str] = list(struct.unpack(f"<{numel}q", raw))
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


def _external_parts(location: str) -> tuple[str, ...]:
    # Check POSIX components before handing any part of the path to the OS.
    if not location or location.startswith("/") or any(x in location for x in (":", "\\", "\0")):
        raise ValueError("non-local location")
    parts = tuple(p for p in location.split("/") if p not in ("", "."))
    if not parts or ".." in parts or (os.name == "nt" and any(p.endswith((" ", ".")) for p in parts)):
        raise ValueError("non-local location")
    return parts


def _external_path(root: Path, location: str) -> Path:
    path = root
    for part in _external_parts(location):
        path = path / part
        info = path.lstat()
        if (stat.S_ISLNK(info.st_mode)
                or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
            raise ValueError("link in external tensor path")
    if not path.resolve().is_relative_to(root) or not path.is_file():
        raise ValueError("missing tensor file")
    return path


@contextmanager
def _open_external(
    anchor: _ExternalDirectory, location: str,
) -> Iterator[tuple[BinaryIO, os.stat_result]]:
    root, root_stat = anchor.path, anchor.identity
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    file_flags = flags | getattr(os, "O_BINARY", 0)
    expected = None
    if hasattr(os, "O_DIRECTORY") and hasattr(os, "O_NOFOLLOW") and os.open in os.supports_dir_fd:
        parts = _external_parts(location)
        directory = os.open(root, flags | os.O_DIRECTORY)
        try:
            if not os.path.samestat(root_stat, os.fstat(directory)):
                raise ValueError("external tensor directory changed")
            for part in parts[:-1]:
                child = os.open(part, flags | os.O_DIRECTORY, dir_fd=directory)
                os.close(directory)
                directory = child
            fd = os.open(parts[-1], file_flags, dir_fd=directory)
        finally:
            os.close(directory)
    else:
        # Without openat, reject links/reparse points on both sides of open
        # and verify the opened file identity before consuming any bytes.
        path = _external_path(root, location)
        expected = path.lstat()
        fd = os.open(path, file_flags)
    try:
        opened = os.fstat(fd)
        if not stat.S_ISREG(opened.st_mode):
            raise ValueError("non-regular external tensor file")
        if expected is not None and (
            not os.path.samestat(expected, opened)
            or not os.path.samestat(root_stat, root.lstat())
            or not os.path.samestat(opened, _external_path(root, location).lstat())
        ):
            raise ValueError("external tensor changed while opening")
        with os.fdopen(fd, "rb", closefd=False) as stream:
            yield stream, opened
            after = os.fstat(fd)
            if (opened.st_size, opened.st_mtime_ns, opened.st_ctime_ns) != (
                after.st_size, after.st_mtime_ns, after.st_ctime_ns
            ):
                raise ValueError("external tensor changed while reading")
    finally:
        os.close(fd)


def _scan_external(
    audit: _TensorAudit, directory: _ExternalDirectory, hasher: Any, report_path: Path | None,
) -> bool:
    destination = report_path.resolve() if report_path is not None else None
    output = destination.stat() if destination is not None and destination.exists() else None
    valid = True
    checksums: dict[tuple[int, ...], str] = {}
    checked = loaded = 0
    for ref in audit.external:
        location = ""
        issue = "external_metadata_invalid"
        try:
            meta = _external_fields(ref.entries)
            location = meta.get("location", "")
            # Also protect a declared but missing or malformed tensor. Its path
            # must not become a report when there is no readable fd to compare.
            if destination is not None and destination == directory.path.joinpath(*_external_parts(location)):
                raise _ReportConflict("Report output would replace an external ONNX tensor file.")
            for key in ("offset", "length"):
                if key in meta and not (meta[key].isascii() and meta[key].isdigit()):
                    raise ValueError("invalid range")
            offset = int(meta.get("offset", "0"))
            issue = "external_file_unavailable"
            with _open_external(directory, location) as (stream, opened):
                if output is not None and os.path.samestat(output, opened):
                    raise _ReportConflict("Report output would replace an external ONNX tensor file.")
                file_size = opened.st_size
                issue = "external_range_mismatch"
                length = int(meta["length"]) if "length" in meta else file_size - offset
                if length != ref.size or offset + length > file_size:
                    raise ValueError("range does not match shape")
                issue = "external_read_limit"
                if loaded + length > _MAX_EXTERNAL_WEIGHT_BYTES:
                    raise ValueError("external tensor budget")
                if "checksum" in meta:
                    identity = (opened.st_dev, opened.st_ino, file_size, opened.st_mtime_ns, opened.st_ctime_ns)
                    if identity not in checksums:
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
                        checksums[identity] = h.hexdigest()
                    issue = "external_checksum_mismatch"
                    if checksums[identity] != meta["checksum"].lower():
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
        except _ReportConflict:
            raise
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


_QUANTIZED_OPS: frozenset[str] = frozenset(
    {
        "QLinearConv",
        "QLinearAdd",
        "ConvInteger",
        "QLinearMatMul",
        "MatMulInteger",
        "QuantizeLinear",
        "DequantizeLinear",
        "DynamicQuantizeLinear",
    }
)

_SHAPE_PRESERVING_OPS: frozenset[str] = frozenset(
    {
        "Relu",
        "Clip",
        "Add",
        "Sub",
        "Mul",
        "Div",
        "BatchNormalization",
        "LayerNormalization",
        "InstanceNormalization",
        "Sigmoid",
        "Tanh",
        "Gelu",
        "Silu",
        "HardSwish",
        "HardSigmoid",
        "LeakyRelu",
        "Elu",
        "Softmax",
        "Dropout",
        "Cast",
        "Identity",
        "QuantizeLinear",
        "DequantizeLinear",
        "DynamicQuantizeLinear",
        "LRN",
        "Reciprocal",
        "Sqrt",
        "Exp",
        "Log",
    }
)

_TRACKED_INT_ATTRS: frozenset[str] = frozenset(
    {
        "strides",
        "dilations",
        "pads",
        "group",
        "kernel_shape",
        "blocksize",
        "axis",
        "axes",
        "perm",
        "ceil_mode",
        "allowzero",
        "channels_last",
        "output_padding",
        "output_shape",
    }
)
_SUPPORTED_STD_DOMAINS: frozenset[str] = frozenset({"", "ai.onnx"})
_SUPPORTED_MS_OPS: frozenset[str] = frozenset({"QLinearAdd", "QLinearGlobalAveragePool"})
_COMPUTE_OPS: frozenset[str] = frozenset(
    {"Conv", "QLinearConv", "ConvInteger", "ConvTranspose", "Gemm", "MatMul", "MatMulInteger", "QLinearMatMul"}
)
_CONTROL_FLOW_OPS: frozenset[str] = frozenset({"If", "Loop", "Scan"})
_BROADCAST_OPS: frozenset[str] = frozenset({"Add", "Sub", "Mul", "Div", "Pow", "Max", "Min", "Equal", "Greater", "Less"})
_MAX_SHAPE_RANK = 16
_MAX_TRACKED_SHAPES = 100_000
_MAX_SHAPE_ATTR_LEN = 256
_MAX_TOTAL_SHAPE_ELEMS = 1_000_000
_MAX_ONNX_NODES = 100_000
_VALID_AUTO_PADS: frozenset[str] = frozenset({"", "NOTSET", "SAME_UPPER", "SAME_LOWER", "VALID"})
_SENTINEL_OVERFLOW = -1


def _safe_mul(a: int, b: int) -> int | None:
    if a < 0 or b < 0:
        return None
    if a == 0 or b == 0:
        return 0
    if a > _MAX_SAFE_NUMEL // b:
        return None
    return a * b


def _shape_numel(shape: list[int | None]) -> int | None:
    if not shape:
        return 1
    out = 1
    for d in shape:
        if d is None or d < 0:
            return None
        if d == 0:
            return 0
        prod = _safe_mul(out, d)
        if prod is None:
            return _SENTINEL_OVERFLOW
        out = prod
    return out


def _broadcast_shapes(a: list[int | None], b: list[int | None]) -> list[int | None] | None:
    rank = max(len(a), len(b))
    if rank > _MAX_SHAPE_RANK:
        return None
    pa: list[int | None] = [1] * (rank - len(a)) + list(a)
    pb: list[int | None] = [1] * (rank - len(b)) + list(b)
    out: list[int | None] = []
    for da, db in zip(pa, pb):
        if da is None or db is None:
            out.append(None)
        elif da == db:
            out.append(da)
        elif da == 1:
            out.append(db)
        elif db == 1:
            out.append(da)
        else:
            return None
    return out


def _precision_bucket(op: str, weight_dtype: str) -> str:
    if op in ("QLinearConv", "ConvInteger", "QLinearMatMul", "MatMulInteger"):
        return "int8"
    low = weight_dtype.lower()
    if low in ("int8", "uint8", "int4", "uint4", "float8e4m3fn", "float8e4m3fnuz", "float8e5m2", "float8e5m2fnuz"):
        return "int8"
    if low in ("float16", "bfloat16"):
        return "fp16"
    return "fp32"


def _compute_conv_spatial_out(
    in_spatial: list[int | None],
    kernel_shape: list[int],
    strides: list[int],
    dilations: list[int],
    pads: list[int],
    auto_pad: str,
    *,
    transpose: bool = False,
    ceil_mode: bool = False,
    output_padding: list[int] | None = None,
    output_shape: list[int] | None = None,
) -> tuple[list[int | None], bool]:
    """Return (spatial_out_dims, attrs_valid)."""
    rank = len(kernel_shape)
    if auto_pad not in _VALID_AUTO_PADS:
        return [None] * rank, False
    if auto_pad in ("SAME_UPPER", "SAME_LOWER", "VALID") and pads and any(p != 0 for p in pads):
        return [None] * rank, False
    if any(k <= 0 for k in kernel_shape):
        return [None] * rank, False
    if strides and (len(strides) != rank or any(s <= 0 for s in strides)):
        return [None] * rank, False
    if dilations and (len(dilations) != rank or any(d <= 0 for d in dilations)):
        return [None] * rank, False
    if pads and (len(pads) != 2 * rank or any(p < 0 for p in pads)):
        return [None] * rank, False
    if output_padding and (len(output_padding) != rank or any(op < 0 for op in output_padding)):
        return [None] * rank, False
    if transpose and output_shape and (len(output_shape) != rank or any(os_d <= 0 for os_d in output_shape)):
        return [None] * rank, False
    out: list[int | None] = []
    for i in range(rank):
        if transpose and output_shape:
            out.append(output_shape[i])
            continue
        in_d = in_spatial[i] if i < len(in_spatial) else None
        if in_d is None or in_d <= 0:
            out.append(None)
            continue
        k = kernel_shape[i]
        s = strides[i] if i < len(strides) else 1
        d = dilations[i] if i < len(dilations) else 1
        if transpose:
            opad = output_padding[i] if (output_padding and i < len(output_padding)) else 0
            if opad >= s:
                return [None] * rank, False
            if auto_pad in ("SAME_UPPER", "SAME_LOWER"):
                dim_out = in_d * s
            else:
                pad_b = pads[i] if i < len(pads) else 0
                pad_e = pads[i + rank] if (i + rank) < len(pads) else pad_b
                dim_out = s * (in_d - 1) + opad + ((k - 1) * d + 1) - pad_b - pad_e
        elif auto_pad in ("SAME_UPPER", "SAME_LOWER"):
            dim_out = (in_d + s - 1) // s
        else:
            pad_b = pads[i] if i < len(pads) else 0
            pad_e = pads[i + rank] if (i + rank) < len(pads) else pad_b
            num = in_d + pad_b + pad_e - d * (k - 1) - 1
            if ceil_mode:
                dim_out = math.ceil(num / s) + 1
                if (dim_out - 1) * s >= in_d + pad_b:
                    dim_out -= 1
            else:
                dim_out = num // s + 1
        if dim_out <= 0 or dim_out > _MAX_SAFE_NUMEL:
            return [None] * rank, False
        out.append(dim_out)
    return out, True


@dataclass
class _MacsSummary:
    estimated_macs: int = 0
    status: str = "COMPLETE"
    overflow: bool = False
    unestimated_nodes: int = 0
    unknown_shapes: int = 0
    activation_bytes: int = 0
    total_activation_traffic_bytes: int = 0
    macs_by_precision: dict[str, int] = field(default_factory=dict)
    dominant_weight_dtype: str = "float32"


def _estimate_graph_macs(
    inputs: list[TensorSpec],
    init_shapes: dict[str, list[int]],
    init_dtypes: dict[str, str],
    init_int_values: dict[str, list[int]],
    nodes: list[tuple[str, list[str], list[str], dict[str, Any]]],
    param_count: int,
) -> _MacsSummary:
    shapes: dict[str, list[int | None]] = {}
    shape_elems_total = 0
    macs_by_prec: Counter[str] = Counter()
    used_weight_dtypes: Counter[str] = Counter()
    unestimated = 0
    unknown_shapes = 0
    overflow = False
    activation_bytes = 0
    total_activation_traffic_bytes = 0

    def _store_shape(name: str, shape: list[int | None]) -> None:
        nonlocal shape_elems_total, overflow
        if not name:
            return
        if len(shape) > _MAX_SHAPE_RANK or len(shapes) >= _MAX_TRACKED_SHAPES:
            overflow = True
            return
        if shape_elems_total + len(shape) > _MAX_TOTAL_SHAPE_ELEMS:
            overflow = True
            return
        shapes[name] = shape
        shape_elems_total += len(shape)

    # R2-M05: track simultaneous live activation memory using last-use index across nodes.
    last_use: dict[str, int] = {}
    for n_idx, (_op, in_names, _out_names, _attrs) in enumerate(nodes):
        for nm in in_names:
            if nm and nm not in init_shapes:
                last_use[nm] = n_idx
    live_bytes: dict[str, int] = {}
    cur_node_idx = -1

    def _record_activation(shape: list[int | None], bytes_per_elem: int = 4, tensor_name: str = "") -> None:
        nonlocal activation_bytes, total_activation_traffic_bytes, overflow
        numel = _shape_numel(shape)
        if numel == _SENTINEL_OVERFLOW:
            overflow = True
        elif numel is not None and numel > 0:
            sz = _safe_mul(numel, bytes_per_elem)
            if sz is None:
                overflow = True
                return
            if total_activation_traffic_bytes <= _MAX_SAFE_NUMEL - sz:
                total_activation_traffic_bytes += sz
            else:
                total_activation_traffic_bytes = _MAX_SAFE_NUMEL
                overflow = True
            if tensor_name:
                live_bytes[tensor_name] = sz
            live_sum = sum(live_bytes.values())
            if live_sum > activation_bytes:
                activation_bytes = live_sum
            if sz > activation_bytes:
                activation_bytes = sz

    def _release_dead(n_idx: int) -> None:
        for dead in [nm for nm, lu in last_use.items() if lu <= n_idx and nm in live_bytes]:
            live_bytes.pop(dead, None)

    def _add_macs(macs: int, bucket: str) -> None:
        nonlocal overflow
        if macs < 0:
            overflow = True
            return
        cur_total = sum(macs_by_prec.values())
        if cur_total > _MAX_SAFE_NUMEL - macs:
            overflow = True
            remaining = _MAX_SAFE_NUMEL - cur_total
            if remaining > 0:
                macs_by_prec[bucket] += remaining
            return
        macs_by_prec[bucket] += macs

    for inp in inputs:
        norm_shape: list[int | None] = []
        for dim in inp.shape:
            if isinstance(dim, int) and dim > 0:
                norm_shape.append(dim)
            else:
                # R3-H02: never silently assume dynamic dims (including dim 0) equal 1.
                norm_shape.append(None)
                unknown_shapes += 1
        if norm_shape:
            _store_shape(inp.name, norm_shape)
            _record_activation(norm_shape, 4, inp.name)
    for name, dims in init_shapes.items():
        _store_shape(name, [int(d) if d >= 0 else None for d in dims])

    for cur_node_idx, (op, in_names, out_names, attrs) in enumerate(nodes):
        out_name = out_names[0] if out_names else ""
        if cur_node_idx > 0:
            _release_dead(cur_node_idx - 1)
        # R3-H01: enforce (domain, op_type) check; unknown custom domains fail closed!
        domain = str(attrs.get("_domain") or "")
        if domain not in _SUPPORTED_STD_DOMAINS and not (domain == "com.microsoft" and op in _SUPPORTED_MS_OPS):
            unestimated += 1
            continue
        if op in _CONTROL_FLOW_OPS:
            unestimated += 1
            continue
        if op == "Constant":
            continue

        if op in ("Conv", "QLinearConv", "ConvInteger", "ConvTranspose"):
            x_shape = shapes.get(in_names[0]) if in_names else None
            w_idx = 3 if op == "QLinearConv" else 1
            w_name = in_names[w_idx] if len(in_names) > w_idx else ""
            w_shape = shapes.get(w_name) if w_name else None
            if w_shape is None or len(w_shape) < 3 or any(d is None or d <= 0 for d in w_shape):
                unestimated += 1
                continue
            w_ints = [int(d) for d in w_shape if d is not None]
            w_numel = _shape_numel(w_shape)
            if w_numel is None or w_numel == _SENTINEL_OVERFLOW:
                overflow = True
                unestimated += 1
                continue
            w_dtype = init_dtypes.get(w_name, "float32")
            used_weight_dtypes[w_dtype] += w_numel
            bucket = _precision_bucket(op, w_dtype)

            kernel_shape_raw = attrs.get("kernel_shape")
            if isinstance(kernel_shape_raw, list):
                if len(kernel_shape_raw) != len(w_ints) - 2 or [int(v) for v in kernel_shape_raw] != w_ints[2:]:
                    # R2-M03: kernel_shape must match weight spatial dimensions.
                    unestimated += 1
                    continue
                k_dims = [int(v) for v in kernel_shape_raw]
            else:
                k_dims = w_ints[2:]
            k_prod = _shape_numel(k_dims)  # type: ignore[arg-type]
            if k_prod is None or k_prod == _SENTINEL_OVERFLOW or k_prod <= 0:
                overflow = overflow or (k_prod == _SENTINEL_OVERFLOW)
                unestimated += 1
                continue

            strides = attrs.get("strides") if isinstance(attrs.get("strides"), list) else []
            dilations = attrs.get("dilations") if isinstance(attrs.get("dilations"), list) else []
            pads = attrs.get("pads") if isinstance(attrs.get("pads"), list) else []
            output_padding = attrs.get("output_padding") if isinstance(attrs.get("output_padding"), list) else None
            output_shape = attrs.get("output_shape") if isinstance(attrs.get("output_shape"), list) else None
            auto_pad = str(attrs.get("auto_pad") or "")
            raw_group = attrs.get("group")
            if raw_group is not None:
                if not isinstance(raw_group, int) or raw_group <= 0:
                    unestimated += 1
                    continue
                group = raw_group
            else:
                group = 1
            if op == "ConvTranspose":
                c_out = _safe_mul(w_ints[1], group)
                if c_out is None:
                    overflow = True
                    unestimated += 1
                    continue
                c_in_total = w_ints[0]
                if c_in_total % group != 0:
                    unestimated += 1
                    continue
                c_in_per_g = c_in_total // group
            else:
                c_out = w_ints[0]
                c_in_per_g = w_ints[1]
                if c_out % group != 0:
                    unestimated += 1
                    continue

            if x_shape is not None and len(x_shape) == len(w_ints):
                n_batch = int(x_shape[0]) if (x_shape[0] is not None and x_shape[0] > 0) else 1
                expected_c_in = _safe_mul(c_in_per_g, group)
                if x_shape[1] is not None and expected_c_in is not None and x_shape[1] != expected_c_in:
                    unestimated += 1
                    continue
                spatial_out, attrs_ok = _compute_conv_spatial_out(
                    x_shape[2:],
                    k_dims,
                    strides,
                    dilations,
                    pads,
                    auto_pad,
                    transpose=(op == "ConvTranspose"),
                    output_padding=output_padding,
                    output_shape=output_shape,
                )
                if not attrs_ok:
                    unestimated += 1
                    continue
                out_sh: list[int | None] = [n_batch, c_out, *spatial_out]
                _store_shape(out_name, out_sh)
                _record_activation(out_sh, 1 if bucket == "int8" else (2 if bucket == "fp16" else 4), out_name)
                if op == "ConvTranspose":
                    sp_in = _shape_numel(x_shape[2:])
                    if sp_in == _SENTINEL_OVERFLOW:
                        overflow = True
                        unestimated += 1
                        continue
                    if sp_in is not None:
                        macs = _safe_mul(n_batch, _safe_mul(c_out, _safe_mul(sp_in, _safe_mul(c_in_per_g, k_prod) or -1) or -1) or -1)  # type: ignore[arg-type]
                        if macs is None or macs < 0:
                            overflow = True
                            _add_macs(-1, bucket)
                        else:
                            _add_macs(macs, bucket)
                        continue
                else:
                    sp_prod = _shape_numel(spatial_out)
                    if sp_prod == _SENTINEL_OVERFLOW:
                        overflow = True
                        unestimated += 1
                        continue
                    if sp_prod is not None:
                        m1 = _safe_mul(n_batch, c_out)
                        m2 = _safe_mul(sp_prod, c_in_per_g)
                        m3 = _safe_mul(m1, m2) if (m1 is not None and m2 is not None) else None
                        macs = _safe_mul(m3, k_prod) if m3 is not None else None
                        if macs is None:
                            overflow = True
                            _add_macs(-1, bucket)
                        else:
                            _add_macs(macs, bucket)
                        continue
            unknown_shapes += 1
            unestimated += 1
            continue

        if op in ("MaxPool", "AveragePool"):
            x_shape = shapes.get(in_names[0]) if in_names else None
            k_dims = attrs.get("kernel_shape")
            if x_shape is not None and len(x_shape) >= 3 and isinstance(k_dims, list) and k_dims:
                strides = attrs.get("strides") if isinstance(attrs.get("strides"), list) else []
                dilations = attrs.get("dilations") if isinstance(attrs.get("dilations"), list) else []
                pads = attrs.get("pads") if isinstance(attrs.get("pads"), list) else []
                auto_pad = str(attrs.get("auto_pad") or "")
                ceil_mode = int(attrs.get("ceil_mode", 0)) != 0
                sp_out, attrs_ok = _compute_conv_spatial_out(
                    x_shape[2:], [int(v) for v in k_dims], strides, dilations, pads, auto_pad, ceil_mode=ceil_mode
                )
                if attrs_ok:
                    out_sh = [x_shape[0], x_shape[1], *sp_out]
                    _store_shape(out_name, out_sh)
                    _record_activation(out_sh, 4, out_name)
                else:
                    unknown_shapes += 1
            else:
                unknown_shapes += 1
            continue

        if op in ("GlobalAveragePool", "GlobalMaxPool", "QLinearGlobalAveragePool"):
            x_shape = shapes.get(in_names[0]) if in_names else None
            if x_shape is not None and len(x_shape) >= 3 and out_name:
                # R3-M04: respect channels_last=1 on com.microsoft::QLinearGlobalAveragePool (NHWC).
                if op == "QLinearGlobalAveragePool" and int(attrs.get("channels_last", 0)) != 0:
                    out_sh = [x_shape[0], *([1] * (len(x_shape) - 2)), x_shape[-1]]
                else:
                    out_sh = [x_shape[0], x_shape[1], *([1] * (len(x_shape) - 2))]
                _store_shape(out_name, out_sh)
                _record_activation(out_sh, 1 if op == "QLinearGlobalAveragePool" else 4, out_name)
            else:
                unknown_shapes += 1
            continue

        if op == "Transpose":
            x_shape = shapes.get(in_names[0]) if in_names else None
            if x_shape is None or not out_name:
                unknown_shapes += 1
                continue
            perm = attrs.get("perm")
            if isinstance(perm, list):
                if len(perm) != len(x_shape) or sorted(int(p) for p in perm) != list(range(len(x_shape))):
                    unknown_shapes += 1
                    continue
                _store_shape(out_name, [x_shape[int(p)] for p in perm])
                _record_activation([x_shape[int(p)] for p in perm], 4, out_name)
            else:
                rev_sh = list(reversed(x_shape))
                _store_shape(out_name, rev_sh)
                _record_activation(rev_sh, 4, out_name)
            continue

        if op == "Concat":
            if not in_names or not out_name or "axis" not in attrs:
                unknown_shapes += 1
                continue
            in_shapes = [shapes.get(n) for n in in_names]
            if any(s is None for s in in_shapes):
                unknown_shapes += 1
                continue
            first = in_shapes[0]
            assert first is not None
            rank = len(first)
            if rank == 0 or any(s is None or len(s) != rank for s in in_shapes):
                unknown_shapes += 1
                continue
            axis = int(attrs["axis"])
            if axis < 0:
                axis += rank
            if not (0 <= axis < rank):
                unknown_shapes += 1
                continue
            out_shape = list(first)
            valid_concat = True
            axis_sum: int | None = 0
            for s in in_shapes:
                assert s is not None
                for ax_i in range(rank):
                    if ax_i == axis:
                        d = s[ax_i]
                        if d is None:
                            axis_sum = None
                        elif axis_sum is not None:
                            if d < 0 or axis_sum > _MAX_SAFE_NUMEL - d:
                                overflow = True
                                valid_concat = False
                                break
                            axis_sum += d
                    elif out_shape[ax_i] is not None and s[ax_i] is not None and out_shape[ax_i] != s[ax_i]:
                        valid_concat = False
                        break
                    elif out_shape[ax_i] is None:
                        out_shape[ax_i] = s[ax_i]
                if not valid_concat:
                    break
            if valid_concat:
                out_shape[axis] = axis_sum
                _store_shape(out_name, out_shape)
                _record_activation(out_shape, 4, out_name)
            else:
                unknown_shapes += 1
            continue

        if op == "DepthToSpace":
            x_shape = shapes.get(in_names[0]) if in_names else None
            b = int(attrs.get("blocksize") or 0)
            if x_shape is not None and len(x_shape) == 4 and b > 0 and out_name:
                n, c, h, w = x_shape
                bb = _safe_mul(b, b)
                if bb is None or bb <= 0:
                    overflow = True
                    unknown_shapes += 1
                    continue
                if c is None or c % bb != 0:
                    unknown_shapes += 1
                    continue
                h_out = _safe_mul(h, b) if h is not None else None
                w_out = _safe_mul(w, b) if w is not None else None
                if (h is not None and h_out is None) or (w is not None and w_out is None):
                    overflow = True
                    unknown_shapes += 1
                    continue
                out_sh = [n, c // bb, h_out, w_out]
                _store_shape(out_name, out_sh)
                _record_activation(out_sh, 4, out_name)
            continue

        if op in ("Gemm", "MatMul", "MatMulInteger", "QLinearMatMul"):
            x_shape = shapes.get(in_names[0]) if in_names else None
            w_idx = 3 if op == "QLinearMatMul" else 1
            w_name = in_names[w_idx] if len(in_names) > w_idx else ""
            w_shape = shapes.get(w_name) if w_name else None
            if x_shape is None or w_shape is None or not x_shape or not w_shape:
                unestimated += 1
                continue
            w_dtype = init_dtypes.get(w_name, "float32")
            bucket = _precision_bucket(op, w_dtype)
            w_numel = _shape_numel(w_shape)
            if w_numel is not None and w_numel != _SENTINEL_OVERFLOW and w_name in init_shapes:
                used_weight_dtypes[w_dtype] += w_numel
            if op == "Gemm":
                trans_a = int(attrs.get("transA", 0)) != 0
                trans_b = int(attrs.get("transB", 0)) != 0
                if len(x_shape) != 2 or len(w_shape) != 2:
                    unestimated += 1
                    continue
                m_dim = x_shape[1] if trans_a else x_shape[0]
                k_a = x_shape[0] if trans_a else x_shape[1]
                k_b = w_shape[1] if trans_b else w_shape[0]
                n_dim = w_shape[0] if trans_b else w_shape[1]
                if k_a is not None and k_b is not None and k_a != k_b:
                    unestimated += 1
                    continue
                k_dim = k_a if k_a is not None else k_b
                if out_name:
                    out_sh = [m_dim, n_dim]
                    _store_shape(out_name, out_sh)
                    _record_activation(out_sh, 4, out_name)
                if m_dim is None or k_dim is None or n_dim is None:
                    unestimated += 1
                    continue
                m1 = _safe_mul(m_dim, k_dim)
                macs = _safe_mul(m1, n_dim) if m1 is not None else None
                if macs is None:
                    _add_macs(-1, bucket)
                else:
                    _add_macs(macs, bucket)
            else:
                # Full ONNX/NumPy MatMul batch broadcasting + 1-D promotion (M-05)
                a_1d = len(x_shape) == 1
                b_1d = len(w_shape) == 1
                ax: list[int | None] = [1, x_shape[0]] if a_1d else list(x_shape)
                bx: list[int | None] = [w_shape[0], 1] if b_1d else list(w_shape)
                m_dim = ax[-2]
                k_a = ax[-1]
                k_b = bx[-2]
                n_dim = bx[-1]
                if k_a is not None and k_b is not None and k_a != k_b:
                    unestimated += 1
                    continue
                batch = _broadcast_shapes(ax[:-2], bx[:-2])
                if batch is None:
                    unestimated += 1
                    continue
                out_sh = list(batch)
                if not a_1d:
                    out_sh.append(m_dim)
                if not b_1d:
                    out_sh.append(n_dim)
                if out_name:
                    _store_shape(out_name, out_sh)
                    _record_activation(out_sh, 4, out_name)
                b_prod = _shape_numel(batch)
                k_dim = k_a if k_a is not None else k_b
                if b_prod == _SENTINEL_OVERFLOW:
                    _add_macs(-1, bucket)
                elif b_prod is None or m_dim is None or k_dim is None or n_dim is None:
                    unestimated += 1
                else:
                    m1 = _safe_mul(b_prod, m_dim)
                    m2 = _safe_mul(k_dim, n_dim)
                    macs = _safe_mul(m1, m2) if (m1 is not None and m2 is not None) else None
                    if macs is None:
                        _add_macs(-1, bucket)
                    else:
                        _add_macs(macs, bucket)
            continue

        if op == "Flatten":
            x_shape = shapes.get(in_names[0]) if in_names else None
            axis = int(attrs.get("axis", 1))
            if x_shape is not None and out_name:
                if axis < 0:
                    axis += len(x_shape)
                if 0 <= axis <= len(x_shape):
                    d0 = _shape_numel(x_shape[:axis])
                    d1 = _shape_numel(x_shape[axis:])
                    if d0 == _SENTINEL_OVERFLOW or d1 == _SENTINEL_OVERFLOW:
                        overflow = True
                    else:
                        out_sh = [d0, d1]
                        _store_shape(out_name, out_sh)
                        # R3-M02: register Flatten/alias output in live_bytes so downstream MatMul/Conv counts both buffers.
                        _record_activation(out_sh, 4, out_name)
            continue

        if op == "Reshape" and len(in_names) >= 2 and out_name:
            x_shape = shapes.get(in_names[0])
            target_dims = init_int_values.get(in_names[1])
            target_sh = init_shapes.get(in_names[1])
            allowzero = int(attrs.get("allowzero", 0)) != 0
            if (
                x_shape is None
                or target_dims is None
                or (target_sh is not None and len(target_sh) != 1)
                or len(target_dims) > _MAX_SHAPE_RANK
            ):
                unknown_shapes += 1
                continue
            x_numel = _shape_numel(x_shape)
            if x_numel == _SENTINEL_OVERFLOW:
                overflow = True
                unknown_shapes += 1
                continue
            resolved: list[int | None] = []
            infer_idx: int | None = None
            valid_reshape = True
            for idx_t, td in enumerate(target_dims):
                if td == 0 and not allowzero:
                    if idx_t >= len(x_shape):
                        valid_reshape = False
                        break
                    resolved.append(x_shape[idx_t])
                elif td == -1:
                    if infer_idx is not None:
                        valid_reshape = False
                        break
                    infer_idx = idx_t
                    resolved.append(None)
                elif td > 0 or (td == 0 and allowzero):
                    resolved.append(td)
                else:
                    valid_reshape = False
                    break
            if not valid_reshape:
                unknown_shapes += 1
                continue
            if infer_idx is not None:
                if x_numel is None:
                    resolved[infer_idx] = None
                else:
                    known_prod = 1
                    ok_prod = True
                    for idx_t, rv in enumerate(resolved):
                        if idx_t == infer_idx:
                            continue
                        if rv is None or rv <= 0:
                            ok_prod = False
                            break
                        p_next = _safe_mul(known_prod, rv)
                        if p_next is None:
                            overflow = True
                            ok_prod = False
                            break
                        known_prod = p_next
                    if not ok_prod or known_prod <= 0 or x_numel % known_prod != 0:
                        unknown_shapes += 1
                        continue
                    resolved[infer_idx] = x_numel // known_prod
            # R2-M08: enforce exact element-count conservation!
            out_numel = _shape_numel(resolved)
            if out_numel == _SENTINEL_OVERFLOW:
                overflow = True
                unknown_shapes += 1
                continue
            if x_numel is not None and out_numel is not None and x_numel != out_numel:
                unknown_shapes += 1
                continue
            _store_shape(out_name, resolved)
            _record_activation(resolved, 4, out_name)
            continue

        if op == "QLinearAdd":
            if len(in_names) < 8 or not out_name:
                unknown_shapes += 1
                continue
            sa = shapes.get(in_names[0])
            sb = shapes.get(in_names[3])
            if sa is None or sb is None:
                unknown_shapes += 1
                continue
            bc = _broadcast_shapes(sa, sb)
            if bc is None:
                unknown_shapes += 1
                continue
            _store_shape(out_name, bc)
            _record_activation(bc, 1, out_name)
            continue

        if op in ("Squeeze", "Unsqueeze"):
            x_shape = shapes.get(in_names[0]) if in_names else None
            if x_shape is None or not out_name:
                unknown_shapes += 1
                continue
            raw_axes = attrs.get("axes")
            if raw_axes is None and len(in_names) >= 2:
                raw_axes = init_int_values.get(in_names[1])
            if op == "Squeeze":
                if raw_axes is None:
                    # Omitted axes squeezes all known singleton dimensions (R2-M09).
                    if any(d is None for d in x_shape):
                        unknown_shapes += 1
                        continue
                    squeezed_sh = [d for d in x_shape if d != 1]
                    _store_shape(out_name, squeezed_sh)
                    _record_activation(squeezed_sh, 4, out_name)
                    continue
                if not isinstance(raw_axes, list):
                    unknown_shapes += 1
                    continue
                norm_axes = [a + len(x_shape) if a < 0 else a for a in raw_axes]
                if (
                    len(set(norm_axes)) != len(norm_axes)
                    or any(not (0 <= a < len(x_shape)) for a in norm_axes)
                    or any(x_shape[a] != 1 for a in norm_axes)
                ):
                    unknown_shapes += 1
                    continue
                drop = set(norm_axes)
                squeezed_sh = [d for i, d in enumerate(x_shape) if i not in drop]
                _store_shape(out_name, squeezed_sh)
                _record_activation(squeezed_sh, 4, out_name)
            else:
                if not isinstance(raw_axes, list) or not raw_axes:
                    unknown_shapes += 1
                    continue
                new_rank = len(x_shape) + len(raw_axes)
                if new_rank > _MAX_SHAPE_RANK:
                    overflow = True
                    unknown_shapes += 1
                    continue
                ins = sorted(a + new_rank if a < 0 else a for a in raw_axes)
                if any(not (0 <= a < new_rank) for a in ins) or len(set(ins)) != len(ins):
                    unknown_shapes += 1
                    continue
                out_sh = list(x_shape)
                for a in ins:
                    out_sh.insert(a, 1)
                _store_shape(out_name, out_sh)
                _record_activation(out_sh, 4, out_name)
            continue

        if op in _BROADCAST_OPS:
            if not in_names or not out_name:
                unknown_shapes += 1
                continue
            # R2-H11: broadcast across ALL inputs (critical for variadic Max/Min).
            cur_bc = shapes.get(in_names[0])
            if cur_bc is None:
                unknown_shapes += 1
                continue
            for nm in in_names[1:]:
                sn = shapes.get(nm)
                if sn is None:
                    cur_bc = None
                    break
                cur_bc = _broadcast_shapes(cur_bc, sn)
                if cur_bc is None:
                    break
            if cur_bc is None:
                unknown_shapes += 1
                continue
            _store_shape(out_name, cur_bc)
            _record_activation(cur_bc, 4, out_name)
            continue

        if op in _SHAPE_PRESERVING_OPS:
            if in_names and out_name:
                x_shape = shapes.get(in_names[0])
                if x_shape is not None:
                    _store_shape(out_name, list(x_shape))
                    _record_activation(x_shape, 4, out_name)
            continue

        # R2-H03: unknown / unimplemented ops (e.g. Einsum, custom domains) FAIL CLOSED as unestimated!
        unestimated += 1

    total_macs = sum(macs_by_prec.values())
    if overflow:
        status = "OVERFLOW"
        est_macs = _MAX_SAFE_NUMEL
    elif unestimated > 0 or unknown_shapes > 0:
        status = "PARTIAL"
        est_macs = min(_MAX_SAFE_NUMEL, max(total_macs, param_count))
    else:
        status = "COMPLETE"
        est_macs = min(_MAX_SAFE_NUMEL, max(total_macs, param_count))
    dom_dtype = used_weight_dtypes.most_common(1)[0][0] if used_weight_dtypes else "float32"
    return _MacsSummary(
        estimated_macs=est_macs,
        status=status,
        overflow=overflow,
        unestimated_nodes=unestimated,
        unknown_shapes=unknown_shapes,
        activation_bytes=activation_bytes,
        total_activation_traffic_bytes=total_activation_traffic_bytes,
        macs_by_precision=dict(sorted(macs_by_prec.items())),
        dominant_weight_dtype=dom_dtype,
    )


def _inspect_onnx_impl(
    file_name: str,
    raw_bytes: bytes,
    *,
    external_dir: _ExternalDirectory | None = None,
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
    dtype_numel: Counter[str] = Counter()
    init_meta_sink: list[tuple[str, list[int], int]] = []
    init_shapes: dict[str, list[int]] = {}
    init_dtypes: dict[str, str] = {}
    init_int_values: dict[str, list[int]] = {}
    top_init_names: set[str] = set()
    top_init_names_complete = True
    graph_nodes_meta: list[tuple[str, list[str], list[str], dict[str, Any]]] = []
    top_op_counts: Counter[str] = Counter()
    audit = _TensorAudit()
    weight_hasher = hashlib.sha256()

    def tensor(buf: memoryview, depth: int, location: str, *, role: str, top: bool = False) -> None:
        nonlocal param_count, top_init_names_complete
        sink = init_meta_sink if (top and role == "initializer") else None
        size = _parse_initializer_details(
            buf,
            weight_hasher if top else None,
            audit,
            location,
            depth,
            meta_sink=sink,
            int_values_sink=init_int_values if (top and role == "initializer") else None,
        )
        if sink:
            tname, tdims, tdtype = sink.pop()
            if tname and len(top_init_names) < _MAX_TRACKED_SHAPES:
                top_init_names.add(tname)
            elif tname:
                top_init_names_complete = False
            if len(init_shapes) < _MAX_TRACKED_SHAPES:
                init_shapes[tname] = tdims
                init_dtypes[tname] = ELEM_TYPE_NAMES.get(tdtype, "float32")
            dtype_numel[ELEM_TYPE_NAMES.get(tdtype, "float32")] += size
        if role == "initializer":
            param_count += size
            if param_count > _MAX_SAFE_NUMEL:
                raise ValueError("ONNX model total parameter count exceeds safe integer limit.")
        elif role == "attribute":
            audit.attributes += 1

    def sparse(buf: memoryview, depth: int, location: str, role: str, *, top: bool = False) -> None:
        for key, wire, sub in _iter_fields(buf, depth):
            if wire == 2 and key in (1, 2):
                suffix = "values" if key == 1 else "indices"
                tensor(
                    sub,
                    depth + 1,
                    location + "/" + suffix,
                    role=role if key == 1 else "indices",
                    top=top and key == 1,
                )

    def attribute(
        buf: memoryview,
        depth: int,
        location: str,
        op: str,
        attr_sink: dict[str, Any] | None = None,
    ) -> None:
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
                # R2-M10: capture Constant node TensorProto shape/dtype/int64 values in the SAME branch.
                if attr_sink is not None and op == "Constant" and name == "value" and key == 5:
                    attr_sink["_const_tensor"] = value
            elif wire == 2 and key in (22, 23):
                sparse(value, depth + 1, location, "attribute")
            elif op == "Constant" and key in (2, 7) and wire in (2, 5):
                count = _count_nonfinite_weight_bytes(1, value)
                if count:
                    audit.report(location, "nonfinite", count)
            elif attr_sink is not None:
                if name in _TRACKED_INT_ATTRS or (op == "Gemm" and name in ("transA", "transB")):
                    if key == 3 and wire == 0:
                        attr_sink[name] = _to_signed_int64(int(value))
                    elif key == 8 and wire in (0, 2):
                        existing = attr_sink.setdefault(name, [])
                        if isinstance(existing, list) and len(existing) < _MAX_SHAPE_ATTR_LEN:
                            for iv in _integers(value):
                                if len(existing) >= _MAX_SHAPE_ATTR_LEN:
                                    break
                                existing.append(iv)
                elif name == "auto_pad" and key == 4 and wire == 2:
                    attr_sink[name] = _decode_str(value)

    def node(buf: memoryview, depth: int, location: str, top: bool) -> None:
        nonlocal node_count
        op = "Unknown"
        canonical_length = 0
        node_inputs: list[str] = []
        node_outputs: list[str] = []
        node_attrs: dict[str, Any] = {}
        node_domain = ""
        for key, wire, value in _iter_fields(buf, depth):
            if key == 4 and wire == 2:
                op = _decode_str(value) or "Unknown"
            elif top and key == 7 and wire == 2:
                node_domain = _decode_str(value)
            elif top and key == 1 and wire == 2:
                node_inputs.append(_decode_str(value))
            elif top and key == 2 and wire == 2:
                node_outputs.append(_decode_str(value))
            if top:
                canonical_length += 16 if wire == 0 else 12 + len(value)
        if top and node_domain:
            node_attrs["_domain"] = node_domain
        location += f"/{op[:120]}[{node_count}]"
        node_count += 1
        op_counts[op] += 1
        if top:
            top_op_counts[op] += 1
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
                attribute(value, depth + 1, location, op, node_attrs if top else None)
        if top:
            if len(graph_nodes_meta) >= _MAX_ONNX_NODES:
                raise ValueError("ONNX graph node count exceeds safety limit.")
            const_buf = node_attrs.pop("_const_tensor", None)
            if const_buf is not None and node_outputs and len(init_shapes) < _MAX_TRACKED_SHAPES:
                cdims: list[int] = []
                cdtype = 0
                craw = b""
                cints: list[int] = []
                for ck, cw, cv in _iter_fields(const_buf, depth + 1):
                    if ck == 1 and cw in (0, 2):
                        cdims.extend(_integers(cv))
                    elif ck == 2 and cw == 0:
                        cdtype = int(cv)
                    elif ck == 7 and cw in (0, 2):
                        cints.extend(_integers(cv))
                    elif ck == 9 and cw == 2:
                        craw = bytes(cv)
                if all(d >= 0 for d in cdims):
                    init_shapes[node_outputs[0]] = cdims
                    init_dtypes[node_outputs[0]] = ELEM_TYPE_NAMES.get(cdtype, "float32")
                    cnumel = 1
                    for d in cdims:
                        cnumel *= d
                    if cdtype == 7 and 0 < cnumel <= _MAX_SHAPE_RANK and len(init_int_values) < _MAX_TRACKED_SHAPES:
                        if len(cints) == cnumel:
                            init_int_values[node_outputs[0]] = cints
                        elif len(craw) == cnumel * 8:
                            init_int_values[node_outputs[0]] = list(struct.unpack(f"<{cnumel}q", craw))
            graph_nodes_meta.append((op, node_inputs, node_outputs, node_attrs))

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
                    sparse(value, depth + 1, where, "initializer", top=top)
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
            verified = _scan_external(audit, external_dir, weight_hasher, report_path)
        else:
            for ref in audit.external:
                audit.report(ref.location, "external_unverified")
    macs_summary = _estimate_graph_macs(inputs, init_shapes, init_dtypes, init_int_values, graph_nodes_meta, param_count)
    input_names_set = {inp.name for inp in inputs if inp.name}
    inits_in_inputs = sum(1 for nm in top_init_names if nm in input_names_set)
    quantized_op_count = sum(top_op_counts.get(op, 0) for op in _QUANTIZED_OPS)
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
        estimated_macs=macs_summary.estimated_macs,
        quantized_op_count=quantized_op_count,
        dominant_weight_dtype=macs_summary.dominant_weight_dtype,
        macs_status=macs_summary.status,
        macs_overflow=macs_summary.overflow,
        unestimated_node_count=macs_summary.unestimated_nodes,
        unknown_shape_count=macs_summary.unknown_shapes,
        estimated_activation_bytes=macs_summary.activation_bytes,
        total_activation_traffic_bytes=macs_summary.total_activation_traffic_bytes,
        initializers_in_graph_inputs_count=inits_in_inputs,
        initializers_in_graph_inputs_complete=top_init_names_complete,
        macs_by_precision=macs_summary.macs_by_precision,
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
    # Bind the external directory before parsing the model. A directory
    # replaced while the protobuf is being decoded must not redirect reads.
    root = resolved.parent.resolve()
    directory = _ExternalDirectory(root, root.stat())
    return _inspect_onnx_impl(
        resolved.name, read_bounded_input_bytes(root / resolved.name), external_dir=directory,
        report_path=report_path
    )
