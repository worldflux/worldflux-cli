"""Zero-dependency, DoS-bounded embedded ROS 2 (.msg / .idl) CDR schema decoder.

Decodes MCAP messages whose OP_SCHEMA carries ``ros2msg`` or ``ros2idl`` text
definitions without hardcoding vendor robot message types.  Every failure mode
(missing/oversized schema, cycle, unsupported primitive such as wstring/union,
truncated payload, non-UTF-8 string, invalid trailing pad) fails closed by
returning ``None`` so callers keep the message in ``undecoded_message_count``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
import struct
from typing import Any

from .redaction import scrub_text, sensitive_category

MAX_SCHEMA_BYTES = 262_144
MAX_TYPES = 128
MAX_FIELDS = 256
MAX_DEPTH = 16
MAX_SEQ_LEN = 65_536
MAX_STR_LEN = 65_536
MAX_MSG_BYTES = 16_777_216
MAX_TOTAL_ELEMENTS = 65_536
MAX_FIELD_OPS = 200_000

# Primitive name -> (struct format char, byte size, alignment)
_PRIMITIVES: dict[str, tuple[str, int, int]] = {
    "bool": ("?", 1, 1),
    "boolean": ("?", 1, 1),
    "byte": ("B", 1, 1),
    "octet": ("B", 1, 1),
    "char": ("B", 1, 1),
    "int8": ("b", 1, 1),
    "uint8": ("B", 1, 1),
    "int16": ("h", 2, 2),
    "uint16": ("H", 2, 2),
    "short": ("h", 2, 2),
    "unsigned short": ("H", 2, 2),
    "int32": ("i", 4, 4),
    "uint32": ("I", 4, 4),
    "long": ("i", 4, 4),
    "unsigned long": ("I", 4, 4),
    "int64": ("q", 8, 8),
    "uint64": ("Q", 8, 8),
    "long long": ("q", 8, 8),
    "unsigned long long": ("Q", 8, 8),
    "float32": ("f", 4, 4),
    "float": ("f", 4, 4),
    "float64": ("d", 8, 8),
    "double": ("d", 8, 8),
    "string": ("s", 0, 4),
}

_FLOAT_PRIMITIVES = frozenset({"float32", "float", "float64", "double"})
_INT_PRIMITIVES = frozenset({
    "byte", "octet", "char", "int8", "uint8",
    "int16", "uint16", "short", "unsigned short",
    "int32", "uint32", "long", "unsigned long",
    "int64", "uint64", "long long", "unsigned long long",
})

_SEP_RE = re.compile(r"^={3,}\s*$")
_MSG_HDR_RE = re.compile(r"^MSG:\s*([A-Za-z0-9_./]+)\s*$")
_ARRAY_RE = re.compile(r"^([^\[]+)\[(<=)?(\d*)\]$")
_BOUNDED_STR_RE = re.compile(r"^string<=(\d+)$")
_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_IDL_COMMENT_BLOCK_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_IDL_COMMENT_LINE_RE = re.compile(r"//[^\n]*")
_IDL_SEQ_RE = re.compile(r"^sequence<\s*([^,>]+?)\s*(?:,\s*(\d+)\s*)?>$")
_IDL_STR_RE = re.compile(r"^string(?:<\s*(\d+)\s*>)?$")
_IDL_FIXED_ARRAY_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*\[(\d+)\]$")


@dataclass(frozen=True)
class FieldSpec:
    name: str
    type_name: str
    is_array: bool = False
    fixed_len: int | None = None
    max_len: int | None = None
    is_string: bool = False
    str_max_len: int | None = None


@dataclass(frozen=True)
class ParsedSchema:
    root_type: str
    types: dict[str, tuple[FieldSpec, ...]]
    encoding: str


def _norm_type(name: str) -> str:
    clean = name.strip().replace("::", "/").lstrip("/")
    if clean.endswith(".msg"):
        clean = clean[:-4]
    return clean


def _register_type_aliases(
    table: dict[str, tuple[FieldSpec, ...]],
    full_name: str,
    fields: tuple[FieldSpec, ...],
) -> bool:
    norm = _norm_type(full_name)
    if not norm:
        return False
    keys: set[str] = {norm, norm.lower()}
    parts = [p for p in norm.split("/") if p]
    if len(parts) == 3 and parts[1] == "msg":
        short_pkg = f"{parts[0]}/{parts[2]}"
        keys.add(short_pkg)
        keys.add(short_pkg.lower())
    elif len(parts) == 2:
        long_pkg = f"{parts[0]}/msg/{parts[1]}"
        keys.add(long_pkg)
        keys.add(long_pkg.lower())
    if any(k in table for k in keys):
        return False
    for k in keys:
        table[k] = fields
    return True


def _strip_msg_comment(line: str) -> str:
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if ch == "\\":
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            return line[:idx]
    return line


def _resolve_msg_type(raw_type: str, current_pkg: str) -> str:
    t = _norm_type(raw_type)
    if t == "Header":
        return "std_msgs/Header"
    if t in _PRIMITIVES:
        return t
    if "/" not in t and current_pkg:
        return f"{current_pkg}/{t}"
    return t


def _parse_bound(digits: str) -> int:
    """Use the existing negative-bound rejection for oversized decimal literals."""
    significant = digits.lstrip("0") or "0"
    if not significant.isascii() or len(significant) > len(str(max(MAX_SEQ_LEN, MAX_STR_LEN))):
        return -1
    return int(significant)


def _parse_msg_section(lines: list[str], current_pkg: str) -> tuple[FieldSpec, ...] | None:
    fields: list[FieldSpec] = []
    seen_names: set[str] = set()
    for raw_line in lines:
        line = _strip_msg_comment(raw_line).strip()
        if not line:
            continue
        parts = line.split(None, 2)
        if len(parts) < 2:
            return None
        type_tok, name_tok = parts[0], parts[1]
        # Constants: TYPE NAME=VALUE or TYPE NAME = VALUE
        if "=" in name_tok:
            continue
        if len(parts) >= 3 and parts[2].startswith("="):
            continue
        if not _IDENT_RE.match(name_tok):
            return None
        if name_tok in seen_names:
            return None
        seen_names.add(name_tok)
        # Reject unsupported wstring/wide char types fail-closed.
        if type_tok.startswith("wstring") or type_tok.startswith("wchar"):
            return None
        is_array = False
        fixed_len: int | None = None
        max_len: int | None = None
        m_arr = _ARRAY_RE.match(type_tok)
        if m_arr:
            is_array = True
            type_tok = m_arr.group(1)
            is_bounded = bool(m_arr.group(2))
            num_txt = m_arr.group(3)
            if is_bounded and not num_txt:
                return None
            if num_txt:
                num = _parse_bound(num_txt)
                if num < 0 or num > MAX_SEQ_LEN:
                    return None
                if is_bounded:
                    max_len = num
                else:
                    if num == 0:
                        return None
                    fixed_len = num
        m_bstr = _BOUNDED_STR_RE.match(type_tok)
        if type_tok == "string" or m_bstr:
            str_max: int | None = None
            if m_bstr:
                str_max = _parse_bound(m_bstr.group(1))
                if str_max < 0 or str_max > MAX_STR_LEN:
                    return None
            fields.append(
                FieldSpec(
                    name=name_tok,
                    type_name="string",
                    is_array=is_array,
                    fixed_len=fixed_len,
                    max_len=max_len,
                    is_string=True,
                    str_max_len=str_max,
                )
            )
        else:
            resolved = _resolve_msg_type(type_tok, current_pkg)
            fields.append(
                FieldSpec(
                    name=name_tok,
                    type_name=resolved,
                    is_array=is_array,
                    fixed_len=fixed_len,
                    max_len=max_len,
                    is_string=False,
                )
            )
        if len(fields) > MAX_FIELDS:
            return None
    return tuple(fields)


def parse_ros2msg_schema(schema_name: str, schema_bytes: bytes) -> ParsedSchema | None:
    """Parse an embedded ROS 2 ``ros2msg`` schema blob into field tables."""
    if not schema_name or not schema_bytes or len(schema_bytes) > MAX_SCHEMA_BYTES:
        return None
    try:
        text = schema_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return None
    sections: list[tuple[str, list[str]]] = []
    cur_name = _norm_type(schema_name)
    cur_lines: list[str] = []
    for line in text.splitlines():
        if _SEP_RE.match(line):
            sections.append((cur_name, cur_lines))
            cur_name = ""
            cur_lines = []
            continue
        if not cur_name:
            m_hdr = _MSG_HDR_RE.match(line.strip())
            if m_hdr:
                cur_name = _norm_type(m_hdr.group(1))
                continue
        cur_lines.append(line)
    if cur_name or cur_lines:
        sections.append((cur_name or _norm_type(schema_name), cur_lines))
    if not sections or len(sections) > MAX_TYPES:
        return None
    types: dict[str, tuple[FieldSpec, ...]] = {}
    for sec_name, sec_lines in sections:
        if not sec_name:
            continue
        pkg = sec_name.split("/", 1)[0] if "/" in sec_name else ""
        parsed = _parse_msg_section(sec_lines, pkg)
        if parsed is None:
            return None
        if not _register_type_aliases(types, sec_name, parsed):
            return None
    root = _norm_type(schema_name)
    if root not in types and root.lower() not in types:
        return None
    return ParsedSchema(root_type=root, types=types, encoding="ros2msg")


def _strip_idl_annotations(text: str) -> str:
    """Strip @annotation(...) markers without breaking string literals."""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "@":
            i += 1
            while i < n and (text[i].isalnum() or text[i] in "_:"):
                i += 1
            while i < n and text[i].isspace():
                i += 1
            if i < n and text[i] == "(":
                depth = 1
                i += 1
                in_q: str | None = None
                while i < n and depth > 0:
                    c = text[i]
                    if in_q:
                        if c == "\\":
                            i += 2
                            continue
                        if c == in_q:
                            in_q = None
                    else:
                        if c in ('"', "'"):
                            in_q = c
                        elif c == "(":
                            depth += 1
                        elif c == ")":
                            depth -= 1
                    i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _split_top_level_idl_type_and_name(decl: str) -> tuple[str, str] | None:
    """Split an IDL struct member declaration into (type_expr, name_expr)."""
    s = decl.strip()
    if not s:
        return None
    # Match trailing identifier optionally followed by [N]
    m_name = re.search(r"([A-Za-z_][A-Za-z0-9_]*(?:\s*\[\d+\])?)\s*$", s)
    if not m_name:
        return None
    name_expr = m_name.group(1).strip()
    type_expr = s[: m_name.start()].strip()
    if not type_expr:
        return None
    return type_expr, name_expr


def _lookup_idl_typedef(
    raw_name: str,
    modules: list[str],
    typedefs: dict[str, FieldSpec],
) -> FieldSpec | None:
    raw = raw_name.strip()
    is_abs = raw.startswith("::")
    norm = _norm_type(raw)
    if not norm:
        return None
    if is_abs:
        return typedefs.get(norm)
    for k in range(len(modules), -1, -1):
        cand = "/".join(modules[:k] + [norm]) if k > 0 else norm
        if cand in typedefs:
            return typedefs[cand]
    return None


def _resolve_idl_type(
    raw_type: str,
    modules: list[str],
    typedefs: dict[str, FieldSpec],
    types: dict[str, tuple[FieldSpec, ...]] | None = None,
) -> tuple[str, bool, int | None, int | None, bool, int | None] | None:
    t = re.sub(r"\s+", " ", raw_type.strip())
    is_abs = t.startswith("::")
    td = _lookup_idl_typedef(t, modules, typedefs)
    if td is not None:
        return td.type_name, td.is_array, td.fixed_len, td.max_len, td.is_string, td.str_max_len
    if t.startswith("wstring") or t.startswith("wchar"):
        return None
    m_seq = _IDL_SEQ_RE.match(t)
    if m_seq:
        elem = m_seq.group(1).strip()
        bound = _parse_bound(m_seq.group(2)) if m_seq.group(2) else None
        if bound is not None and (bound < 0 or bound > MAX_SEQ_LEN):
            return None
        resolved = _resolve_idl_type(elem, modules, typedefs, types)
        if resolved is None:
            return None
        elem_t, elem_arr, _elem_fixed, _elem_max, is_str, str_max = resolved
        if elem_arr:
            return None  # nested sequence-of-array typedef unsupported; fail closed
        return elem_t, True, None, bound, is_str, str_max
    m_str = _IDL_STR_RE.match(t)
    if m_str:
        smax = _parse_bound(m_str.group(1)) if m_str.group(1) else None
        if smax is not None and (smax < 0 or smax > MAX_STR_LEN):
            return None
        return "string", False, None, None, True, smax
    if t in _PRIMITIVES:
        return t, False, None, None, False, None
    norm = _norm_type(t)
    if not is_abs:
        if types is not None:
            for k in range(len(modules), -1, -1):
                cand = "/".join(modules[:k] + [norm]) if k > 0 else norm
                if cand in types or cand.lower() in types:
                    return cand, False, None, None, False, None
        if "/" not in norm and modules:
            norm = "/".join(modules + [norm])
    return norm, False, None, None, False, None


def parse_ros2idl_schema(schema_name: str, schema_bytes: bytes) -> ParsedSchema | None:
    """Parse a practical subset of ROS 2 ``ros2idl`` module/struct definitions."""
    if not schema_name or not schema_bytes or len(schema_bytes) > MAX_SCHEMA_BYTES:
        return None
    try:
        text = schema_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return None
    text = _IDL_COMMENT_BLOCK_RE.sub(" ", text)
    text = _IDL_COMMENT_LINE_RE.sub("", text)
    text = _strip_idl_annotations(text)
    if re.search(r"\bunion\b", text):
        return None

    types: dict[str, tuple[FieldSpec, ...]] = {}
    typedefs: dict[str, FieldSpec] = {}
    typedef_names: set[str] = set()
    modules: list[str] = []
    # Track brace scopes: ("module", name) or ("struct", name, fields_list)
    scopes: list[tuple[str, Any]] = []
    pos = 0
    n = len(text)
    buf = ""
    while pos < n:
        ch = text[pos]
        pos += 1
        if ch == "{":
            hdr = buf.strip()
            buf = ""
            m_mod = re.match(r"^module\s+([A-Za-z_][A-Za-z0-9_]*)$", hdr)
            m_st = re.match(r"^struct\s+([A-Za-z_][A-Za-z0-9_]*)$", hdr)
            if m_mod:
                modules.append(m_mod.group(1))
                scopes.append(("module", m_mod.group(1)))
            elif m_st:
                scopes.append(("struct", (m_st.group(1), [])))
            else:
                return None
            if len(scopes) > MAX_DEPTH:
                return None
        elif ch == "}":
            if not scopes:
                return None
            kind, data = scopes.pop()
            buf = ""
            if kind == "module":
                if modules:
                    modules.pop()
            else:
                st_name, st_fields = data
                full = "/".join(modules + [st_name]) if modules else st_name
                if full.lower() in typedef_names:
                    return None
                if not _register_type_aliases(types, full, tuple(st_fields)):
                    return None
                if len(types) > MAX_TYPES * 4:
                    return None
        elif ch == ";":
            stmt = buf.strip()
            buf = ""
            if not stmt:
                continue
            if stmt.startswith("const ") or stmt.startswith("include "):
                continue
            if stmt.startswith("typedef "):
                rest = stmt[len("typedef "):].strip()
                split = _split_top_level_idl_type_and_name(rest)
                if split is None:
                    return None
                t_expr, n_expr = split
                m_fa = _IDL_FIXED_ARRAY_RE.match(n_expr)
                fixed: int | None = None
                alias_name = n_expr
                if m_fa:
                    alias_name = m_fa.group(1)
                    fixed = _parse_bound(m_fa.group(2))
                    if fixed <= 0 or fixed > MAX_SEQ_LEN:
                        return None
                res_t = _resolve_idl_type(t_expr, modules, typedefs, types)
                if res_t is None:
                    return None
                target_t, td_is_arr, td_fixed, td_max, td_is_str, td_str_max = res_t
                if fixed is not None and td_is_arr:
                    return None  # array-of-array/sequence typedef unsupported; fail closed
                full_alias = "/".join(modules + [alias_name]) if modules else alias_name
                td_spec = FieldSpec(
                    name=alias_name,
                    type_name=target_t,
                    is_array=(fixed is not None) or td_is_arr,
                    fixed_len=fixed if fixed is not None else td_fixed,
                    max_len=td_max,
                    is_string=td_is_str,
                    str_max_len=td_str_max,
                )
                if (
                    full_alias.lower() in typedef_names
                    or full_alias in types
                    or full_alias.lower() in types
                ):
                    return None
                typedefs[full_alias] = td_spec
                typedef_names.add(full_alias.lower())
                continue
            if scopes and scopes[-1][0] == "struct":
                split = _split_top_level_idl_type_and_name(stmt)
                if split is None:
                    return None
                t_expr, n_expr = split
                m_fa = _IDL_FIXED_ARRAY_RE.match(n_expr)
                fname = n_expr
                fixed_len: int | None = None
                is_array = False
                if m_fa:
                    fname = m_fa.group(1)
                    fixed_len = _parse_bound(m_fa.group(2))
                    is_array = True
                    if fixed_len <= 0 or fixed_len > MAX_SEQ_LEN:
                        return None
                if not _IDENT_RE.match(fname):
                    return None
                res_t = _resolve_idl_type(t_expr, modules, typedefs, types)
                if res_t is None:
                    return None
                target_t, td_is_arr, td_fixed, seq_max, is_str, str_max = res_t
                if is_array and td_is_arr:
                    return None  # array-of-array/sequence member unsupported; fail closed
                if td_is_arr:
                    is_array = True
                    if fixed_len is None:
                        fixed_len = td_fixed
                st_fields = scopes[-1][1][1]
                if any(existing.name == fname for existing in st_fields):
                    return None
                st_fields.append(
                    FieldSpec(
                        name=fname,
                        type_name=target_t,
                        is_array=is_array,
                        fixed_len=fixed_len,
                        max_len=seq_max,
                        is_string=is_str,
                        str_max_len=str_max,
                    )
                )
                if len(st_fields) > MAX_FIELDS:
                    return None
        else:
            buf += ch

    if scopes:
        return None
    root = _norm_type(schema_name)
    if root not in types and root.lower() not in types:
        return None
    return ParsedSchema(root_type=root, types=types, encoding="ros2idl")


def parse_embedded_ros2_schema(
    schema_name: str, schema_encoding: str, schema_bytes: bytes
) -> ParsedSchema | None:
    enc = schema_encoding.strip().lower()
    if enc == "ros2msg":
        return parse_ros2msg_schema(schema_name, schema_bytes)
    if enc == "ros2idl":
        return parse_ros2idl_schema(schema_name, schema_bytes)
    return None


def _align(offset: int, alignment: int) -> int:
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


class _DecodeState:
    __slots__ = ("body", "endian", "off", "non_finite", "total_elems", "field_ops", "stripped_pii", "active")

    def __init__(self, body: memoryview, endian: str) -> None:
        self.body = body
        self.endian = endian
        self.off = 0
        self.non_finite = 0
        self.total_elems = 0
        self.field_ops = 0
        self.stripped_pii = 0
        self.active: set[str] = set()


def _read_string(st: _DecodeState, str_max_len: int | None = None) -> str | None:
    st.off = _align(st.off, 4)
    if st.off + 4 > len(st.body):
        return None
    (slen,) = struct.unpack_from(f"{st.endian}I", st.body, st.off)
    st.off += 4
    if slen == 0 or slen > MAX_STR_LEN or st.off + slen > len(st.body):
        return None
    if str_max_len is not None and (slen - 1) > str_max_len:
        return None
    raw = bytes(st.body[st.off : st.off + slen])
    st.off += slen
    if raw[-1] != 0:
        return None
    try:
        return raw[:-1].decode("utf-8")
    except UnicodeDecodeError:
        return None


def _read_primitive_scalar(st: _DecodeState, prim: str) -> Any:
    fmt, sz, align = _PRIMITIVES[prim]
    if prim == "string":
        return _read_string(st)
    st.off = _align(st.off, align)
    if st.off + sz > len(st.body):
        return _SENTINEL_ERR
    (val,) = struct.unpack_from(f"{st.endian}{fmt}", st.body, st.off)
    st.off += sz
    if prim in _FLOAT_PRIMITIVES and not math.isfinite(float(val)):
        st.non_finite += 1
    return val


_SENTINEL_ERR = object()


def _lookup_type(schema: ParsedSchema, type_name: str) -> tuple[str, tuple[FieldSpec, ...]] | None:
    norm = _norm_type(type_name)
    if norm in schema.types:
        return norm, schema.types[norm]
    low = norm.lower()
    if low in schema.types:
        return low, schema.types[low]
    return None


def _decode_struct(
    schema: ParsedSchema,
    type_name: str,
    st: _DecodeState,
    depth: int,
) -> dict[str, Any] | None:
    if depth > MAX_DEPTH:
        return None
    found = _lookup_type(schema, type_name)
    if found is None:
        return None
    canon, fields = found
    if canon in st.active:
        return None
    st.active.add(canon)
    try:
        out: dict[str, Any] = {}
        for f in fields:
            st.field_ops += 1
            if st.field_ops > MAX_FIELD_OPS:
                return None
            val = _decode_field(schema, f, st, depth + 1)
            if val is _SENTINEL_ERR:
                return None
            if sensitive_category(f.name) is not None:
                st.stripped_pii += 1
                continue
            if isinstance(val, str):
                cleaned, hits = scrub_text(val)
                st.stripped_pii += hits
                val = cleaned
            elif isinstance(val, list) and val and isinstance(val[0], str):
                cleaned_list: list[str] = []
                for item in val:
                    c_item, hits = scrub_text(item)
                    st.stripped_pii += hits
                    cleaned_list.append(c_item)
                val = cleaned_list
            out[f.name] = val
        return out
    finally:
        st.active.discard(canon)


def _decode_field(
    schema: ParsedSchema,
    f: FieldSpec,
    st: _DecodeState,
    depth: int,
) -> Any:
    if not f.is_array:
        if f.is_string or f.type_name == "string":
            res = _read_string(st, f.str_max_len)
            return _SENTINEL_ERR if res is None else res
        if f.type_name in _PRIMITIVES:
            return _read_primitive_scalar(st, f.type_name)
        sub = _decode_struct(schema, f.type_name, st, depth)
        return _SENTINEL_ERR if sub is None else sub

    if f.fixed_len is not None:
        count = f.fixed_len
    else:
        st.off = _align(st.off, 4)
        if st.off + 4 > len(st.body):
            return _SENTINEL_ERR
        (count,) = struct.unpack_from(f"{st.endian}I", st.body, st.off)
        st.off += 4
    if count > MAX_SEQ_LEN or (f.max_len is not None and count > f.max_len):
        return _SENTINEL_ERR
    st.total_elems += count
    if st.total_elems > MAX_TOTAL_ELEMENTS:
        return _SENTINEL_ERR

    if count == 0:
        return []
    if f.is_string or f.type_name == "string":
        items: list[str] = []
        for _ in range(count):
            s = _read_string(st, f.str_max_len)
            if s is None:
                return _SENTINEL_ERR
            items.append(s)
        return items
    if f.type_name in _PRIMITIVES:
        fmt, sz, align = _PRIMITIVES[f.type_name]
        st.off = _align(st.off, align)
        byte_len = count * sz
        if st.off + byte_len > len(st.body):
            return _SENTINEL_ERR
        vals = list(struct.unpack_from(f"{st.endian}{count}{fmt}", st.body, st.off))
        st.off += byte_len
        if f.type_name in _FLOAT_PRIMITIVES:
            for v in vals:
                if not math.isfinite(float(v)):
                    st.non_finite += 1
        return vals
    structs: list[dict[str, Any]] = []
    for _ in range(count):
        sub = _decode_struct(schema, f.type_name, st, depth)
        if sub is None:
            return _SENTINEL_ERR
        structs.append(sub)
    return structs


def _extract_header_stamp(obj: dict[str, Any]) -> float | None:
    hdr = obj.get("header")
    if not isinstance(hdr, dict):
        return None
    stamp = hdr.get("stamp")
    if not isinstance(stamp, dict):
        return None
    sec = stamp.get("sec")
    nsec = stamp.get("nanosec")
    if isinstance(sec, (int, float)) and not isinstance(sec, bool) and isinstance(nsec, (int, float)) and not isinstance(nsec, bool):
        return float(sec) + float(nsec) / 1_000_000_000.0
    return None


def _is_numeric_seq(val: Any) -> bool:
    return isinstance(val, list) and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in val)


def decode_ros2_cdr_with_schema(
    schema: ParsedSchema,
    msg_bytes: bytes,
    log_time_ns: int,
    *,
    topic: str = "",
) -> tuple[dict[str, Any], int, int] | None:
    """Strictly decode one CDR message using an embedded ROS 2 schema.

    Returns ``(normalized_frame, non_finite_count, stripped_pii_count)`` or
    ``None`` when the payload violates the schema, bounds, or trailing padding.
    """
    if len(msg_bytes) < 4 or len(msg_bytes) > MAX_MSG_BYTES:
        return None
    if msg_bytes[2:4] != b"\x00\x00":
        return None
    if msg_bytes[:2] == b"\x00\x01":
        endian = "<"
    elif msg_bytes[:2] == b"\x00\x00":
        endian = ">"
    else:
        return None
    body = memoryview(msg_bytes)[4:]
    st = _DecodeState(body, endian)
    decoded = _decode_struct(schema, schema.root_type, st, 0)
    if decoded is None:
        return None
    rem = len(body) - st.off
    max_pad = (4 - (st.off % 4)) % 4
    if rem not in (0, max_pad):
        return None
    if rem > 0 and any(b != 0 for b in body[st.off :]):
        return None

    frame: dict[str, Any] = {
        "schema_decoded": True,
        "schema_name": schema.root_type,
        "topic": topic,
    }
    if log_time_ns >= 0:
        frame["timestamp_ns"] = int(log_time_ns)
        frame["timestamp"] = log_time_ns / 1_000_000_000.0
    hdr_stamp = _extract_header_stamp(decoded)
    if hdr_stamp is not None:
        frame["header_stamp"] = hdr_stamp

    # Semantic duck-typing for kinematic structs ONLY when field shapes unambiguously match.
    low_keys = {k.lower(): k for k in decoded}
    pos_key = low_keys.get("position") or low_keys.get("positions") or low_keys.get("joint_positions")
    if pos_key and _is_numeric_seq(decoded[pos_key]):
        frame["action"] = [float(x) for x in decoded[pos_key]]
        name_key = low_keys.get("name") or low_keys.get("names") or low_keys.get("joint_names")
        if name_key and isinstance(decoded[name_key], list):
            frame["joint_names"] = list(decoded[name_key])
    lin_key = low_keys.get("linear")
    ang_key = low_keys.get("angular")
    if lin_key and ang_key and isinstance(decoded[lin_key], dict) and isinstance(decoded[ang_key], dict):
        lx = decoded[lin_key].get("x")
        ly = decoded[lin_key].get("y")
        az = decoded[ang_key].get("z")
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (lx, ly, az)):
            spd = math.hypot(float(lx), float(ly))
            frame.setdefault("navigation", {})["ego_speed_mps"] = spd
            frame["navigation"]["angular_z_rps"] = float(az)

    return frame, st.non_finite, st.stripped_pii
